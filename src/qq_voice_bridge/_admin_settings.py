from __future__ import annotations

import asyncio
import logging
import math
import time
import re
import sqlite3
from dataclasses import asdict
from typing import Any

from aiohttp import web

from ._admin_ops import _expected
from ._diagnostics import run_config_self_check
from ._group_policy import is_group_id
from ._llm_budget import BudgetLedger
from ._llm_router import ModelRouter
from ._media_temp import validate_temp_policy
from ._memory_intelligence import MEMORY_KINDS, MEMORY_STATUSES
from ._persona_engine import dialogue_policy_defaults
from ._scheduler import TaskScope, task_to_public_dict
from ._voice_policy import validate_voice_policy
from .long_memory import FactRevisionConflictError, VALID_FACT_CATEGORIES
from .settings import (
    VALID_MODES, VALID_VOICE_LANGUAGES, AccountMismatchError, LLMPolicyConflictError, validate_llm_model,
)

logger = logging.getLogger(__name__)

_VALID_CHAT_KEY_RE = re.compile(r"^(?:private|group):[0-9]{1,20}$", re.ASCII)
_MAX_JSON_BYTES = 64 * 1024
_MAX_PERSONA_BYTES = 32 * 1024

_TTS_UNAVAILABLE_METRICS: dict[str, Any] = {
    "status": "unavailable",
    "service_status": "unavailable",
    "total": 0,
    "success": 0,
    "failure": 0,
    "degraded": 0,
    "success_rate": 0.0,
    "avg_latency_ms": 0.0,
    "in_flight": 0,
    "queued": 0,
    "circuit_state": "closed",
    "remaining_cooldown_sec": 0.0,
    "failure_reasons": {},
}
_TEMP_UNAVAILABLE_SNAPSHOT: dict[str, Any] = {
    "file_count": 0,
    "total_bytes": 0,
    "active_leases": 0,
    "max_bytes": 0,
    "ttl_sec": 0,
    "cleaned_total": 0,
    "quota_evicted_total": 0,
    "orphan_cleaned_total": 0,
    "last_cleanup_at": None,
}
_VOICE_MEDIA_ACTIONS = frozenset({"reset_circuit", "check_health", "warmup", "cleanup_temp"})
_TASK_EDIT_FIELDS = {
    "content", "title", "schedule_type", "schedule_spec", "timezone",
    "missed_policy", "max_catchup_sec", "use_llm",
}
_TASK_CREATE_REQUIRED = {"chat_type", "target_id", "content", "schedule_type", "schedule_spec"}
_TASK_ERROR_LABELS = {
    "missed_window": "已超过补发窗口", "session_offline": "机器人离线", "paused": "主动消息已暂停",
    "disabled": "主动场景未启用", "group_muted": "群聊已静音", "quiet_hours": "免打扰时段",
    "send_uncertain": "未能确认送达", "send_failed": "消息发送失败", "delivery_timeout": "投递超时",
    "scheduler_stopped": "调度器已停止", "render_failed": "生成任务文案失败",
    "dispatch_outcome_unknown": "投递结果未知",
}


def _public_scheduled_task(task: dict) -> dict:
    masked = task_to_public_dict(task, mask_sensitive=True)
    fields = ("task_id", "kind", "chat_type", "target_id", "schedule_type", "schedule_spec",
              "timezone", "missed_policy", "max_catchup_sec", "next_run_at", "status",
              "last_status", "last_error", "use_llm")
    return {**{field: masked[field] for field in fields},
            "last_error": _TASK_ERROR_LABELS.get(task["last_error"], masked["last_error"]),
            "use_llm": bool(masked["use_llm"]), "content_masked": masked["content"]}


def _is_valid_chat_key(value: object) -> bool:
    return isinstance(value, str) and bool(_VALID_CHAT_KEY_RE.fullmatch(value.strip()))


def _positive_sql_int(value: object) -> int:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,19}", value):
        value = int(value)
    if type(value) is not int or not 0 < value <= 2**63 - 1:
        raise ValueError("Invalid integer")
    return value


def _valid_memory_content(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= 160


def _js_integer(value):
    # Revisions renewed during backup restoration can exceed JS's integer precision.
    return str(value) if value is not None and value > 2**53 - 1 else value


def _memory_fact_payload(fact):
    payload = fact.to_dict()
    for key in ("id", "revision", "duplicate_of_id", "supersedes_id"):
        payload[key] = _js_integer(payload[key])
    return payload


def _memory_filters(query) -> dict[str, Any]:
    supported = {"chat_key", "subject_id", "category", "kind", "status", "search",
                 "since_hours", "since_ts", "until_ts", "cursor", "limit"}
    if set(query) - supported or any(len(query.getall(name)) != 1 for name in query):
        raise ValueError("Unsupported query")
    result: dict[str, Any] = {}
    for name, maximum in (("chat_key", 28), ("subject_id", 128), ("search", 160)):
        value = query.get(name, "").strip()
        if len(value) > maximum or re.search(r"[\x00-\x1f\x7f]", value):
            raise ValueError("Invalid text")
        if value:
            if name == "chat_key" and not _is_valid_chat_key(value):
                raise ValueError("Invalid chat")
            result[name] = value
    for name, values in (
        ("category", VALID_FACT_CATEGORIES), ("kind", MEMORY_KINDS),
        ("status", (*MEMORY_STATUSES, "duplicate", "all")),
    ):
        if name in query:
            value = query[name]
            if value not in values:
                raise ValueError("Invalid filter")
            if value != "all":
                result[name] = value
    if "since_hours" in query:
        if "since_ts" in query:
            raise ValueError("Ambiguous time filter")
        hours = float(query["since_hours"])
        if not 0 < hours <= 876000:
            raise ValueError("Invalid time filter")
        result["since_ts"] = max(0, time.time() - hours * 3600)
    for name in ("since_ts", "until_ts"):
        if name in query:
            value = float(query[name])
            if not 0 <= value <= 253402300799:
                raise ValueError("Invalid timestamp")
            result[name] = value
    if result.get("since_ts", 0) > result.get("until_ts", float("inf")):
        raise ValueError("Inverted time interval")
    if "cursor" in query:
        result["cursor"] = _positive_sql_int(query["cursor"])
    result["limit"] = min(100, _positive_sql_int(query.get("limit", "50")))
    return result


def _memory_changes(action, changes):
    fields = {
        "update": {"content", "category", "kind", "expires_at", "retention"},
        "pin": {"pinned"}, "restore": {"expires_at", "extend_hours"},
    }.get(action, set())
    if changes.keys() - fields or (action in {"update", "pin"} and not changes):
        raise ValueError("Invalid fields")
    if "content" in changes and not _valid_memory_content(changes["content"]):
        raise ValueError("Invalid content")
    for name, choices in (
        ("category", tuple(VALID_FACT_CATEGORIES)), ("kind", MEMORY_KINDS), ("retention", ("normal", "permanent")),
    ):
        if name in changes and changes[name] not in choices:
            raise ValueError("Invalid selection")
    if "pinned" in changes and type(changes["pinned"]) is not bool:
        raise ValueError("Invalid pin")
    if "expires_at" in changes and changes["expires_at"] is not None:
        value = changes["expires_at"]
        if type(value) not in (int, float) or not 0 <= value <= 253402300799:
            raise ValueError("Invalid expiry")
    if "extend_hours" in changes:
        hours = changes["extend_hours"]
        if "expires_at" in changes or type(hours) not in (int, float) or not 0 < hours <= 87600:
            raise ValueError("Invalid extension")
    return changes


def _public_llm_model(model: str) -> bool:
    try:
        validate_llm_model(model)
    except ValueError:
        return False
    return True


def _llm_service_unavailable() -> web.Response:
    return web.json_response({"error": "模型调度存储暂不可用。"}, status=503)


class SettingsHandlers:
    async def _handle_proactive_status(self, request: web.Request) -> web.Response:
        if (error := self._check_auth(request)) is not None:
            return error
        snapshot = getattr(self._proactive, "stats_snapshot", None)
        recent = getattr(self._proactive, "recent_decisions", None)
        groups = []
        for group_id in sorted(self._config.allowed_group_ids):
            policy = self._settings.resolve_group_policy(group_id, self._config)
            groups.append(dict(group_id=group_id, chime_enabled=policy.chime_enabled,
                               chime_prob=policy.chime_prob, chime_cooldown_sec=policy.chime_cooldown_sec,
                               muted=policy.muted))
        # The engine emits only timestamps, fixed decision codes and random target aliases.
        return web.json_response(dict(
            policy=self._settings.get_proactive_policy(), stats=snapshot() if snapshot else {},
            decisions=recent()[-50:] if recent else [], groups=groups,
        ))

    async def _handle_proactive_policy(self, request: web.Request) -> web.Response:
        if (error := self._check_auth(request)) is not None:
            return error
        body = await self._read_json_object(request, max_bytes=_MAX_JSON_BYTES)
        expected = _expected(body)
        reset = request.path.endswith("/policy") and body == {"reset": True} and body["reset"] is True
        try:
            if request.path.endswith("/pause"):
                if body.keys() != {"paused"} or type(body["paused"]) is not bool:
                    raise ValueError
                policy = await self._save_config("proactive_policy", expected, self._settings.set_proactive_paused, body["paused"])
            elif reset:
                policy = await self._save_config("proactive_policy", expected, self._settings.reset_proactive_policy)
            else:
                if not body:
                    raise ValueError
                policy = await self._save_config("proactive_policy", expected, self._settings.set_proactive_policy, body)
        except ValueError:
            return web.json_response({"error": "主动交互策略字段或值无效。"}, status=400)
        self._refresh_proactive()
        return web.json_response({"policy": policy})

    async def _handle_scheduler_tasks(self, request: web.Request) -> web.Response:
        if (error := self._check_auth(request)) is not None:
            return error
        session = self._transport.session_state
        account = self._active_account()
        store = getattr(self._scheduler, "store", None)
        if account is None or store is None:
            message = "机器人未在线。" if account is None else "定时调度器不可用。"
            if request.method in ("GET", "HEAD"):
                return web.json_response({"tasks": [], "available": False, "message": message})
            return web.json_response({"error": message}, status=503)

        scope = TaskScope(account_id=account, chat_type="private", target_id=account,
                          creator_id=account, is_admin=True)
        if request.method in ("GET", "HEAD"):
            try:
                offset = int(request.query.get("offset", "0"))
                tasks = await asyncio.to_thread(
                    store.list_tasks, scope=scope, limit=51, offset=offset
                )
            except ValueError:
                return web.json_response({"error": "分页参数无效。"}, status=400)
            return web.json_response({"tasks": [_public_scheduled_task(task) for task in tasks[:50]],
                                      "available": True, "next_offset": offset + 50 if len(tasks) > 50 else None})

        body = await self._read_json_object(request, max_bytes=16384)
        if session != self._transport.session_state:
            return web.json_response({"error": "机器人会话已变更，请刷新后重试。"}, status=409)
        action = request.path.rsplit("/", 1)[-1]
        try:
            if action == "tasks":
                if (_TASK_CREATE_REQUIRED - body.keys()
                        or body.keys() - (_TASK_CREATE_REQUIRED | _TASK_EDIT_FIELDS | {"kind"})):
                    raise ValueError
                chat_type, target = body.pop("chat_type"), body.pop("target_id")
                if chat_type not in ("private", "group") or not isinstance(target, str):
                    raise ValueError
                allowed = (self._config.allowed_group_ids if chat_type == "group"
                           else self._config.allowed_private_qq)
                if target not in allowed or (chat_type == "group" and body.get("kind", "reminder") != "reminder"):
                    raise ValueError
                scope = TaskScope(account_id=account, chat_type=chat_type, target_id=target,
                                  creator_id=target if chat_type == "private" else account, is_admin=True)
                task = await asyncio.to_thread(store.create_task, scope=scope, **body)
            else:
                task_id = body.pop("task_id", None)
                if not isinstance(task_id, str) or not re.fullmatch(r"[a-f0-9]{32}", task_id):
                    raise ValueError
                if action == "update":
                    task = await asyncio.to_thread(
                        store.update_task, task_id, scope=scope, **body
                    )
                elif action == "toggle" and body.keys() == {"action"} and body["action"] in ("pause", "resume"):
                    toggle = store.pause_task if body["action"] == "pause" else store.resume_task
                    task = await asyncio.to_thread(toggle, task_id, scope=scope)
                elif action == "delete" and not body:
                    task = await asyncio.to_thread(store.cancel_task, task_id, scope=scope)
                else:
                    raise ValueError
        except PermissionError:
            return web.json_response({"error": "当前账号下找不到该定时任务。"}, status=404)
        except (TypeError, ValueError, OverflowError):
            return web.json_response({"error": "任务字段、周期或当前状态无效。"}, status=400)
        self._scheduler.wake()
        return web.json_response({"task": _public_scheduled_task(task)}, status=201 if action == "tasks" else 200)

    async def _handle_config_self_check(self, request: web.Request) -> web.Response:
        if (error := self._check_auth(request)) is not None:
            return error
        result = await asyncio.to_thread(
            run_config_self_check, self._config, self._settings,
            long_memory=getattr(self._worker, "long_memory", None), scheduler=self._scheduler,
            proactive=self._settings.get_proactive_policy(), llm_runtime=self._llm_runtime,
            tts_client=self._tts, temp_media=self._temp_media,
            proactive_state=getattr(self._worker, "proactive_state", None),
            backup_manager=self._backup_manager,
            soma_engine=getattr(self, "_soma_engine", None),
        )
        return web.json_response(result)

    def _public_llm_circuits(self) -> list[dict]:
        if self._llm_runtime is None:
            return []
        return [
            item for item in self._llm_runtime.get_circuits()
            if item["provider"] in {"gemini", "openai", "deepseek", "agy"}
            and (not item["model"] or _public_llm_model(item["model"]))
        ]

    async def _llm_overview(self, account: str | None) -> dict:
        empty = {**BudgetLedger._aggregate([], []), "range_key": "24h", "alert_counts": {}, "circuits": []}
        if self._llm_runtime is None:
            return empty
        try:
            snapshot = await asyncio.to_thread(self._llm_runtime.get_overview, account, compact=True)
        except (OSError, sqlite3.Error):
            return empty
        if account != self._active_account():
            return empty
        return {**snapshot, "circuits": self._public_llm_circuits()}

    async def _handle_llm_metrics(self, request: web.Request) -> web.Response:
        if (auth_error := self._check_auth(request)) is not None:
            return auth_error
        range_key = request.query.get("range", "24h")
        if range_key not in {"24h", "7d"} or len(request.query.getall("range", [])) > 1:
            return web.json_response({"error": "统计范围只能是 24h 或 7d。"}, status=400)
        account = self._active_account()
        scope = "account" if account else "global"
        if self._llm_runtime is None:
            return web.json_response({
                **BudgetLedger._aggregate([], []), "range_key": range_key, "trend": [],
                "models": {}, "alerts": [], "circuits": [], "scope": scope,
            })
        try:
            data = await asyncio.to_thread(self._llm_runtime.get_metrics, range_key, account)
        except (OSError, sqlite3.Error):
            return _llm_service_unavailable()
        if account != self._active_account():
            return web.json_response({"error": "活跃账号已切换，请刷新统计。"}, status=409)
        models = data.pop("by_model")
        return web.json_response({
            **data, "models": {key: value for key, value in models.items() if _public_llm_model(key)},
            "circuits": self._public_llm_circuits(), "scope": scope,
        })

    def _llm_policy_response(self) -> web.Response:
        policy, revision = self._settings.get_llm_policy_and_revision()
        policy = {
            "smart_routing_enabled": self._config.llm_smart_routing_enabled,
            "context_summary_enabled": self._config.llm_context_summary_enabled,
            "cache_enabled": True,
            "retention_days": self._config.llm_budget_retention_days,
            **policy,
        }
        router = self._llm_runtime.router if self._llm_runtime is not None else ModelRouter(
            self._config, self._settings,
        )
        candidates = [item for item in router.candidate_inventory(policy)
                      if _public_llm_model(item["model"]) and _public_llm_model(item["id"])]
        return web.json_response({"policy": policy, "revision": revision, "candidates": candidates})

    async def _handle_llm_policy(self, request: web.Request) -> web.Response:
        if (auth_error := self._check_auth(request)) is not None:
            return auth_error
        if request.method in {"GET", "HEAD"}:
            return self._llm_policy_response()
        body = await self._read_json_object(request, max_bytes=32 * 1024)
        expected = _expected(body)
        if set(body) != {"revision", "policy"}:
            return web.json_response({"error": "请同时提交配置版本和策略。"}, status=400)
        try:
            await self._save_config("llm_policy", expected, self._settings.set_llm_policy, body["policy"], revision=body["revision"])
        except ValueError:
            return web.json_response({"error": "策略或配置版本无效。"}, status=400)
        except LLMPolicyConflictError:
            return web.json_response({"error": "配置版本已变化，请重新读取。"}, status=409)
        except OSError:
            return _llm_service_unavailable()
        return self._llm_policy_response()

    async def _handle_llm_reset_circuits(self, request: web.Request) -> web.Response:
        if (auth_error := self._check_auth(request)) is not None:
            return auth_error
        if await self._read_json_object(request, max_bytes=1024):
            return web.json_response({"error": "复位请求应为空对象。"}, status=400)
        if self._llm_runtime is not None:
            self._llm_runtime.reset_circuits()
        return web.json_response({"ok": True, "circuits": self._public_llm_circuits()})

    def _media_status(self) -> dict[str, Any]:
        return {
            "media_tools": self._settings.get_media_tools(self._config),
            "image_gen_quota": self._worker.image_gen_quota_snapshot(),
        }

    async def _handle_media_tools(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        body = await self._read_json_object(request, max_bytes=4096)
        try:
            await self._save_config("media_tools", _expected(body), self._settings.set_media_tools, body)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(self._media_status())

    @staticmethod
    def _voice_snapshot(source: Any, method: str, defaults: dict[str, Any]) -> dict[str, Any]:
        getter = getattr(source, method, None)
        result = defaults.copy()
        if not callable(getter):
            return result
        try:
            snapshot = getter()
        except Exception as exc:
            logger.warning("Voice dashboard %s failed (%s).", method, type(exc).__name__)
            return result
        if not isinstance(snapshot, dict):
            return result

        # Only public counters and short machine labels may cross the admin boundary.
        def valid_label(value: Any) -> bool:
            return isinstance(value, str) and bool(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}", value))

        for key, default in defaults.items():
            value = snapshot.get(key)
            if isinstance(default, str):
                if valid_label(value):
                    result[key] = value
            elif key == "failure_reasons":
                if isinstance(value, dict):
                    result[key] = {
                        reason: count for reason, count in value.items()
                        if valid_label(reason) and type(count) is int and count >= 0
                    }
            elif type(value) is int or (type(value) is float and math.isfinite(value)):
                if value >= 0:
                    result[key] = value
        if "status" in defaults and not valid_label(snapshot.get("service_status")):
            result["service_status"] = result["status"]
        return result

    async def _voice_media_status(self) -> dict[str, Any]:
        # The temp manager scans disk under its lock. Keep that work off the event loop.
        temp_files = await asyncio.to_thread(
            self._voice_snapshot, self._temp_media, "snapshot", _TEMP_UNAVAILABLE_SNAPSHOT,
        )
        return {
            "tts": self._voice_snapshot(self._tts, "metrics_snapshot", _TTS_UNAVAILABLE_METRICS),
            "temp_files": temp_files,
            "voice_policy": self._settings.get_voice_policy(self._config),
            "temp_policy": self._settings.get_temp_policy(self._config),
        }

    async def _handle_voice_media_status(self, request: web.Request) -> web.Response:
        if (auth_error := self._check_auth(request)) is not None:
            return auth_error
        return web.json_response(await self._voice_media_status())

    async def _handle_voice_media_policy(self, request: web.Request) -> web.Response:
        if (auth_error := self._check_auth(request)) is not None:
            return auth_error
        body = await self._read_json_object(request, max_bytes=4096)
        expected = _expected(body)
        if not body or body.keys() - {"voice_policy", "temp_policy"}:
            return web.json_response({"error": "请提交有效的语音或临时文件策略。"}, status=400)
        patches: dict[str, dict[str, Any]] = {}
        try:
            if "voice_policy" in body:
                patches["voice_policy"] = validate_voice_policy(body["voice_policy"])
            if "temp_policy" in body:
                patches["temp_policy"] = validate_temp_policy(body["temp_policy"])
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except (OverflowError, RecursionError):
            return web.json_response({"error": "策略参数无效。"}, status=400)
        try:
            def update_media():
                if "voice_policy" in patches:
                    self._settings.set_voice_policy(patches["voice_policy"])
                if "temp_policy" in patches:
                    self._settings.set_temp_policy(patches["temp_policy"])

            await self._save_config("voice_media", expected, update_media)
        except ValueError:
            return web.json_response({"error": "策略参数无效。"}, status=400)
        except OSError:
            return web.json_response({"error": "暂时无法保存语音与临时文件策略。"}, status=503)
        return web.json_response({
            "voice_policy": self._settings.get_voice_policy(self._config),
            "temp_policy": self._settings.get_temp_policy(self._config),
        })

    async def _handle_voice_media_actions(self, request: web.Request) -> web.Response:
        if (auth_error := self._check_auth(request)) is not None:
            return auth_error
        body = await self._read_json_object(request, max_bytes=1024)
        action = body.get("action")
        if body.keys() != {"action"} or not isinstance(action, str) or action not in _VOICE_MEDIA_ACTIONS:
            return web.json_response({"error": "请指定有效的语音服务操作。"}, status=400)
        tts = getattr(self, "_tts", None)
        temp_media = getattr(self, "_temp_media", None)
        extra: dict[str, Any] = {}
        if action == "reset_circuit":
            reset = getattr(tts, "reset_circuit", None)
            if not callable(reset):
                return web.json_response({"error": "尚未接入 TTS 服务。"}, status=503)
            try:
                reset()
            except Exception as exc:
                logger.warning("TTS circuit reset failed (%s).", type(exc).__name__)
                return web.json_response({"error": "语音服务操作失败，请稍后重试。"}, status=503)
            ok = True
            detail = "已解除 TTS 熔断状态。"
        elif action == "check_health":
            if self._demo_simulate is not None:
                return web.json_response({"error": "演示模式下无法检查语音服务健康状态。"}, status=503)
            check = getattr(tts, "check_health", None)
            if not callable(check):
                return web.json_response({"error": "尚未接入 TTS 服务。"}, status=503)
            try:
                ok = bool(await check())
            except Exception as exc:
                logger.warning("TTS health check failed (%s).", type(exc).__name__)
                return web.json_response({"error": "语音服务健康检查失败，请稍后重试。"}, status=503)
            detail = "语音服务健康检查通过。" if ok else "语音服务当前不可达。"
        elif action == "warmup":
            if self._demo_simulate is not None:
                return web.json_response({"error": "演示模式下无法预热语音服务。"}, status=503)
            warmup = getattr(tts, "warmup", None)
            if not callable(warmup):
                return web.json_response({"error": "尚未接入 TTS 服务。"}, status=503)
            try:
                ok = bool(await warmup(force=True))
            except Exception as exc:
                logger.warning("TTS warmup failed (%s).", type(exc).__name__)
                return web.json_response({"error": "语音服务预热失败，请稍后重试。"}, status=503)
            detail = "语音服务预热完成。" if ok else "语音服务预热未通过，请检查 TTS 服务。"
        else:
            cleanup = getattr(temp_media, "cleanup", None)
            if not callable(cleanup):
                return web.json_response({"error": "尚未接入临时文件管理。"}, status=503)
            try:
                removed = await asyncio.to_thread(cleanup)
            except Exception as exc:
                logger.warning("Temp media cleanup failed (%s).", type(exc).__name__)
                return web.json_response({"error": "清理临时文件失败，请稍后重试。"}, status=503)
            if type(removed) is not int or removed < 0:
                removed = 0
            ok = True
            detail = f"已清理 {removed} 个临时文件。"
            extra["removed"] = removed
        return web.json_response({
            "action": action,
            "ok": ok,
            "detail": detail,
            "status": await self._voice_media_status(),
            **extra,
        })

    async def _handle_group_policy(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        body = await self._read_json_object(request, max_bytes=_MAX_JSON_BYTES)
        expected = _expected(body)
        group_id = body.get("group_id")
        if not is_group_id(group_id) or group_id not in self._config.allowed_group_ids:
            return web.json_response({"error": "请选择白名单中的有效群号。"}, status=400)

        try:
            if body.keys() == {"group_id", "reset"} and body["reset"] is True:
                await self._save_config("group_policies", expected, self._settings.reset_group_policy, group_id)
            elif body.keys() == {"group_id", "policy"}:
                await self._save_config(
                    "group_policies", expected, self._settings.set_group_policy, group_id, body["policy"],
                    allowed_private_qq=self._config.allowed_private_qq,
                )
            else:
                raise ValueError("请提交 policy 对象或 reset: true。")
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

        policies = self._settings.get_group_policies()
        overrides = policies.get(group_id, {})
        return web.json_response({
            "group_id": group_id,
            "overrides": overrides,
            "effective": asdict(self._settings.resolve_group_policy(group_id, self._config)),
            "group_policies": policies,
        })

    async def _handle_set_mode(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        body = await self._read_json_object(request, max_bytes=_MAX_JSON_BYTES)
        expected = _expected(body)

        account_id = str(body.get("account_id") or "").strip()
        mode = str(body.get("mode") or "").strip()
        raw_prob = body.get("occasional_voice_prob")
        prob: float | None = None
        if raw_prob is not None:
            if isinstance(raw_prob, bool):
                return web.json_response({"error": "occasional_voice_prob 必须是 0~1 的数字。"}, status=400)
            try:
                prob = float(raw_prob)
            except (TypeError, ValueError, OverflowError):
                return web.json_response({"error": "occasional_voice_prob 必须是 0~1 的数字。"}, status=400)

        raw_vlang = body.get("voice_language")
        vlang = str(raw_vlang).strip() if raw_vlang is not None else None

        raw_multi_bubble = body.get("multi_bubble_enabled")
        if raw_multi_bubble is not None and not isinstance(raw_multi_bubble, bool):
            return web.json_response({"error": "multi_bubble_enabled 必须是布尔值。"}, status=400)
        multi_bubble: bool | None = raw_multi_bubble

        session = self._transport.session_state
        if not session.connected or not session.account_id:
            return web.json_response(
                {"error": "当前没有已连接的登录账号，请连接后再修改。"},
                status=409,
            )
        if not account_id or mode not in VALID_MODES:
            return web.json_response({"error": "请填写 account_id 并选择有效的 mode。"}, status=400)
        if prob is not None and not 0.0 <= prob <= 1.0:
            return web.json_response({"error": "occasional_voice_prob 必须是 0~1 的数字。"}, status=400)
        if vlang is not None and vlang.lower() not in VALID_VOICE_LANGUAGES:
            return web.json_response({"error": "voice_language 必须为 same 或 ja。"}, status=400)

        try:
            saved_mode, version = await self._save_config(
                "mode", expected, self._settings.set_mode,
                account_id,
                mode,
                active_account_id=session.account_id,
                occasional_voice_prob=prob,
                voice_language=vlang,
                multi_bubble_enabled=multi_bubble,
            )
        except AccountMismatchError:
            return web.json_response({"error": "当前登录账号已变更，请刷新后再保存。"}, status=409)

        return web.json_response(
            {
                "account_id": account_id,
                "mode": saved_mode,
                "version": version,
                "occasional_voice_prob": self._settings.get_occasional_voice_prob(),
                "voice_language": self._settings.get_voice_language(),
                "multi_bubble_enabled": self._settings.get_multi_bubble_enabled(),
            }
        )

    async def _handle_set_persona(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        body = await self._read_json_object(request, max_bytes=_MAX_PERSONA_BYTES)

        persona = str(body.get("persona") or "").strip()
        if not persona:
            return web.json_response({"error": "人设提示词不能为空。"}, status=400)
        if len(persona) > 2000:
            return web.json_response({"error": "人设提示词长度不能超过 2000 字。"}, status=400)
        try:
            persona.encode("utf-8")
        except UnicodeEncodeError:
            return web.json_response({"error": "人设提示词包含无效字符。"}, status=400)
        saved = await asyncio.to_thread(self._settings.set_persona, persona)

        return web.json_response({"persona": saved})

    async def _handle_persona_presets(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        body = await self._read_json_object(request, max_bytes=32 * 1024)
        action, name = body.get("action"), body.get("name")
        try:
            if action == "save" and body.keys() == {"action", "name", "persona"}:
                await asyncio.to_thread(self._settings.save_persona_preset, name, body["persona"])
            elif action == "delete" and body.keys() == {"action", "name"}:
                await asyncio.to_thread(self._settings.delete_persona_preset, name)
            elif action == "apply" and body.keys() == {"action", "name"}:
                await asyncio.to_thread(self._settings.apply_persona_preset, name)
            else:
                raise ValueError("请指定预设名称和有效操作，保存时需提供人设正文。")
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({
            "persona_presets": self._settings.get_persona_presets(),
            "persona": self._settings.get_persona(),
            "group_policies": self._settings.get_group_policies(),
        })

    async def _handle_memory_session(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        account = self._active_account()
        if not account:
            return web.json_response({"error": "当前没有已授权的在线账号。"}, status=409)
        chat_key = request.query.get("chat_key", "").strip()
        if len(request.query) != 1 or not chat_key:
            return web.json_response({"error": "请指定唯一会话。"}, status=400)
        messages, revision = await asyncio.to_thread(
            self._worker.memory.session_snapshot, account, chat_key
        )
        return web.json_response({
            "account_id": account, "chat_key": chat_key, "revision": revision,
            "messages": [{"index": index, **asdict(msg)} for index, msg in enumerate(messages)],
        })

    def _invalidate_soma_memory(self, account, *, chat_key="", memory_id="",
                                memory_ids=(), scope_clear=False):
        if self._soma_engine is None:
            return True
        try:
            checker = getattr(self._soma_engine, "invalidate_memory_events_status", None)
            if callable(checker):
                result = checker(account, chat_key=chat_key, memory_id=memory_id,
                                 memory_ids=memory_ids, scope_clear=scope_clear)
                if not result.get("ok"):
                    logger.warning("Soma memory event invalidation queued or degraded (%s).",
                                   result.get("code", ""))
                return bool(result.get("ok"))
            self._soma_engine.invalidate_memory_events(
                account, chat_key=chat_key, memory_id=memory_id,
                memory_ids=memory_ids, scope_clear=scope_clear,
            )
            return True
        except Exception:
            logger.warning("Soma memory event invalidation unavailable.")
            return False

    async def _handle_delete_item(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        body = await self._read_json_object(request, max_bytes=4096)
        revision = body.get("revision")
        if not isinstance(revision, str) or not revision.strip():
            return web.json_response({"error": "请提供有效的会话版本。"}, status=400)
        account = self._active_account()
        if not account:
            return web.json_response({"error": "当前没有已授权的在线账号。"}, status=409)
        chat_key, index = body.get("chat_key"), body.get("index")
        if (
            body.keys() - {"chat_key", "index", "revision"}
            or not isinstance(chat_key, str) or not chat_key.strip()
            or type(index) is not int or index < 0
        ):
            return web.json_response({"error": "请指定有效会话和非负整数索引。"}, status=400)
        try:
            removed = await asyncio.to_thread(
                self._worker.memory.delete_message,
                account, chat_key, index, expected_revision=revision,
                **({"on_deleted": lambda memory_id: self._invalidate_soma_memory(
                    account, chat_key=chat_key.strip(), memory_id=memory_id, scope_clear=False,
                )} if self._soma_engine is not None else {}),
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        if not removed:
            return web.json_response({"error": "该消息不存在。"}, status=404)
        return web.json_response({"deleted": True})

    async def _handle_clear_memory(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        active_account = self._active_account()
        if not active_account:
            return web.json_response({"error": "当前没有已授权的在线账号。"}, status=409)

        body = await self._read_json_object(request, max_bytes=_MAX_JSON_BYTES)

        account_id = body.get("account_id")
        chat_key = body.get("chat_key")
        if type(account_id) is int and account_id > 0:
            account_id = str(account_id)
        # The memory store uses a colon to delimit the account from its chat key.
        valid_account = isinstance(account_id, str) and bool(account_id.strip()) and ":" not in account_id
        valid_chat = isinstance(chat_key, str) and bool(chat_key.strip())
        if body.keys() == {"account_id", "chat_key"} and valid_account and valid_chat:
            if account_id.strip() != active_account:
                return web.json_response({"error": "只能清理当前活跃账号的记忆。"}, status=409)
            cleared = await asyncio.to_thread(
                self._worker.memory.clear_chat, active_account, chat_key
            )
            await asyncio.to_thread(self._invalidate_soma_memory, active_account,
                                    chat_key=chat_key.strip(), scope_clear=True)
            await self._worker.reset_agy_session(active_account, chat_key)
        elif body.keys() == {"scope", "account_id"} and body["scope"] == "account" and valid_account:
            if account_id.strip() != active_account:
                return web.json_response({"error": "只能清理当前活跃账号的记忆。"}, status=409)
            cleared = await asyncio.to_thread(self._worker.memory.clear_all, active_account)
            await asyncio.to_thread(self._invalidate_soma_memory, active_account, scope_clear=True)
            await self._worker.reset_all_agy_sessions(active_account)
        elif body.keys() == {"scope", "confirm"} and body["scope"] == "all" and body["confirm"] is True:
            # Cross-account wipes are forbidden: "all" only clears the active account.
            cleared = await asyncio.to_thread(self._worker.memory.clear_all, active_account)
            await asyncio.to_thread(self._invalidate_soma_memory, active_account, scope_clear=True)
            await self._worker.reset_all_agy_sessions(active_account)
        else:
            return web.json_response({"error": "请明确指定会话、账号或已确认的全量清理范围。"}, status=400)
        return web.json_response({"cleared": cleared})

    def _long_memory_session_current(self, request, session) -> bool:
        current = self._transport.session_state
        return (
            current.connected and current.authorized and current.account_id == session.account_id
            and current.connection_id == session.connection_id
            and request.headers.get("X-Memory-Account", session.account_id) == session.account_id
        )

    async def _handle_list_long_memory(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        session = self._transport.session_state
        if not session.account_id or not self._long_memory_session_current(request, session):
            return web.json_response({"error": "活跃账号已切换或未授权，请刷新。"}, status=409)
        try:
            filters = _memory_filters(request.query)
        except ValueError:
            return web.json_response({"error": "长期记忆筛选参数无效。"}, status=400)
        store = self._worker.long_memory
        if store is None:
            page = {"items": [], "next_cursor": None, "counts": dict.fromkeys((*MEMORY_STATUSES, "duplicate"), 0)}
        else:
            page = await asyncio.to_thread(store.query_facts, session.account_id, dashboard=True, **filters)
        if not self._long_memory_session_current(request, session):
            return web.json_response({"error": "活跃账号已切换，请刷新。"}, status=409)
        return web.json_response({
            "account_id": session.account_id,
            "chat_key": filters.get("chat_key", ""),
            "facts": [
                {
                    **_memory_fact_payload(fact), "merge_available": fact.id in page.get("merge_ids", ()),
                    "source_type": page.get("origins", {}).get(fact.id, fact.source),
                }
                for fact in page["items"]
            ],
            "next_cursor": _js_integer(page["next_cursor"]),
            "counts": page["counts"],
            "telemetry": store.telemetry_snapshot(account_id=session.account_id) if store is not None else {},
        })

    async def _handle_list_memory_backups(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        store = self._worker.long_memory
        backups = await asyncio.to_thread(store.list_backups) if store is not None else []
        return web.json_response({
            "backups": backups,
            "policy": self._settings.get_memory_backup_policy(self._config),
            "safety_note": (
                "代码版本回滚只切换程序版本。用户数据恢复会替换记忆数据库，并重新应用同目录保留的隐私删除记录。"
            ),
        })

    async def _handle_memory_backup_policy(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        body = await self._read_json_object(request, max_bytes=1024)
        expected = _expected(body)
        if body.keys() != {"keep_count", "max_age_days"}:
            return web.json_response({"error": "请提交 keep_count 和 max_age_days。"}, status=400)
        try:
            policy = await self._save_config("memory_backup_policy", expected, self._settings.set_memory_backup_policy, **body)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except OSError:
            return web.json_response({"error": "暂时无法保存备份保留策略。"}, status=503)
        return web.json_response({"policy": policy})

    async def _handle_add_long_memory(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        session = self._transport.session_state
        if not session.account_id or not self._long_memory_session_current(request, session):
            return web.json_response({"error": "活跃账号已切换或未授权，请刷新。"}, status=409)
        store = self._worker.long_memory
        if store is None:
            return web.json_response({"error": "长期记忆未初始化。"}, status=503)
        body = await self._read_json_object(request, max_bytes=4096)
        chat_key = body.get("chat_key")
        content = body.get("content")
        if body.keys() - {"chat_key", "content", "category", "kind", "pinned", "retention"}:
            return web.json_response({"error": "包含不支持的记忆字段。"}, status=400)
        if not _is_valid_chat_key(chat_key) or not _valid_memory_content(content):
            return web.json_response({"error": "请选择有效会话并填写 1–160 字的内容。"}, status=400)
        category = body.get("category", "fact")
        kind = body.get("kind", "fact")
        pinned = body.get("pinned", False)
        retention = body.get("retention", "normal")
        if not isinstance(category, str) or category.strip().lower() not in VALID_FACT_CATEGORIES:
            return web.json_response({"error": "记忆分类无效。"}, status=400)
        category = category.strip().lower()
        chat_key = chat_key.strip()
        if chat_key.startswith("private:") and category != "fact":
            return web.json_response({"error": "私聊长期记忆仅支持常规事实分类。"}, status=400)
        if kind not in MEMORY_KINDS or type(pinned) is not bool or retention not in ("normal", "permanent"):
            return web.json_response({"error": "记忆类型、置顶或保留方式无效。"}, status=400)

        def add():
            if not self._long_memory_session_current(request, session):
                raise AccountMismatchError("Active account changed")
            return store.add_fact(
                session.account_id, chat_key, content.strip(), importance=0.9, source="manual",
                category=category, kind=kind, pinned=pinned, retention=retention,
                subject_id=chat_key if chat_key.startswith("group:") else chat_key[8:],
                **({"expires_at": None} if retention == "permanent" else {}),
            )

        try:
            fact = await asyncio.to_thread(add)
        except AccountMismatchError:
            return web.json_response({"error": "活跃账号已切换，请刷新。"}, status=409)
        if not self._long_memory_session_current(request, session):
            return web.json_response({"error": "活跃账号已切换，请刷新。"}, status=409)
        if fact is None:
            return web.json_response({"error": "记忆内容过短、无效或包含敏感信息，未保存。"}, status=400)
        return web.json_response({"fact": _memory_fact_payload(fact)})

    async def _handle_mutate_long_memory(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        session = self._transport.session_state
        if not session.account_id or not self._long_memory_session_current(request, session):
            return web.json_response({"error": "活跃账号已切换或未授权，请刷新。"}, status=409)
        store = self._worker.long_memory
        if store is None:
            return web.json_response({"error": "长期记忆未初始化。"}, status=503)
        body = await self._read_json_object(request, max_bytes=4096)
        action = request.path.rsplit("/", 1)[-1]
        try:
            fact_id = _positive_sql_int(body.get("id"))
            revision = _positive_sql_int(body.get("revision"))
            changes = _memory_changes(action, {key: value for key, value in body.items() if key not in ("id", "revision")})
        except ValueError:
            return web.json_response({"error": "记忆编号、版本或操作参数无效。"}, status=400)
        method = {
            "update": store.update_fact,
            "pin": store.update_fact,
            "archive": store.archive_fact,
            "restore": store.restore_fact,
            "resolve-conflict": store.resolve_conflict,
            "merge-duplicate": store.merge_duplicate,
            "delete": store.delete_fact,
        }[action]

        def invalidate_evidence(chat_key, event_ids):
            self._invalidate_soma_memory(
                session.account_id, chat_key=chat_key, memory_ids=event_ids, scope_clear=False,
            )

        def mutate():
            if not self._long_memory_session_current(request, session):
                raise AccountMismatchError("Active account changed")
            if action == "delete" and self._soma_engine is not None:
                return store.delete_fact(session.account_id, fact_id, expected_revision=revision,
                                         on_deleted=invalidate_evidence)
            return method(session.account_id, fact_id, expected_revision=revision, **changes)

        try:
            result = await asyncio.to_thread(mutate)
        except (FactRevisionConflictError, AccountMismatchError):
            return web.json_response({"error": "记忆版本或活跃账号已变化，请刷新后重试。"}, status=409)
        except ValueError:
            return web.json_response({"error": "内容无效、包含敏感信息，或当前记忆状态不支持这项操作。"}, status=400)
        if not self._long_memory_session_current(request, session):
            return web.json_response({"error": "活跃账号已切换，请刷新。"}, status=409)
        if not result:
            return web.json_response({"error": "该长期记忆不存在。"}, status=404)
        if result is True:
            return web.json_response({"deleted": True} if action == "delete" else {"ok": True})
        return web.json_response({"fact": _memory_fact_payload(result)})

    async def _handle_clear_long_memory(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        account = self._active_account()
        if not account:
            return web.json_response({"error": "当前没有已授权的在线账号。"}, status=409)
        if self._worker.long_memory is None:
            return web.json_response({"cleared": 0})
        body = await self._read_json_object(request, max_bytes=1024)
        chat_key = body.get("chat_key")
        if body.keys() == {"chat_key"} and _is_valid_chat_key(chat_key):
            cleared = await asyncio.to_thread(
                self._worker.long_memory.clear_chat_facts, account, chat_key.strip()
            )
            await asyncio.to_thread(self._invalidate_soma_memory, account, chat_key=chat_key.strip())
        elif body.keys() == {"scope", "confirm"} and body["scope"] == "account" and body["confirm"] is True:
            cleared = await asyncio.to_thread(self._worker.long_memory.clear_all_facts, account)
            await asyncio.to_thread(self._invalidate_soma_memory, account)
        else:
            return web.json_response({"error": "请明确指定要清空的会话或确认清空当前账号长期记忆。"}, status=400)
        return web.json_response({"cleared": cleared})

    async def _handle_reset_agy_session(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        account = self._active_account()
        if not account:
            return web.json_response({"error": "当前没有已授权的在线账号。"}, status=409)
        body = await self._read_json_object(request, max_bytes=1024)
        chat_key = body.get("chat_key")
        if body.keys() != {"chat_key"} or not _is_valid_chat_key(chat_key):
            return web.json_response({"error": "请指定有效会话 chat_key。"}, status=400)
        reset = await self._worker.reset_agy_session(account, chat_key.strip())
        return web.json_response({"reset": reset})

    async def _handle_set_agy_model(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        if not self._config.agy_enabled:
            return web.json_response({"error": "当前未启用 Antigravity (AGY) 路由。"}, status=409)
        body = await self._read_json_object(request, max_bytes=1024)
        expected = _expected(body)
        try:
            if body.keys() == {"reset"} and body["reset"] is True:
                override = await self._save_config("agy_model", expected, self._settings.set_agy_model, "")
            elif body.keys() == {"model"}:
                raw_model = body["model"]
                if not isinstance(raw_model, str) or not raw_model.strip():
                    raise ValueError("模型名不能为空；如需恢复默认请提交 reset: true。")
                override = await self._save_config("agy_model", expected, self._settings.set_agy_model, raw_model)
            else:
                raise ValueError("请提交 model 字段或 reset: true。")
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        self._worker.reset_agy_circuit()
        return web.json_response({
            "agy_model": self._settings.get_agy_model(self._config.agy_model),
            "agy_model_override": override,
            "agy_model_default": self._config.agy_model,
            "agy_circuit": self._worker.agy_circuit_status(),
        })

    async def _handle_reset_agy_circuit(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        if not self._config.agy_enabled:
            return web.json_response({"error": "当前未启用 Antigravity (AGY) 路由。"}, status=409)
        body = await self._read_json_object(request, max_bytes=512)
        if body:
            return web.json_response({"error": "此接口不接受多余参数。"}, status=400)
        self._worker.reset_agy_circuit()
        return web.json_response({"agy_circuit": self._worker.agy_circuit_status()})

    async def _handle_dialogue_policy(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        defaults = dialogue_policy_defaults()
        if request.method == "GET":
            return web.json_response({
                "dialogue_policy": self._settings.get_dialogue_policy(),
                "defaults": defaults,
            })
        body = await self._read_json_object(request, max_bytes=4096)
        expected = _expected(body)
        if not body:
            return web.json_response({"error": "请提交对话策略字段或 reset: true。"}, status=400)
        try:
            if body.keys() == {"reset"} and body["reset"] is True:
                updated = await self._save_config("dialogue_policy", expected, self._settings.reset_dialogue_policy)
            elif body.keys() == {"dialogue_policy"}:
                if not isinstance(body["dialogue_policy"], dict) or not body["dialogue_policy"]:
                    raise ValueError("dialogue_policy 必须为非空对象。")
                updated = await self._save_config(
                    "dialogue_policy", expected, self._settings.set_dialogue_policy, body["dialogue_policy"]
                )
            else:
                updated = await self._save_config("dialogue_policy", expected, self._settings.set_dialogue_policy, body)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"dialogue_policy": updated, "defaults": defaults})

    async def _handle_dialogue_decisions(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        runtime = getattr(self, "_llm_runtime", None)
        engine = getattr(runtime, "dialogue_engine", None) if runtime is not None else None
        raw = engine.decision_log.snapshot() if engine is not None else ()
        allowed_keys = (
            "timestamp", "chat_type", "mode", "intent", "emotion",
            "length_tier", "memory_mode", "bubble_plan", "sticker_gate", "anti_repeat_flags",
        )
        decisions = []
        for entry in reversed(raw[-60:]):
            clean = {k: entry.get(k) for k in allowed_keys}
            flags = clean.get("anti_repeat_flags")
            clean["anti_repeat_flags"] = list(flags) if isinstance(flags, (list, tuple)) else []
            decisions.append(clean)
        return web.json_response({"decisions": decisions})
