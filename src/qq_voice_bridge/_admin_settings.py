from __future__ import annotations

import asyncio
import time
import re
import sqlite3
from dataclasses import asdict
from typing import Any

from aiohttp import web

from ._group_policy import is_group_id
from ._llm_budget import BudgetLedger
from ._llm_router import ModelRouter
from ._memory_intelligence import MEMORY_KINDS, MEMORY_STATUSES
from .long_memory import FactRevisionConflictError, VALID_FACT_CATEGORIES
from .settings import (
    VALID_MODES, VALID_VOICE_LANGUAGES, AccountMismatchError, LLMPolicyConflictError, validate_llm_model,
)

_VALID_CHAT_KEY_RE = re.compile(r"^(?:private|group):[0-9]{1,20}$", re.ASCII)
_MAX_JSON_BYTES = 64 * 1024
_MAX_PERSONA_BYTES = 32 * 1024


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
        if set(body) != {"revision", "policy"}:
            return web.json_response({"error": "请同时提交配置版本和策略。"}, status=400)
        try:
            await asyncio.to_thread(self._settings.set_llm_policy, body["policy"], revision=body["revision"])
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
            await asyncio.to_thread(self._settings.set_media_tools, body)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(self._media_status())

    async def _handle_group_policy(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        body = await self._read_json_object(request, max_bytes=_MAX_JSON_BYTES)
        group_id = body.get("group_id")
        if not is_group_id(group_id) or group_id not in self._config.allowed_group_ids:
            return web.json_response({"error": "请选择白名单中的有效群号。"}, status=400)

        try:
            if body.keys() == {"group_id", "reset"} and body["reset"] is True:
                await asyncio.to_thread(self._settings.reset_group_policy, group_id)
            elif body.keys() == {"group_id", "policy"}:
                await asyncio.to_thread(
                    self._settings.set_group_policy, group_id, body["policy"],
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
            saved_mode, version = self._settings.set_mode(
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
        saved = self._settings.set_persona(persona)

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
        messages, revision = self._worker.memory.session_snapshot(account, chat_key)
        return web.json_response({
            "account_id": account, "chat_key": chat_key, "revision": revision,
            "messages": [{"index": index, **asdict(msg)} for index, msg in enumerate(messages)],
        })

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
            removed = self._worker.memory.delete_message(
                account, chat_key, index, expected_revision=revision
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
            cleared = self._worker.memory.clear_chat(active_account, chat_key)
            await self._worker.reset_agy_session(active_account, chat_key)
        elif body.keys() == {"scope", "account_id"} and body["scope"] == "account" and valid_account:
            if account_id.strip() != active_account:
                return web.json_response({"error": "只能清理当前活跃账号的记忆。"}, status=409)
            cleared = self._worker.memory.clear_all(active_account)
            await self._worker.reset_all_agy_sessions(active_account)
        elif body.keys() == {"scope", "confirm"} and body["scope"] == "all" and body["confirm"] is True:
            # Cross-account wipes are forbidden: "all" only clears the active account.
            cleared = self._worker.memory.clear_all(active_account)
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

        def mutate():
            if not self._long_memory_session_current(request, session):
                raise AccountMismatchError("Active account changed")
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
        elif body.keys() == {"scope", "confirm"} and body["scope"] == "account" and body["confirm"] is True:
            cleared = await asyncio.to_thread(self._worker.long_memory.clear_all_facts, account)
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
        try:
            if body.keys() == {"reset"} and body["reset"] is True:
                override = await asyncio.to_thread(self._settings.set_agy_model, "")
            elif body.keys() == {"model"}:
                raw_model = body["model"]
                if not isinstance(raw_model, str) or not raw_model.strip():
                    raise ValueError("模型名不能为空；如需恢复默认请提交 reset: true。")
                override = await asyncio.to_thread(self._settings.set_agy_model, raw_model)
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
