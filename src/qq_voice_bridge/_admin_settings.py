from __future__ import annotations

import asyncio
import re
import sqlite3
from dataclasses import asdict
from typing import Any

from aiohttp import web

from ._group_policy import is_group_id
from ._llm_budget import BudgetLedger
from ._llm_router import ModelRouter
from .long_memory import VALID_FACT_CATEGORIES
from .settings import (
    VALID_MODES, VALID_VOICE_LANGUAGES, AccountMismatchError, LLMPolicyConflictError, validate_llm_model,
)

_VALID_CHAT_KEY_RE = re.compile(r"^(?:private|group):[0-9]{1,20}$", re.ASCII)
_MAX_JSON_BYTES = 64 * 1024
_MAX_PERSONA_BYTES = 32 * 1024


def _is_valid_chat_key(value: object) -> bool:
    return isinstance(value, str) and bool(_VALID_CHAT_KEY_RE.fullmatch(value.strip()))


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

    async def _handle_list_long_memory(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        account = self._active_account()
        if not account:
            return web.json_response({"error": "当前没有已授权的在线账号。"}, status=409)
        if self._worker.long_memory is None:
            return web.json_response({"account_id": account, "facts": []})
        if set(request.query.keys()) - {"chat_key"}:
            return web.json_response({"error": "包含不支持的查询参数。"}, status=400)
        chat_key_raw = request.query.get("chat_key", "").strip()
        if chat_key_raw and not _is_valid_chat_key(chat_key_raw):
            return web.json_response({"error": "会话标识 chat_key 无效。"}, status=400)
        chat_key = chat_key_raw or None
        facts = await asyncio.to_thread(
            self._worker.long_memory.list_facts,
            account,
            chat_key=chat_key,
            limit=120,
        )
        return web.json_response({
            "account_id": account,
            "chat_key": chat_key or "",
            "facts": [fact.to_dict() for fact in facts],
        })

    async def _handle_add_long_memory(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        account = self._active_account()
        if not account:
            return web.json_response({"error": "当前没有已授权的在线账号。"}, status=409)
        if self._worker.long_memory is None:
            return web.json_response({"error": "长期记忆未初始化。"}, status=503)
        body = await self._read_json_object(request, max_bytes=4096)
        if body.keys() - {"chat_key", "content", "category"}:
            return web.json_response({"error": "仅支持 chat_key、content 与 category 字段。"}, status=400)
        chat_key = body.get("chat_key")
        content = body.get("content")
        raw_cat = body.get("category", "fact")
        if not isinstance(raw_cat, str) or raw_cat.strip().lower() not in VALID_FACT_CATEGORIES:
            return web.json_response({"error": "记忆分类必须是 fact、member、slang 或 moment。"}, status=400)
        category = raw_cat.strip().lower()
        if not _is_valid_chat_key(chat_key):
            return web.json_response({"error": "请选择有效的会话标识（如 private:QQ号 或 group:群号）。"}, status=400)
        if chat_key.strip().startswith("private:") and category != "fact":
            return web.json_response({"error": "私聊长期记忆仅支持常规事实（fact）分类。"}, status=400)
        if not isinstance(content, str) or not content.strip() or len(content.strip()) > 160:
            return web.json_response({"error": "记忆内容不能为空且不超过 160 字。"}, status=400)
        fact = await asyncio.to_thread(
            self._worker.long_memory.add_fact,
            account,
            chat_key.strip(),
            content.strip(),
            importance=0.9,
            source="manual",
            category=category,
        )
        if fact is None:
            return web.json_response({"error": "记忆内容过短、无效或包含敏感信息，未保存。"}, status=400)
        return web.json_response({"fact": fact.to_dict()})

    async def _handle_delete_long_memory(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        account = self._active_account()
        if not account:
            return web.json_response({"error": "当前没有已授权的在线账号。"}, status=409)
        if self._worker.long_memory is None:
            return web.json_response({"error": "长期记忆未初始化。"}, status=503)
        body = await self._read_json_object(request, max_bytes=1024)
        fact_id = body.get("id")
        if body.keys() != {"id"} or type(fact_id) is not int or fact_id <= 0:
            return web.json_response({"error": "请提供有效的正整数记忆 ID。"}, status=400)
        removed = await asyncio.to_thread(self._worker.long_memory.delete_fact, account, fact_id)
        if not removed:
            return web.json_response({"error": "该长期记忆不存在。"}, status=404)
        return web.json_response({"deleted": True})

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
