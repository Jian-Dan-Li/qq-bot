from __future__ import annotations

import asyncio
from dataclasses import asdict

from aiohttp import web

from ._group_policy import is_group_id
from .settings import VALID_MODES, VALID_VOICE_LANGUAGES, AccountMismatchError


class SettingsHandlers:
    async def _handle_group_policy(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        body = await self._read_json_object(request)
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

        body = await self._read_json_object(request)

        account_id = str(body.get("account_id") or "").strip()
        mode = str(body.get("mode") or "").strip()
        raw_prob = body.get("occasional_voice_prob")
        prob: float | None = None
        if raw_prob is not None:
            try:
                prob = float(raw_prob)
            except (TypeError, ValueError, OverflowError):
                return web.json_response({"error": "occasional_voice_prob 必须是 0~1 的数字。"}, status=400)

        raw_vlang = body.get("voice_language")
        vlang = str(raw_vlang).strip() if raw_vlang is not None else None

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
            }
        )

    async def _handle_set_persona(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        body = await self._read_json_object(request)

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

        body = await self._read_json_object(request)

        account_id = body.get("account_id")
        chat_key = body.get("chat_key")
        if type(account_id) is int and account_id > 0:
            account_id = str(account_id)
        # The memory store uses a colon to delimit the account from its chat key.
        valid_account = isinstance(account_id, str) and bool(account_id.strip()) and ":" not in account_id
        valid_chat = isinstance(chat_key, str) and bool(chat_key.strip())
        if body.keys() == {"account_id", "chat_key"} and valid_account and valid_chat:
            cleared = self._worker.memory.clear_chat(account_id, chat_key)
        elif body.keys() == {"scope", "account_id"} and body["scope"] == "account" and valid_account:
            cleared = self._worker.memory.clear_all(account_id)
        elif body.keys() == {"scope", "confirm"} and body["scope"] == "all" and body["confirm"] is True:
            cleared = self._worker.memory.clear_all()
        else:
            return web.json_response({"error": "请明确指定会话、账号或已确认的全量清理范围。"}, status=400)
        return web.json_response({"cleared": cleared})
