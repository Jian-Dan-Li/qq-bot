from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import re
from dataclasses import asdict
from pathlib import Path
from time import monotonic
from typing import Any, Awaitable, Callable
from uuid import uuid4

from aiohttp import BodyPartReader, MultipartReader, StreamReader, web
from aiohttp.http_exceptions import BadHttpMessage

from ._diagnostics import run_diagnostics
from ._group_policy import is_group_id
from ._health_stats import HealthStats
from .config import BridgeConfig, normalize_admin_hostname
from .models import SessionState
from .onebot_client import OneBotTransport
from .settings import (
    TTS_RANGES, VALID_MODES, VALID_VOICE_LANGUAGES, AccountMismatchError, AccountSettingsStore,
    validate_tts_tuning,
)
from .stickers import MAX_STICKER_BYTES, STICKER_CATEGORIES, StickerStore
from .tts_client import MAX_WAV_BYTES, PreviewTTSClient, TTSError, tts_tuning_defaults
from .worker import BridgeWorker

logger = logging.getLogger(__name__)

DemoSimulateCallback = Callable[[str, str], Awaitable[dict[str, Any]]]
DemoMessagesCallback = Callable[[], list[dict[str, Any]]]


_PACKAGE_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _PACKAGE_DIR / "templates"
_RELEASE_ID_PATH = _PACKAGE_DIR.parent.parent / ".release_id"
_ADMIN_ASSET_FILES = {
    "/assets/admin.js": ("text/javascript", "admin.js"),
    "/assets/admin.css": ("text/css", "admin.css"),
}
_ADMIN_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
    "media-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)
_HOST_PATTERN = re.compile(r"(\[[0-9a-f:.]+\]|[a-z0-9.-]+)(?::([0-9]{1,5}))?", re.ASCII)
_MAX_REQUEST_BYTES = 20 * 1024 * 1024
_MAX_DIAGNOSTICS_BYTES = 1024
_DIAGNOSTICS_READ_TIMEOUT_SECONDS = 2
_JSON_READ_TIMEOUT_SECONDS = 5
_UPLOAD_CHUNK_BYTES = 64 * 1024
_UPLOAD_READ_TIMEOUT_SECONDS = 60
_MAX_UPLOAD_FILES = 10
_MAX_CATEGORY_BYTES = 128

_APP_ICON = """<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 64 64">
<rect width="64" height="64" rx="14" fill="#5346A8"/>
<path d="M14 28v8m9-17v26m9-33v40m9-33v26m9-17v8"
 stroke="#FFF" stroke-width="5" stroke-linecap="round"/></svg>"""


def _read_admin_asset(filename: str) -> str:
    path = _TEMPLATES_DIR / filename
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f"Cannot read Admin Server asset {path}: {exc}") from exc


def __getattr__(name: str) -> Any:
    if name == "ADMIN_HTML":
        return _read_admin_asset("admin.html")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


async def _read_json_object(request: web.Request, *, max_bytes: int | None = None) -> dict[str, Any]:
    try:
        async with asyncio.timeout(_JSON_READ_TIMEOUT_SECONDS):
            return await _parse_json_object(request, max_bytes)
    except TimeoutError:
        error = web.HTTPRequestTimeout(
            text=json.dumps({"error": "读取请求体超时。"}), content_type="application/json",
        )
        error.force_close()
        raise error from None


async def _parse_json_object(request: web.Request, max_bytes: int | None) -> dict[str, Any]:
    try:
        if max_bytes is None:
            body = await request.json()
        else:
            if request.content_length is not None and request.content_length > max_bytes:
                raise web.HTTPRequestEntityTooLarge(max_size=max_bytes, actual_size=request.content_length)
            raw = bytearray()
            while chunk := await request.content.read(max_bytes + 1 - len(raw)):
                raw.extend(chunk)
                if len(raw) > max_bytes:
                    raise web.HTTPRequestEntityTooLarge(max_size=max_bytes, actual_size=len(raw))
            body = json.loads(raw.decode(request.charset or "utf-8")) if raw else {}
    except (ValueError, LookupError, RecursionError):
        error = "请求体必须是合法 JSON。"
    else:
        if isinstance(body, dict):
            return body
        error = "请求体必须是 JSON 对象。"
    raise web.HTTPBadRequest(text=json.dumps({"error": error}), content_type="application/json")


def _release_id() -> str:
    value = os.getenv("QQ_BRIDGE_RELEASE_ID", "").strip()
    if value:
        return value
    try:
        return _RELEASE_ID_PATH.read_text(encoding="utf-8").strip() or "dev"
    except (OSError, UnicodeError):
        return "dev"


class _UploadStream:
    """Count raw multipart bytes, including fields, framing and trailing bytes."""

    def __init__(self, stream: StreamReader) -> None:
        self._stream = stream
        self._size = 0
        self._unread = b""

    def _count(self, data: bytes) -> bytes:
        self._size += len(data)
        if self._size > _MAX_REQUEST_BYTES:
            raise web.HTTPRequestEntityTooLarge(max_size=_MAX_REQUEST_BYTES, actual_size=self._size)
        return data

    async def read(self, size: int) -> bytes:
        prefix, self._unread = self._unread[:size], self._unread[size:]
        remaining = min(size - len(prefix), _MAX_REQUEST_BYTES - self._size + 1)
        if not remaining:
            return prefix
        return prefix + self._count(await self._stream.read(remaining))

    async def readline(self, *, max_line_length: int | None = None) -> bytes:
        prefix, end, self._unread = self._unread.partition(b"\n")
        if max_line_length is not None and len(prefix) >= max_line_length:
            raise ValueError("Multipart line is too long")
        if end:
            return prefix + end
        if max_line_length is None:
            suffix = await self._stream.readline()
        else:
            suffix = await self._stream.readline(max_line_length=max_line_length - len(prefix))
        line = prefix + self._count(suffix)
        if max_line_length is not None and len(line) > max_line_length:
            raise ValueError("Multipart line is too long")
        return line

    def at_eof(self) -> bool:
        return not self._unread and self._stream.at_eof()

    def unread_data(self, data: bytes) -> None:
        # Keep aiohttp's boundary lookahead local so the raw bytes are counted once.
        self._unread = data + self._unread


class AdminServer:
    """Loopback-only HTTP server for reply mode, persona, memory, and observability."""

    def __init__(
        self,
        config: BridgeConfig,
        settings: AccountSettingsStore,
        transport: OneBotTransport,
        worker: BridgeWorker,
        *,
        health_stats: HealthStats | None = None,
        sticker_store: StickerStore | None = None,
        tts_client: PreviewTTSClient | None = None,
        demo_simulate: DemoSimulateCallback | None = None,
        demo_messages: DemoMessagesCallback | None = None,
    ) -> None:
        self._admin_html = _read_admin_asset("admin.html")
        self._admin_assets = {
            route: (content_type, _read_admin_asset(filename))
            for route, (content_type, filename) in _ADMIN_ASSET_FILES.items()
        }
        self._config = config
        self._health_stats = health_stats if health_stats is not None else HealthStats()
        self._tts = tts_client
        self._preview_lock = asyncio.Lock()
        self._preview_next = 0.0
        self._diagnostic_lock = asyncio.Lock()
        self._diagnostic_next = 0.0
        self._settings = settings
        self._transport = transport
        self._worker = worker
        self._stickers = sticker_store or StickerStore(config.stickers_dir)
        self._demo_simulate = demo_simulate
        self._demo_messages = demo_messages
        self._allowed_hosts = {"127.0.0.1", "localhost", "::1", *config.admin_allowed_hosts}
        self._upload_slots = asyncio.Semaphore(2)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._app = self._build_app()

    @property
    def app(self) -> web.Application:
        return self._app

    def _build_app(self) -> web.Application:
        app = web.Application(
            client_max_size=_MAX_REQUEST_BYTES,
            middlewares=[self._handle_internal_error, self._validate_host],
            handler_args={"lingering_time": 0},
        )
        app.on_response_prepare.append(self._set_response_headers)
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/manifest.json", self._handle_manifest)
        app.router.add_get("/assets/app-icon.svg", self._handle_app_icon)
        app.router.add_get("/healthz", self._handle_healthz)
        for path in self._admin_assets:
            app.router.add_get(path, self._handle_asset)
        app.router.add_get("/api/status", self._handle_status)
        app.router.add_post("/api/diagnostics", self._handle_diagnostics)
        app.router.add_post("/api/mode", self._handle_set_mode)
        app.router.add_post("/api/group-policy", self._handle_group_policy)
        app.router.add_post("/api/persona", self._handle_set_persona)
        app.router.add_post("/api/persona-presets", self._handle_persona_presets)
        app.router.add_post("/api/tts/tuning", self._handle_tts_tuning)
        app.router.add_post("/api/tts/preview", self._handle_tts_preview)
        app.router.add_get("/api/memory/session", self._handle_memory_session)
        app.router.add_post("/api/memory/delete-item", self._handle_delete_item)
        app.router.add_post("/api/memory/clear", self._handle_clear_memory)
        app.router.add_post("/api/stickers/settings", self._handle_set_sticker_settings)
        app.router.add_post("/api/stickers/upload", self._handle_upload_stickers)
        app.router.add_get("/api/stickers/{category}/{filename}", self._handle_get_sticker_file)
        app.router.add_delete("/api/stickers/{category}/{filename}", self._handle_delete_sticker)
        if self._demo_simulate is not None:
            app.router.add_post("/api/demo/simulate", self._handle_demo_simulate)
        return app

    @web.middleware
    async def _handle_internal_error(
        self, request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        try:
            return await handler(request)
        except Exception as exc:
            if isinstance(exc, web.HTTPException) and exc.status < 500:
                raise
            request_id = uuid4().hex
            logger.exception("Admin request failed: method=%s request_id=%s", request.method, request_id)
            return web.json_response(
                {"code": "internal_error", "error": "服务器处理请求失败。", "request_id": request_id},
                status=500,
            )

    @web.middleware
    async def _validate_host(
        self, request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        if not request.raw_path.startswith("/") or request.raw_path.startswith("//"):
            return web.json_response({"error": "请求目标必须使用 origin-form。"}, status=403)
        hosts = request.headers.getall("Host", [])
        host = None
        if len(hosts) == 1 and hosts[0].isascii():
            host = _HOST_PATTERN.fullmatch(hosts[0].lower())
        try:
            hostname = normalize_admin_hostname(host[1]) if host else None
        except ValueError:
            hostname = None
        if (
            host is None
            or hostname not in self._allowed_hosts
            or (host[2] is not None and not 1 <= int(host[2]) <= 65535)
        ):
            return web.json_response({"error": "Host 不在允许范围内。"}, status=403)
        return await handler(request)

    async def _set_response_headers(self, request: web.Request, response: web.StreamResponse) -> None:
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        if request.path in {"/", "/manifest.json", "/assets/app-icon.svg"} or request.path in self._admin_assets:
            response.headers["X-Content-Type-Options"] = "nosniff"
        if request.path == "/":
            response.headers["Content-Security-Policy"] = _ADMIN_CSP
            response.headers["Referrer-Policy"] = "no-referrer"

    async def start(self) -> None:
        self._config.validate()
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        self._site = web.TCPSite(
            self._runner,
            host=self._config.admin_host,
            port=self._config.admin_port,
        )
        await self._site.start()
        logger.info(
            "Admin UI listening on http://%s:%d",
            self._config.admin_host,
            self._config.admin_port,
        )

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    def _check_auth(self, request: web.Request) -> web.Response | None:
        expected = self._config.admin_token
        if not expected:
            return web.json_response(
                {"error": "ADMIN_TOKEN 未配置，管理接口已禁用。"},
                status=403,
            )

        provided = ""
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()
        elif request.headers.get("X-Admin-Token"):
            provided = request.headers["X-Admin-Token"].strip()

        try:
            matches = bool(provided) and hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
        except UnicodeEncodeError:
            matches = False
        if not matches:
            return web.json_response({"error": "管理凭据无效。"}, status=401)
        return None

    async def _handle_index(self, request: web.Request) -> web.Response:
        return web.Response(text=self._admin_html, content_type="text/html", charset="utf-8")

    async def _handle_manifest(self, request: web.Request) -> web.Response:
        return web.json_response({
            "name": "QQ Voice Bridge 管理台",
            "short_name": "QQ 管理台",
            "lang": "zh-CN",
            "start_url": "/",
            "scope": "/",
            "display": "standalone",
            "theme_color": "#D5DBFA",
            "background_color": "#F5F6FB",
            "icons": [{"src": "/assets/app-icon.svg", "sizes": "any", "type": "image/svg+xml"}],
        }, content_type="application/manifest+json")

    async def _handle_app_icon(self, request: web.Request) -> web.Response:
        return web.Response(text=_APP_ICON, content_type="image/svg+xml")

    async def _handle_asset(self, request: web.Request) -> web.Response:
        content_type, content = self._admin_assets[request.path]
        return web.Response(text=content, content_type=content_type, charset="utf-8")

    async def _handle_healthz(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "release_id": await asyncio.to_thread(_release_id)})

    async def _handle_diagnostics(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        try:
            async with asyncio.timeout(_DIAGNOSTICS_READ_TIMEOUT_SECONDS):
                body = await _read_json_object(request, max_bytes=_MAX_DIAGNOSTICS_BYTES)
        except (TimeoutError, web.HTTPRequestEntityTooLarge) as exc:
            timed_out = isinstance(exc, TimeoutError)
            response = web.json_response(
                {"error": "读取诊断请求体超时。" if timed_out else "诊断请求体过大。"},
                status=408 if timed_out else 413,
            )
            response.force_close()
            return response
        include_llm = body.get("include_llm", True)
        include_tts = body.get("include_tts", True)
        if not isinstance(include_llm, bool) or not isinstance(include_tts, bool):
            return web.json_response({"error": "诊断选项必须是布尔值。"}, status=400)
        if self._diagnostic_lock.locked() or monotonic() < self._diagnostic_next:
            return web.json_response({"error": "请稍后再试。"}, status=429)
        async with self._diagnostic_lock:
            self._diagnostic_next = monotonic() + 5
            state = self._transport.session_state
            onebot = {
                "status": "ok" if state.connected and state.authorized else "error",
                "connected": state.connected, "authorized": state.authorized,
                "account_id": state.account_id, "pending_count": self._worker.pending_count,
                "busy": self._worker.is_busy,
            }
            results = await run_diagnostics(
                self._config, onebot, include_llm=include_llm, include_tts=include_tts,
                demo_mode=self._demo_simulate is not None,
            )
            return web.json_response(results)

    async def _handle_status(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        stickers = await asyncio.to_thread(self._stickers.summary)
        session: SessionState = self._transport.session_state
        current_mode = self._settings.get_mode(session.account_id) if session.account_id else None
        payload: dict[str, Any] = {
            "health_stats": self._health_stats.snapshot(),
            "session": {
                "connected": session.connected,
                "authorized": session.authorized,
                "account_id": session.account_id,
                "nickname": session.nickname,
                "connection_id": session.connection_id,
                "reason": session.reason,
            },
            "current_mode": current_mode,
            "occasional_voice_prob": self._settings.get_occasional_voice_prob(),
            "voice_language": self._settings.get_voice_language(),
            "sticker_enabled": self._settings.get_sticker_enabled(),
            "sticker_prob": self._settings.get_sticker_prob(),
            "stickers": stickers,
            "persona": self._settings.get_persona(),
            "persona_presets": self._settings.get_persona_presets(),
            "tts_emotions": self._tts.available_emotions() if self._tts is not None else [],
            "tts_tuning": self._settings.get_tts_tuning(),
            "tts_tuning_defaults": tts_tuning_defaults(self._config),
            "natural_chat_enabled": self._config.natural_chat_enabled,
            "account_modes": self._settings.snapshot(),
            "allowed_group_ids": sorted(self._config.allowed_group_ids),
            "group_policy_defaults": self._settings.get_group_policy_defaults(self._config),
            "group_policies": self._settings.get_group_policies(),
            "llm_provider": self._config.llm_provider,
            "llm_model": self._config.llm_model,
            "worker": {
                "busy": self._worker.is_busy,
                "pending": self._worker.pending_count,
                "max_pending": self._config.max_pending_queue,
            },
            "memories": self._worker.memory.summary(),
            "logs": self._worker.recent_logs(),
            "demo_mode": self._demo_simulate is not None,
        }
        if self._demo_messages is not None:
            payload["demo_sent"] = self._demo_messages()
        return web.json_response(payload)

    async def _handle_group_policy(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        body = await _read_json_object(request)
        group_id = body.get("group_id")
        if not is_group_id(group_id) or group_id not in self._config.allowed_group_ids:
            return web.json_response({"error": "请选择白名单中的有效群号。"}, status=400)

        try:
            if body.keys() == {"group_id", "reset"} and body["reset"] is True:
                await asyncio.to_thread(self._settings.reset_group_policy, group_id)
            elif body.keys() == {"group_id", "policy"}:
                await asyncio.to_thread(self._settings.set_group_policy, group_id, body["policy"])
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

        body = await _read_json_object(request)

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

        body = await _read_json_object(request)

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
        body = await _read_json_object(request, max_bytes=32 * 1024)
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

    async def _handle_tts_tuning(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        body = await _read_json_object(request, max_bytes=4096)
        if body.keys() == {"reset"} and body["reset"] is True:
            tuning = {}
        elif body.keys() == {"tuning"}:
            tuning = body["tuning"]
        elif body:
            tuning = body
        else:
            return web.json_response({"error": "请提交调参值或明确恢复默认。"}, status=400)
        try:
            await asyncio.to_thread(self._settings.set_tts_tuning, tuning)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"tts_tuning": self._settings.get_tts_tuning()})

    async def _handle_tts_preview(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        if self._demo_simulate is not None:
            return web.json_response({"error": "演示模式下无法试听。"}, status=503)
        if self._tts is None:
            return web.json_response({"error": "尚未接入 TTS 服务。"}, status=503)
        body = await _read_json_object(request, max_bytes=8192)
        text = body.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 80:
            return web.json_response({"error": "试听台词须为 1 到 80 字。"}, status=400)
        emotion, lang = body.get("emotion", ""), body.get("text_lang", "")
        if body.keys() - {"text", "emotion", "text_lang", "tuning", "unset"} or not all(
            isinstance(value, str) and len(value) <= 64 for value in (emotion, lang)
        ):
            return web.json_response({"error": "试听参数无效。"}, status=400)
        try:
            for value in (text, emotion, lang):
                value.encode("utf-8")
            tuning = validate_tts_tuning(body.get("tuning", {}))
            unset = body.get("unset", [])
            if (
                not isinstance(unset, list)
                or any(not isinstance(key, str) or key not in ("top_k", *TTS_RANGES) for key in unset)
                or len(set(unset)) != len(unset) or set(unset).intersection(tuning)
            ):
                raise ValueError("试听清空项无效或与调参值冲突。")
        except UnicodeEncodeError:
            return web.json_response({"error": "试听参数必须是有效的 UTF-8 文本。"}, status=400)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

        if self._preview_lock.locked() or monotonic() < self._preview_next:
            return web.json_response({"error": "请等待试听完成，两次请求至少间隔 3 秒。"}, status=429)
        async with self._preview_lock:
            self._preview_next = monotonic() + 3
            try:
                synthesize_bytes = getattr(self._tts, "synthesize_bytes", None)
                if synthesize_bytes is not None:
                    audio = await synthesize_bytes(
                        text.strip(), emotion=emotion or None, text_lang=lang or None, tuning=tuning, unset=unset,
                    )
                else:
                    # Compatibility with providers that only return a WAV path.
                    defaults = tts_tuning_defaults(self._config)
                    tuning.update({key: defaults[key] for key in unset})
                    path = await self._tts.synthesize(
                        text.strip(), emotion=emotion or None, text_lang=lang or None, tuning=tuning,
                    )
                    try:
                        with path.open("rb") as wav:
                            audio = wav.read(MAX_WAV_BYTES + 1)
                    finally:
                        try:
                            self._tts.cleanup_file(path)
                        except OSError:
                            logger.warning("Failed to remove TTS preview file.")
                if len(audio) > MAX_WAV_BYTES:
                    raise TTSError("TTS preview too large.")
            except Exception as exc:
                # Third-party providers may put upstream bodies in arbitrary exceptions.
                logger.warning("TTS preview failed (%s).", type(exc).__name__)
                return web.json_response({"error": "语音合成失败，请检查 TTS 服务和参考音频。"}, status=503)
            return web.Response(body=audio, content_type="audio/wav")

    def _active_account(self) -> str | None:
        session = self._transport.session_state
        if session.connected and session.authorized and session.account_id:
            return session.account_id
        return None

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
        body = await _read_json_object(request, max_bytes=4096)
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

        body = await _read_json_object(request)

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

    async def _handle_demo_simulate(self, request: web.Request) -> web.Response:
        assert self._demo_simulate is not None
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        body = await _read_json_object(request)

        text = str(body.get("text") or "").strip()
        sender = str(body.get("sender_id") or "").strip()
        if not text:
            return web.json_response({"error": "text 不能为空。"}, status=400)

        result = await self._demo_simulate(text, sender)
        return web.json_response(result)

    async def _handle_set_sticker_settings(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        body = await _read_json_object(request)
        enabled = body.get("enabled")
        if "enabled" in body and not isinstance(enabled, bool):
            return web.json_response({"error": "enabled 必须是 JSON 布尔值。"}, status=400)
        raw_prob = body.get("prob")
        prob: float | None = None
        if raw_prob is not None:
            try:
                prob = float(raw_prob)
                if not 0.0 <= prob <= 1.0:
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                return web.json_response({"error": "prob 必须是 0~1 的数字。"}, status=400)
        saved_enabled, saved_prob = self._settings.set_sticker_settings(enabled=enabled, prob=prob)
        return web.json_response(
            {"sticker_enabled": saved_enabled, "sticker_prob": saved_prob}
        )

    async def _handle_upload_stickers(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        if request.content_type != "multipart/form-data":
            return web.json_response({"error": "请使用 multipart/form-data 上传图片。"}, status=400)
        if request.content_length is not None and request.content_length > _MAX_REQUEST_BYTES:
            return self._reject_upload("上传请求不能超过 20 MiB。", 413)
        if self._upload_slots.locked():
            return self._reject_upload("同时上传的请求过多，请稍后重试。", 429)

        async with self._upload_slots:
            try:
                category, pending_files = await asyncio.wait_for(
                    self._read_sticker_upload(request), timeout=_UPLOAD_READ_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                pass  # Release the slot before writing the timeout response.
            except web.HTTPRequestEntityTooLarge as exc:
                return self._reject_upload(exc.text, 413)
            except (AssertionError, BadHttpMessage, KeyError, RuntimeError, ValueError):
                return self._reject_upload("无效的 multipart 上传请求。", 400)

            else:
                if category not in STICKER_CATEGORIES:
                    return web.json_response(
                        {"error": f"无效的表情包分类：{category!r}"}, status=400
                    )
                if not pending_files:
                    return web.json_response({"error": "未收到任何图片文件。"}, status=400)
                return await asyncio.to_thread(self._save_sticker_upload, category, pending_files)

        # Send the 408 before closing, without lingering to drain the unfinished body.
        response = self._reject_upload("上传超时，请重试。", 408)
        transport = request.transport
        try:
            await response.prepare(request)
            await response.write_eof()
        finally:
            if transport is not None:
                transport.close()
        return response

    @staticmethod
    def _reject_upload(message: str, status: int) -> web.Response:
        response = web.json_response({"error": message}, status=status)
        response.force_close()
        return response

    @staticmethod
    async def _read_sticker_upload(request: web.Request) -> tuple[str, list[tuple[str, bytearray]]]:
        stream = _UploadStream(request.content)
        reader = MultipartReader(request.headers, stream)
        category = ""
        seen_category = False
        pending_files: list[tuple[str, bytearray]] = []
        async for part in reader:
            if not isinstance(part, BodyPartReader):
                raise ValueError("Nested multipart upload")
            is_file = part.name == "file" and part.filename is not None
            if is_file:
                if len(pending_files) >= _MAX_UPLOAD_FILES:
                    raise web.HTTPRequestEntityTooLarge(
                        max_size=_MAX_UPLOAD_FILES, actual_size=len(pending_files) + 1,
                        text=f"单次最多上传 {_MAX_UPLOAD_FILES} 张图片。",
                    )
            elif part.name != "category" or part.filename is not None or seen_category:
                raise ValueError("Unexpected upload field")

            limit = MAX_STICKER_BYTES if is_file else _MAX_CATEGORY_BYTES
            data = bytearray()
            while chunk := await part.read_chunk(_UPLOAD_CHUNK_BYTES):
                size = len(data) + len(chunk)
                if size > limit:
                    raise web.HTTPRequestEntityTooLarge(max_size=limit, actual_size=size)
                data.extend(chunk)
            if is_file:
                pending_files.append((part.filename, data))
            else:
                category = data.decode("utf-8").strip().lower()
                seen_category = True

        while await stream.read(_UPLOAD_CHUNK_BYTES):
            pass
        return category, pending_files

    def _save_sticker_upload(self, category: str, pending_files: list[tuple[str, bytearray]]) -> web.Response:
        uploaded: list[dict[str, object]] = []
        errors: list[str] = []
        for fname, data in pending_files:
            try:
                uploaded.append(self._stickers.save_upload(category, fname, data))
            except ValueError:
                errors.append("无法接受此表情包，请检查图片格式、大小和图库容量。")

        status = 200 if uploaded else 400
        return web.json_response(
            {
                "uploaded": uploaded,
                "errors": errors,
                "stickers": self._stickers.summary(),
            },
            status=status,
        )

    async def _handle_get_sticker_file(self, request: web.Request) -> web.StreamResponse:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        category = request.match_info.get("category", "")
        filename = request.match_info.get("filename", "")
        path = await asyncio.to_thread(self._stickers.resolve_file, category, filename)
        if path is None:
            return web.json_response({"error": "图片不存在。"}, status=404)
        return web.FileResponse(path)

    async def _handle_delete_sticker(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        category = request.match_info.get("category", "")
        filename = request.match_info.get("filename", "")
        deleted = await asyncio.to_thread(self._stickers.delete, category, filename)
        if not deleted:
            return web.json_response({"error": "图片不存在或已删除。"}, status=404)
        summary = await asyncio.to_thread(self._stickers.summary)
        return web.json_response({"deleted": True, "stickers": summary})
