from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
import re
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import Any, Awaitable, Callable
from uuid import uuid4

from aiohttp import web

from ._admin_ops import OpsHandlers, _expected
from ._admin_settings import SettingsHandlers
from ._admin_soma import SomaHandlers
from ._admin_stickers import StickerHandlers, _MAX_REQUEST_BYTES
from ._diagnostics import run_diagnostics
from ._group_policy import is_group_id
from ._llm_runtime import LLMRuntime
from ._health_stats import HealthStats
from ._media_temp import TempMediaManager
from .config import BridgeConfig, normalize_admin_hostname
from .models import SessionState
from .onebot_client import OneBotTransport
from .settings import (
    TTS_RANGES, AccountSettingsStore, validate_tts_tuning,
)
from .stickers import StickerStore
from .tts_client import MAX_WAV_BYTES, PreviewTTSClient, TTSError, tts_tuning_defaults
from .worker import BridgeWorker

logger = logging.getLogger(__name__)

DemoSimulateCallback = Callable[[str, str], Awaitable[dict[str, Any]]]
DemoMessagesCallback = Callable[[], list[dict[str, Any]]]


_PACKAGE_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _PACKAGE_DIR / "templates"
_RELEASE_ID_PATH = _PACKAGE_DIR.parent.parent / ".release_id"
_ADMIN_ASSET_FILES = {
    "/assets/admin-nav.js": ("text/javascript", "admin-nav.js"),
    "/assets/admin-editors.js": ("text/javascript", "admin-editors.js"),
    "/assets/admin-groups.js": ("text/javascript", "admin-groups.js"),
    "/assets/admin-memory.js": ("text/javascript", "admin-memory.js"),
    "/assets/admin-stickers.js": ("text/javascript", "admin-stickers.js"),
    "/assets/admin-llm.js": ("text/javascript", "admin-llm.js"),
    "/assets/admin-voice.js": ("text/javascript", "admin-voice.js"),
    "/assets/admin-dialogue.js": ("text/javascript", "admin-dialogue.js"),
    "/assets/admin-proactive.js": ("text/javascript", "admin-proactive.js"),
    "/assets/admin-ops.js": ("text/javascript", "admin-ops.js"),
    "/assets/admin-status.js": ("text/javascript", "admin-status.js"),
    "/assets/admin-soma.js": ("application/javascript", "admin-soma.js"),
    "/assets/admin.js": ("text/javascript", "admin.js"),
    "/assets/admin.css": ("text/css", "admin.css"),
}
_ADMIN_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; "
    "media-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)
_HOST_PATTERN = re.compile(r"(\[[0-9a-f:.]+\]|[a-z0-9.-]+)(?::([0-9]{1,5}))?", re.ASCII)
_MAX_DIAGNOSTICS_BYTES = 1024
_DIAGNOSTICS_READ_TIMEOUT_SECONDS = 2
_JSON_READ_TIMEOUT_SECONDS = 5
_UPLOAD_READ_TIMEOUT_SECONDS = 60
_UPLOAD_SAVE_TIMEOUT_SECONDS = 30
_AUTH_FAILURE_WINDOW = 60
_AUTH_FAILURE_LIMIT = 12
_MAX_AUTH_FAILURE_SOURCES = 1024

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


class AdminServer(OpsHandlers, SettingsHandlers, StickerHandlers, SomaHandlers):
    """Loopback-only HTTP server for reply mode, persona, memory, and observability."""

    _read_json_object = staticmethod(_read_json_object)

    @staticmethod
    def _upload_timeout() -> float:
        return _UPLOAD_READ_TIMEOUT_SECONDS

    @staticmethod
    def _save_timeout() -> float:
        return _UPLOAD_SAVE_TIMEOUT_SECONDS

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
        temp_media: TempMediaManager | None = None,
        demo_simulate: DemoSimulateCallback | None = None,
        demo_messages: DemoMessagesCallback | None = None,
        llm_runtime: LLMRuntime | None = None,
        proactive=None,
        scheduler=None,
        ops_monitor=None,
        tracer=None,
        backup_manager=None,
        config_history=None,
        soma_engine=None,
    ) -> None:
        self._admin_html = _read_admin_asset("admin.html")
        self._admin_assets = {
            route: (content_type, _read_admin_asset(filename))
            for route, (content_type, filename) in _ADMIN_ASSET_FILES.items()
        }
        self._config = config
        self._health_stats = health_stats if health_stats is not None else HealthStats()
        self._tts = tts_client
        self._temp_media = (
            temp_media if temp_media is not None else getattr(tts_client, "temp_manager", None)
        )
        self._preview_lock = asyncio.Lock()
        self._preview_next = 0.0
        self._diagnostic_lock = asyncio.Lock()
        self._diagnostic_next = 0.0
        self._settings = settings
        self._transport = transport
        self._worker = worker
        self._llm_runtime = llm_runtime
        self._proactive = proactive
        self._scheduler = scheduler
        self._soma_engine = soma_engine
        if soma_engine is not None:
            settings.bind_soma_policy(soma_engine.update_policy)
            settings.bind_soma_rollout(soma_engine.update_rollout)
        self._init_ops(ops_monitor, tracer, backup_manager, config_history)
        self._stickers = sticker_store or StickerStore(config.stickers_dir)
        self._demo_simulate = demo_simulate
        self._demo_messages = demo_messages
        self._allowed_hosts = {"127.0.0.1", "localhost", "::1", *config.admin_allowed_hosts}
        self._upload_slots = asyncio.Semaphore(2)
        self._auth_failures: OrderedDict[str, tuple[float, int]] = OrderedDict()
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
        self._register_ops(app)
        self._register_soma(app)
        app.on_response_prepare.append(self._set_response_headers)
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/manifest.json", self._handle_manifest)
        app.router.add_get("/assets/app-icon.svg", self._handle_app_icon)
        app.router.add_get("/healthz", self._handle_healthz)
        for path in self._admin_assets:
            app.router.add_get(path, self._handle_asset)
        app.router.add_get("/api/status", self._handle_status)
        app.router.add_get("/api/llm/metrics", self._handle_llm_metrics)
        app.router.add_get("/api/llm/policy", self._handle_llm_policy)
        app.router.add_patch("/api/llm/policy", self._handle_llm_policy)
        app.router.add_post("/api/llm/policy", self._handle_llm_policy)
        app.router.add_post("/api/llm/reset-circuits", self._handle_llm_reset_circuits)
        app.router.add_post("/api/diagnostics", self._handle_diagnostics)
        app.router.add_post("/api/mode", self._handle_set_mode)
        app.router.add_post("/api/media-tools", self._handle_media_tools)
        app.router.add_post("/api/group-policy", self._handle_group_policy)
        app.router.add_post("/api/group-digest/trigger", self._handle_digest_trigger)
        app.router.add_post("/api/persona", self._handle_set_persona)
        app.router.add_post("/api/persona-presets", self._handle_persona_presets)
        app.router.add_get("/api/dialogue/policy", self._handle_dialogue_policy)
        app.router.add_post("/api/dialogue/policy", self._handle_dialogue_policy)
        app.router.add_get("/api/dialogue/decisions", self._handle_dialogue_decisions)
        app.router.add_get("/api/proactive/status", self._handle_proactive_status)
        app.router.add_post("/api/proactive/policy", self._handle_proactive_policy)
        app.router.add_post("/api/proactive/pause", self._handle_proactive_policy)
        app.router.add_get("/api/scheduler/tasks", self._handle_scheduler_tasks)
        app.router.add_post("/api/scheduler/tasks", self._handle_scheduler_tasks)
        for action in ("update", "toggle", "delete"):
            app.router.add_post(f"/api/scheduler/tasks/{action}", self._handle_scheduler_tasks)
        app.router.add_get("/api/config/self-check", self._handle_config_self_check)
        app.router.add_post("/api/tts/tuning", self._handle_tts_tuning)
        app.router.add_post("/api/tts/preview", self._handle_tts_preview)
        app.router.add_get("/api/voice-media/status", self._handle_voice_media_status)
        app.router.add_post("/api/voice-media/policy", self._handle_voice_media_policy)
        app.router.add_post("/api/voice-media/actions", self._handle_voice_media_actions)
        app.router.add_get("/api/memory/session", self._handle_memory_session)
        app.router.add_post("/api/memory/delete-item", self._handle_delete_item)
        app.router.add_post("/api/memory/clear", self._handle_clear_memory)
        app.router.add_get("/api/long-memory", self._handle_list_long_memory)
        app.router.add_get("/api/long-memory/backups", self._handle_list_memory_backups)
        app.router.add_post("/api/long-memory/backup-policy", self._handle_memory_backup_policy)
        app.router.add_post("/api/long-memory/add", self._handle_add_long_memory)
        for action in ("update", "pin", "archive", "restore", "resolve-conflict", "merge-duplicate", "delete"):
            app.router.add_post(f"/api/long-memory/{action}", self._handle_mutate_long_memory)
        app.router.add_post("/api/long-memory/clear", self._handle_clear_long_memory)
        app.router.add_post("/api/agy/reset-session", self._handle_reset_agy_session)
        app.router.add_post("/api/agy/model", self._handle_set_agy_model)
        app.router.add_post("/api/agy/reset-circuit", self._handle_reset_agy_circuit)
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
            logger.error(
                "Admin request failed stage=handler status=500 error=%s request_id=%s",
                type(exc).__name__, request_id,
            )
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
        if "X-Content-Type-Options" not in response.headers:
            response.headers["X-Content-Type-Options"] = "nosniff"
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        if request.path in ("/", "/assets/admin-soma.js"):
            response.headers["Content-Security-Policy"] = _ADMIN_CSP
        if request.path == "/":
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

        # Fixed windows stay in expiry order. Only the socket peer is trusted.
        source = request.remote or ""
        now = monotonic()
        failures = self._auth_failures
        while failures and next(iter(failures.values()))[0] <= now:
            failures.popitem(last=False)
        expires, count = failures.get(source, (now + _AUTH_FAILURE_WINDOW, 0))
        if source not in failures and len(failures) >= _MAX_AUTH_FAILURE_SOURCES:
            expires, count = next(iter(failures.values()))[0], _AUTH_FAILURE_LIMIT
        if count >= _AUTH_FAILURE_LIMIT:
            return web.json_response(
                {"error": "认证失败次数过多，请稍后再试。"},
                status=429,
                headers={"Retry-After": str(math.ceil(expires - now))},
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
            failures[source] = expires, count + 1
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
            diag_config = replace(
                self._config,
                agy_model=self._settings.get_agy_model(self._config.agy_model),
            )
            results = await run_diagnostics(
                diag_config, onebot, include_llm=include_llm, include_tts=include_tts,
                demo_mode=self._demo_simulate is not None,
            )
            return web.json_response(results)

    async def _handle_digest_trigger(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        body = await _read_json_object(request, max_bytes=1024)
        group_id = body.get("group_id")
        if (body.keys() - {"group_id", "expected_target"} or not is_group_id(group_id)
                or group_id not in self._config.allowed_group_ids):
            return web.json_response({"error": "请选择白名单中的有效群号。"}, status=400)
        expected_target: str | None = None
        if "expected_target" in body:
            raw_expected = body["expected_target"]
            if not isinstance(raw_expected, str) or not (
                raw_expected == "group"
                or (raw_expected.startswith("private:") and is_group_id(raw_expected[8:]))
            ):
                return web.json_response(
                    {"error": "expected_target 必须为 group 或 private:<QQ>。"}, status=400,
                )
            expected_target = raw_expected
        if self._demo_simulate is not None:
            return web.json_response({"error": "演示模式不可发送。"}, status=409)
        code, result = await self._worker.daily_digest.trigger(
            group_id, expected_target=expected_target,
        )
        if code != 200:
            return web.json_response({"error": result}, status=code)
        return web.json_response({"group_id": group_id, "status": result})

    async def _handle_status(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        stickers = await asyncio.to_thread(self._stickers.summary)
        for _ in range(2):
            session: SessionState = self._transport.session_state
            active_account = (
                session.account_id
                if (session.connected and session.authorized and session.account_id)
                else None
            )
            long_memory_summary = (
                await asyncio.to_thread(self._worker.long_memory.dashboard_overview, active_account)
                if (self._worker.long_memory is not None and active_account)
                else {"total_facts": 0, "chats": [], "agy_sessions": [], "counts": {}, "telemetry": {}}
            )
            memories = (
                await asyncio.to_thread(self._worker.memory.summary, active_account)
                if active_account else []
            )
            after: SessionState = self._transport.session_state
            if (
                after.account_id == session.account_id
                and after.connection_id == session.connection_id
                and after.connected == session.connected
                and after.authorized == session.authorized
            ):
                break
            session = after
        else:
            active_account = None
            memories = []
            long_memory_summary = {"total_facts": 0, "chats": [], "agy_sessions": [], "counts": {}, "telemetry": {}}
        current_mode = self._settings.get_mode(session.account_id) if session.account_id else None
        payload: dict[str, Any] = {
            "health_stats": self._health_stats.snapshot(),
            "llm_overview": await self._llm_overview(active_account),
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
            "multi_bubble_enabled": self._settings.get_multi_bubble_enabled(),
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
            "allowed_private_qq": sorted(self._config.allowed_private_qq),
            "digest_status": self._worker.daily_digest.status(active_account),
            **self._media_status(),
            "group_policy_defaults": self._settings.get_group_policy_defaults(self._config),
            "group_policies": self._settings.get_group_policies(),
            "llm_provider": self._config.llm_provider,
            "llm_model": self._config.llm_model,
            "agy_enabled": self._config.agy_enabled,
            "agy_model": self._settings.get_agy_model(self._config.agy_model),
            "agy_model_default": self._config.agy_model,
            "agy_model_override": self._settings.get_agy_model_override(),
            "agy_circuit": self._worker.agy_circuit_status(),
            "agy_private_enabled": self._config.agy_private_enabled,
            "agy_allow_web_search": self._config.agy_allow_web_search,
            "long_memory_enabled": self._config.long_memory_enabled,
            "long_memory_summary": long_memory_summary,
            "long_memory": long_memory_summary,
            "worker": {
                "busy": self._worker.is_busy,
                "pending": self._worker.pending_count,
                "max_pending": self._config.max_pending_queue,
            },
            "memories": memories,
            "logs": self._worker.recent_logs(),
            "demo_mode": self._demo_simulate is not None,
        }
        if self._demo_messages is not None:
            payload["demo_sent"] = self._demo_messages()
        return web.json_response(payload)

    async def _handle_tts_tuning(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        body = await _read_json_object(request, max_bytes=4096)
        expected = _expected(body)
        if body.keys() == {"reset"} and body["reset"] is True:
            tuning = {}
        elif body.keys() == {"tuning"}:
            tuning = body["tuning"]
        elif body:
            tuning = body
        else:
            return web.json_response({"error": "请提交调参值或明确恢复默认。"}, status=400)
        try:
            await self._save_config("tts_tuning", expected, self._settings.set_tts_tuning, tuning)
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

    async def _handle_demo_simulate(self, request: web.Request) -> web.Response:
        assert self._demo_simulate is not None
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        body = await _read_json_object(request, max_bytes=4096)

        raw_text = body.get("text")
        if raw_text is None:
            raw_text = ""
        if not isinstance(raw_text, str):
            return web.json_response({"error": "text 必须是字符串。"}, status=400)
        text = raw_text.strip()
        raw_sender = body.get("sender_id")
        if raw_sender is not None and not isinstance(raw_sender, str):
            return web.json_response({"error": "sender_id 必须是字符串。"}, status=400)
        sender = (raw_sender or "").strip()
        if not text:
            return web.json_response({"error": "text 不能为空。"}, status=400)

        result = await self._demo_simulate(text, sender)
        return web.json_response(result)
