from __future__ import annotations

import hmac
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable

from aiohttp import web

from .config import BridgeConfig
from .models import SessionState
from .onebot_client import OneBotTransport
from .settings import AccountMismatchError, AccountSettingsStore
from .stickers import STICKER_CATEGORIES, StickerStore
from .worker import BridgeWorker

logger = logging.getLogger(__name__)

DemoSimulateCallback = Callable[[str, str], Awaitable[dict[str, Any]]]
DemoMessagesCallback = Callable[[], list[dict[str, Any]]]


_ADMIN_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "admin.html"
ADMIN_HTML = _ADMIN_TEMPLATE_PATH.read_text(encoding="utf-8")


class AdminServer:
    """Loopback-only HTTP server for reply mode, persona, memory, and observability."""

    def __init__(
        self,
        config: BridgeConfig,
        settings: AccountSettingsStore,
        transport: OneBotTransport,
        worker: BridgeWorker,
        *,
        sticker_store: StickerStore | None = None,
        demo_simulate: DemoSimulateCallback | None = None,
        demo_messages: DemoMessagesCallback | None = None,
    ) -> None:
        self._config = config
        self._settings = settings
        self._transport = transport
        self._worker = worker
        self._stickers = sticker_store or StickerStore(config.stickers_dir)
        self._demo_simulate = demo_simulate
        self._demo_messages = demo_messages
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._app = self._build_app()

    @property
    def app(self) -> web.Application:
        return self._app

    def _build_app(self) -> web.Application:
        app = web.Application(client_max_size=20 * 1024 * 1024)
        app.router.add_get("/", self._handle_index)
        app.router.add_get("/api/status", self._handle_status)
        app.router.add_post("/api/mode", self._handle_set_mode)
        app.router.add_post("/api/persona", self._handle_set_persona)
        app.router.add_post("/api/memory/clear", self._handle_clear_memory)
        app.router.add_post("/api/stickers/settings", self._handle_set_sticker_settings)
        app.router.add_post("/api/stickers/upload", self._handle_upload_stickers)
        app.router.add_get("/api/stickers/{category}/{filename}", self._handle_get_sticker_file)
        app.router.add_delete("/api/stickers/{category}/{filename}", self._handle_delete_sticker)
        if self._demo_simulate is not None:
            app.router.add_post("/api/demo/simulate", self._handle_demo_simulate)
        return app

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
                {"error": "ADMIN_TOKEN 未配置，已禁止通过接口修改设置。"},
                status=403,
            )

        provided = ""
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()
        elif request.headers.get("X-Admin-Token"):
            provided = request.headers["X-Admin-Token"].strip()

        if not provided or not hmac.compare_digest(provided, expected):
            return web.json_response({"error": "管理凭据无效。"}, status=401)
        return None

    async def _handle_index(self, request: web.Request) -> web.Response:
        return web.Response(text=ADMIN_HTML, content_type="text/html", charset="utf-8")

    async def _handle_status(self, request: web.Request) -> web.Response:
        session: SessionState = self._transport.session_state
        current_mode = self._settings.get_mode(session.account_id) if session.account_id else None
        payload: dict[str, Any] = {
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
            "stickers": self._stickers.summary(),
            "persona": self._settings.get_persona(),
            "natural_chat_enabled": self._config.natural_chat_enabled,
            "account_modes": self._settings.snapshot(),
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

    async def _handle_set_mode(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "请求体必须是合法 JSON。"}, status=400)

        if not isinstance(body, dict):
            return web.json_response({"error": "请求体必须是 JSON 对象。"}, status=400)

        account_id = str(body.get("account_id") or "").strip()
        mode = str(body.get("mode") or "").strip()
        raw_prob = body.get("occasional_voice_prob")
        prob: float | None = None
        if raw_prob is not None:
            try:
                prob = float(raw_prob)
            except (TypeError, ValueError):
                return web.json_response({"error": "occasional_voice_prob 必须是 0~1 的数字。"}, status=400)

        raw_vlang = body.get("voice_language")
        vlang = str(raw_vlang).strip() if raw_vlang is not None else None

        session = self._transport.session_state
        if not session.connected or not session.account_id:
            return web.json_response(
                {"error": "当前没有已连接的登录账号，请连接后再修改。"},
                status=409,
            )

        try:
            saved_mode, version = self._settings.set_mode(
                account_id,
                mode,
                active_account_id=session.account_id,
                occasional_voice_prob=prob,
                voice_language=vlang,
            )
        except AccountMismatchError as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Failed saving account mode for %s", account_id)
            return web.json_response({"error": f"保存失败：{exc}"}, status=500)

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

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "请求体必须是合法 JSON。"}, status=400)

        if not isinstance(body, dict):
            return web.json_response({"error": "请求体必须是 JSON 对象。"}, status=400)

        raw_persona = str(body.get("persona") or "")
        try:
            saved = self._settings.set_persona(raw_persona)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            logger.exception("Failed saving persona")
            return web.json_response({"error": f"保存失败：{exc}"}, status=500)

        return web.json_response({"persona": saved})

    async def _handle_clear_memory(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}

        account_id = body.get("account_id")
        chat_key = body.get("chat_key")
        if account_id and chat_key:
            cleared = self._worker.memory.clear_chat(str(account_id), str(chat_key))
        elif account_id:
            cleared = self._worker.memory.clear_all(str(account_id))
        else:
            cleared = self._worker.memory.clear_all()
        return web.json_response({"cleared": cleared})

    async def _handle_demo_simulate(self, request: web.Request) -> web.Response:
        assert self._demo_simulate is not None
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err

        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "请求体必须是合法 JSON。"}, status=400)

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
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "请求体必须是合法 JSON。"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "请求体必须是 JSON 对象。"}, status=400)

        raw_enabled = body.get("enabled")
        enabled = bool(raw_enabled) if raw_enabled is not None else None
        raw_prob = body.get("prob")
        prob: float | None = None
        if raw_prob is not None:
            try:
                prob = float(raw_prob)
            except (TypeError, ValueError):
                return web.json_response({"error": "prob 必须是 0~1 的数字。"}, status=400)
        try:
            saved_enabled, saved_prob = self._settings.set_sticker_settings(
                enabled=enabled, prob=prob
            )
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(
            {"sticker_enabled": saved_enabled, "sticker_prob": saved_prob}
        )

    async def _handle_upload_stickers(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        if not request.content_type.startswith("multipart/"):
            return web.json_response({"error": "请使用 multipart/form-data 上传图片。"}, status=400)

        reader = await request.multipart()
        category = ""
        pending_files: list[tuple[str, bytes]] = []
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "category":
                category = (await part.text()).strip().lower()
            elif part.name == "file":
                fname = part.filename or "upload"
                data = await part.read(decode=False)
                pending_files.append((fname, data))

        if category not in STICKER_CATEGORIES:
            return web.json_response(
                {"error": f"无效的表情包分类：{category!r}"}, status=400
            )
        if not pending_files:
            return web.json_response({"error": "未收到任何图片文件。"}, status=400)

        uploaded: list[dict[str, object]] = []
        errors: list[str] = []
        for fname, data in pending_files:
            try:
                uploaded.append(self._stickers.save_upload(category, fname, data))
            except ValueError as exc:
                errors.append(str(exc))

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
        category = request.match_info.get("category", "")
        filename = request.match_info.get("filename", "")
        path = self._stickers.resolve_file(category, filename)
        if path is None:
            return web.json_response({"error": "图片不存在。"}, status=404)
        return web.FileResponse(path)

    async def _handle_delete_sticker(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        category = request.match_info.get("category", "")
        filename = request.match_info.get("filename", "")
        deleted = self._stickers.delete(category, filename)
        if not deleted:
            return web.json_response({"error": "图片不存在或已删除。"}, status=404)
        return web.json_response({"deleted": True, "stickers": self._stickers.summary()})
