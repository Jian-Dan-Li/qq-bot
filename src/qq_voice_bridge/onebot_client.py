from __future__ import annotations

import asyncio
import json
import logging
import random
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol

import aiohttp

from ._trace import classify_error
from .config import BridgeConfig, validate_onebot_ws_url
from ._rich_message import MAX_FORWARD_NODES_VISITED, sanitize_forward_id
from .handlers import _event_chat_key
from .models import ChatType, SessionState

logger = logging.getLogger(__name__)


class OneBotSendError(RuntimeError):
    """Definite failure when calling an OneBot action."""


class OneBotUncertainSendError(RuntimeError):
    """Action may have been transmitted without a confirmed receipt."""


class OneBotTransport(Protocol):
    @property
    def session_state(self) -> SessionState: ...

    async def send_text(
        self,
        chat_type: ChatType,
        target_id: str,
        text: str,
        *,
        at_user_id: str | None = None,
    ) -> dict[str, Any]: ...

    async def send_voice(
        self, chat_type: ChatType, target_id: str, audio_path: Path
    ) -> dict[str, Any]: ...


EventCallback = Callable[[dict[str, Any], SessionState], Awaitable[None]]
SessionCallback = Callable[[SessionState, SessionState], Awaitable[None]]


def _as_numeric_or_str(identifier: str) -> int | str:
    return int(identifier) if identifier.isdigit() else identifier


class OneBotWSClient:
    """Forward WebSocket client for LLBot OneBot 11 with echo matching and auto-reconnect."""

    def __init__(
        self,
        config: BridgeConfig,
        on_event: EventCallback,
        on_session_change: SessionCallback | None = None,
        *,
        max_event_tasks: int = 64,
        on_health_event: Callable[[str, str, str], None] | None = None,
    ) -> None:
        if max_event_tasks < 1:
            raise ValueError("max_event_tasks must be positive")
        self._config = config
        self._on_health_event = on_health_event
        self._on_event = on_event
        self._on_session_change = on_session_change
        self._session: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._max_event_tasks = max_event_tasks
        self._max_chat_tasks = min(8, max(1, max_event_tasks // 2))
        self._event_tasks: set[asyncio.Task[None]] = set()
        self._chat_task_counts: dict[tuple[str | None, str], int] = {}
        self._next_event_drop_warning = 0.0
        self._next_chat_drop_warning = 0.0
        self._stop_event = asyncio.Event()
        self._runner_task: asyncio.Task[None] | None = None
        self._state = SessionState(
            connected=False,
            authorized=False,
            account_id=None,
            nickname="",
            connection_id=None,
            reason="disconnected",
        )

    @property
    def session_state(self) -> SessionState:
        return self._state

    async def start(self) -> None:
        if self._runner_task is not None:
            return
        validate_onebot_ws_url(self._config.onebot_ws_url, self._config.onebot_token)
        self._stop_event.clear()
        self._session = aiohttp.ClientSession()
        self._runner_task = asyncio.create_task(self._run_loop(), name="onebot-ws-loop")

    async def stop(self) -> None:
        self._stop_event.set()
        try:
            if self._ws is not None and not self._ws.closed:
                try:
                    await self._ws.close()
                except Exception as exc:
                    logger.warning("OneBot WebSocket close error: %s", type(exc).__name__)
            if self._runner_task is not None:
                runner = self._runner_task
                self._runner_task = None
                runner.cancel()
                try:
                    await runner
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    logger.warning("OneBot runner stop error: %s", type(exc).__name__)
        finally:
            try:
                await self._cancel_event_tasks()
            finally:
                if self._session is not None:
                    session = self._session
                    self._session = None
                    await session.close()
                await self._set_state(
                    SessionState(
                        connected=False,
                        authorized=False,
                        account_id=None,
                        nickname="",
                        connection_id=None,
                        reason="stopped",
                    )
                )

    async def _set_state(self, new_state: SessionState) -> None:
        old_state = self._state
        self._state = new_state
        if new_state.connected and new_state != old_state:
            if new_state.authorized:
                self._health("healthy")
            else:
                self._health("fault", "auth_failed")
        if self._on_session_change is not None and old_state != new_state:
            await self._on_session_change(old_state, new_state)

    def _health(self, status: str, error: str = "") -> None:
        if self._on_health_event is not None:
            try:
                self._on_health_event("onebot", status, error)
            except Exception:
                logger.warning("OneBot health callback failed.")

    async def _run_loop(self) -> None:
        attempts = 0
        while not self._stop_event.is_set():
            reason = "disconnected"
            try:
                await self._connect_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._health("fault", classify_error(exc))
                logger.warning("OneBot WebSocket error: %s", type(exc).__name__)
                reason = f"connection_error: {type(exc).__name__}"
            finally:
                if self.session_state.connected:
                    attempts = 0
                    self._health("degraded", "network")
                self._fail_all_pending(
                    OneBotUncertainSendError("WebSocket disconnected before action receipt.")
                )
                self._ws = None
                try:
                    await self._set_state(SessionState(
                        connected=False,
                        authorized=False,
                        account_id=None,
                        nickname="",
                        connection_id=None,
                        reason="stopped" if self._stop_event.is_set() else reason,
                    ))
                finally:
                    await self._cancel_event_tasks()

            if not self._stop_event.is_set():
                self._health("recovering")
                base = self._config.onebot_reconnect_delay_sec
                delay = min(60.0, base * 2 ** min(attempts, 10))
                attempts += 1
                await asyncio.sleep(delay * random.uniform(0.8, 1.0))

    async def _connect_once(self) -> None:
        assert self._session is not None
        headers: dict[str, str] = {}
        if self._config.onebot_token:
            headers["Authorization"] = f"Bearer {self._config.onebot_token}"

        endpoint = validate_onebot_ws_url(self._config.onebot_ws_url, self._config.onebot_token)
        logger.info("Connecting to OneBot WS: %s", endpoint)
        async with self._session.ws_connect(
            self._config.onebot_ws_url,
            headers=headers,
            heartbeat=30.0,
            autoping=True,
        ) as ws:
            conn_id = uuid.uuid4().hex
            reader_task = asyncio.create_task(self._read_messages(ws), name="onebot-ws-reader")
            try:
                info = await self._call_on_socket(ws, "get_login_info", {})
                data = info.get("data") or {}
                account_id = str(data.get("user_id") or "").strip()
                nickname = str(data.get("nickname", "")).strip()
                if not account_id:
                    raise OneBotSendError(f"get_login_info returned empty user_id: {info}")

                expected = self._config.expected_self_qq
                authorized = (not expected) or (account_id == expected)
                reason = (
                    "ok"
                    if authorized
                    else f"logged_in_account_mismatch (got {account_id}, expected {expected})"
                )
                if authorized:
                    self._ws = ws
                await self._set_state(
                    SessionState(
                        connected=True,
                        authorized=authorized,
                        account_id=account_id,
                        nickname=nickname,
                        connection_id=conn_id,
                        reason=reason,
                    )
                )
                if authorized:
                    logger.info("OneBot connected and authorized.")
                else:
                    logger.warning("OneBot auto-reply disabled: account mismatch.")

                await reader_task
            finally:
                self._ws = None
                if not reader_task.done():
                    reader_task.cancel()
                    try:
                        await reader_task
                    except asyncio.CancelledError:
                        pass

    async def _read_messages(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except json.JSONDecodeError:
                    logger.warning("Ignored non-JSON OneBot WS frame.")
                    continue
                if not isinstance(payload, dict):
                    continue

                echo = payload.get("echo")
                if isinstance(echo, str) and echo in self._pending:
                    fut = self._pending.pop(echo)
                    if not fut.done():
                        fut.set_result(payload)
                    continue

                if payload.get("post_type") in {"message", "notice"}:
                    # An unauthorized login must not create event tasks at all.
                    if self._state.authorized:
                        self._dispatch_event(payload)
            elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                break

    def _dispatch_event(self, payload: dict[str, Any]) -> None:
        if len(self._event_tasks) >= self._max_event_tasks:
            now = asyncio.get_running_loop().time()
            if now >= self._next_event_drop_warning:
                logger.warning("Dropping OneBot events: %d handlers in flight", self._max_event_tasks)
                self._next_event_drop_warning = now + 5
            return
        chat_key = _event_chat_key(payload)
        key = (self._state.connection_id, chat_key) if chat_key is not None else None
        if key is not None:
            count = self._chat_task_counts.get(key, 0)
            if count >= self._max_chat_tasks:
                now = asyncio.get_running_loop().time()
                if now >= self._next_chat_drop_warning:
                    logger.warning(
                        "Dropping OneBot events for %s: %d handlers in flight",
                        chat_key, self._max_chat_tasks,
                    )
                    self._next_chat_drop_warning = now + 5
                return
            self._chat_task_counts[key] = count + 1
        task = asyncio.create_task(self._safe_dispatch_event(payload, self._state))
        self._event_tasks.add(task)

        def release(done: asyncio.Task[None]) -> None:
            self._event_tasks.discard(done)
            if key is not None:
                remaining = self._chat_task_counts[key] - 1
                if remaining:
                    self._chat_task_counts[key] = remaining
                else:
                    del self._chat_task_counts[key]

        task.add_done_callback(release)

    async def _cancel_event_tasks(self) -> None:
        tasks = tuple(self._event_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _safe_dispatch_event(self, payload: dict[str, Any], state: SessionState) -> None:
        try:
            await self._on_event(payload, state)
        except Exception as exc:
            logger.error("Unhandled error while processing OneBot event (%s).", type(exc).__name__)

    def _fail_all_pending(self, exc: Exception) -> None:
        for echo, fut in list(self._pending.items()):
            self._pending.pop(echo, None)
            if not fut.done():
                fut.set_exception(exc)

    async def call_action(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
        ws = self._ws
        if ws is None or ws.closed:
            raise OneBotSendError("OneBot WebSocket is not connected.")

        return await self._call_on_socket(ws, action, params)

    async def _call_on_socket(
        self, ws: aiohttp.ClientWebSocketResponse, action: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        echo = f"ob-{uuid.uuid4().hex}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[echo] = fut
        frame = {"action": action, "params": params, "echo": echo}
        phase = "sending"

        try:
            async with asyncio.timeout(self._config.onebot_action_timeout_sec):
                try:
                    await ws.send_json(frame)
                except TimeoutError:
                    raise
                except Exception as exc:
                    raise OneBotSendError(f"Failed sending action {action}: {exc}") from exc
                phase = "waiting for receipt of"
                response = await fut
        except TimeoutError as exc:
            raise OneBotUncertainSendError(
                f"Timed out {phase} action {action} (echo={echo})."
            ) from exc
        finally:
            self._pending.pop(echo, None)
            if not fut.done():
                fut.cancel()
            elif not fut.cancelled():
                # A disconnect can fail the future while send_json is still blocked.
                fut.exception()

        status = response.get("status")
        retcode = response.get("retcode")
        zero = type(retcode) is int and retcode == 0
        if not (
            (status == "ok" and ("retcode" not in response or zero))
            or (zero and (status == "async" or "status" not in response))
        ):
            raise OneBotSendError(
                f"OneBot action {action} failed: status={status!r}, retcode={retcode!r}, "
                f"wording={response.get('wording') or response.get('message') or ''}"
            )
        return response

    async def send_text(
        self,
        chat_type: ChatType,
        target_id: str,
        text: str,
        *,
        at_user_id: str | None = None,
    ) -> dict[str, Any]:
        action, key = (
            ("send_private_msg", "user_id")
            if chat_type == "private"
            else ("send_group_msg", "group_id")
        )
        segments: list[dict[str, Any]] = []
        if chat_type == "group" and at_user_id:
            segments.append({"type": "at", "data": {"qq": str(at_user_id)}})
            segments.append({"type": "text", "data": {"text": f" {text}"}})
        else:
            segments.append({"type": "text", "data": {"text": text}})
        return await self.call_action(
            action,
            {
                key: _as_numeric_or_str(target_id),
                "message": segments,
            },
        )

    async def send_voice(
        self, chat_type: ChatType, target_id: str, audio_path: Path
    ) -> dict[str, Any]:
        action, key = (
            ("send_private_msg", "user_id")
            if chat_type == "private"
            else ("send_group_msg", "group_id")
        )
        file_uri = audio_path.resolve().as_uri()
        return await self.call_action(
            action,
            {
                key: _as_numeric_or_str(target_id),
                "message": [{"type": "record", "data": {"file": file_uri}}],
            },
        )

    async def send_poke(
        self, chat_type: ChatType, target_id: str, user_id: str
    ) -> dict[str, Any]:
        if chat_type == "group":
            return await self.call_action(
                "group_poke",
                {
                    "group_id": _as_numeric_or_str(target_id),
                    "user_id": _as_numeric_or_str(user_id),
                },
            )
        return await self.call_action(
            "friend_poke",
            {
                "user_id": _as_numeric_or_str(user_id),
            },
        )

    async def send_image(
        self,
        chat_type: ChatType,
        target_id: str,
        image_path: Path,
        *,
        as_sticker: bool = True,
    ) -> dict[str, Any]:
        action, key = (
            ("send_private_msg", "user_id")
            if chat_type == "private"
            else ("send_group_msg", "group_id")
        )
        file_uri = image_path.resolve().as_uri()
        data: dict[str, Any] = {"file": file_uri}
        if as_sticker:
            data["subType"] = 1
        return await self.call_action(
            action,
            {
                key: _as_numeric_or_str(target_id),
                "message": [{"type": "image", "data": data}],
            },
        )

    async def get_msg(self, message_id: str) -> dict[str, Any] | None:
        mid = str(message_id or "").strip()
        if not mid:
            return None
        try:
            resp = await self.call_action("get_msg", {"message_id": _as_numeric_or_str(mid)})
        except (OneBotSendError, OneBotUncertainSendError) as exc:
            logger.debug("OneBot get_msg failed (%s).", type(exc).__name__)
            return None
        data = resp.get("data")
        return data if isinstance(data, dict) else None

    async def get_group_msg_history(
        self, group_id: str, *, count: int = 100
    ) -> list[dict[str, Any]]:
        gid = str(group_id or "").strip()
        if not gid:
            return []
        safe_count = max(1, min(int(count), 300))
        try:
            resp = await self.call_action(
                "get_group_msg_history",
                {
                    "group_id": _as_numeric_or_str(gid),
                    "count": safe_count,
                    "reverseOrder": False,
                },
            )
        except (OneBotSendError, OneBotUncertainSendError) as exc:
            logger.warning("Group history request failed (%s).", type(exc).__name__)
            return []
        data = resp.get("data")
        if not isinstance(data, dict):
            return []
        messages = data.get("messages")
        if not isinstance(messages, list):
            return []
        return [m for m in messages if isinstance(m, dict)]

    async def get_forward_record(self, forward_id: str) -> dict[str, Any] | list[Any] | None:
        """Preserve upstream ownership metadata for conversation-scoped callers."""
        fid = sanitize_forward_id(forward_id)
        if not fid:
            return None
        state = self._state
        try:
            resp = await self.call_action("get_forward_msg", {"id": fid})
        except (OneBotSendError, OneBotUncertainSendError) as exc:
            logger.debug("OneBot get_forward_msg failed (%s).", type(exc).__name__)
            return None
        if self._state != state:
            return None
        data = resp.get("data")
        return data if isinstance(data, (dict, list)) else None

    async def get_forward_msg(self, forward_id: str) -> list[dict[str, Any]]:
        data = await self.get_forward_record(forward_id)
        if isinstance(data, list):
            return [m for m in data[:MAX_FORWARD_NODES_VISITED] if isinstance(m, dict)]
        if not isinstance(data, dict):
            return []
        messages = data.get("messages")
        if not isinstance(messages, list):
            messages = data.get("message")
        if not isinstance(messages, list):
            return []
        return [m for m in messages[:MAX_FORWARD_NODES_VISITED] if isinstance(m, dict)]
