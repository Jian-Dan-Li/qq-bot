from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest

from qq_voice_bridge import onebot_client
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.onebot_client import (
    OneBotSendError,
    OneBotUncertainSendError,
    OneBotWSClient,
)


class FakeWebSocket:
    def __init__(self, user_id=10001):
        self.closed = False
        self.send_error = None
        self.user_id = user_id
        self.frames = asyncio.Queue()
        self.actions = asyncio.Queue()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()

    async def close(self):
        if not self.closed:
            self.closed = True
            self.feed_frame(aiohttp.WSMsgType.CLOSE)

    def __aiter__(self):
        return self

    async def __anext__(self):
        frame = await self.frames.get()
        if frame is None:
            raise StopAsyncIteration
        return frame

    async def send_json(self, frame):
        if self.send_error is not None:
            raise self.send_error
        if frame["action"] == "get_login_info":
            assert frame["params"] == {}
            self.reply(frame, data={"user_id": self.user_id, "nickname": " Bot "})
        else:
            self.actions.put_nowait(frame)

    def reply(self, frame, **fields):
        response = {"status": "ok", "retcode": 0, "echo": frame["echo"], **fields}
        self.feed_json(response)
        return response

    def feed_json(self, payload):
        self.feed_frame(aiohttp.WSMsgType.TEXT, json.dumps(payload))

    def feed_frame(self, kind, data=None):
        self.frames.put_nowait(SimpleNamespace(type=kind, data=data))


class FakeSession:
    def __init__(self, connections):
        self.connections = iter(connections)
        self.calls = []
        self.closed = False

    def ws_connect(self, url, **kwargs):
        self.calls.append((url, kwargs))
        connection = next(self.connections)
        if isinstance(connection, Exception):
            raise connection
        return connection

    async def close(self):
        self.closed = True


async def next_item(queue):
    return await asyncio.wait_for(queue.get(), timeout=2)


@pytest.mark.asyncio
async def test_websocket_log_omits_url_credentials_and_query(caplog):
    url = "ws://user:password@127.0.0.1:3001/onebot?token=secret#fragment"
    socket = FakeWebSocket()
    session = FakeSession([socket])
    async def close_after_login(old, new):
        await socket.close()

    client = OneBotWSClient(BridgeConfig(onebot_ws_url=url), AsyncMock(), close_after_login)
    client._session = session
    with caplog.at_level("INFO"):
        await client._connect_once()
    assert session.calls[0][0] == url
    assert "Connecting to OneBot WS: ws://127.0.0.1:3001/onebot" in caplog.text
    assert all(value not in caplog.text for value in ("password", "secret", "fragment"))


@pytest.mark.asyncio
async def test_websocket_start_rejects_insecure_bearer_before_creating_session(monkeypatch):
    def unexpected_session():
        pytest.fail("insecure configuration attempted to create a session")

    monkeypatch.setattr(onebot_client.aiohttp, "ClientSession", unexpected_session)
    client = OneBotWSClient(
        BridgeConfig(onebot_ws_url="ws://gateway.example", onebot_token="synthetic-token"),
        AsyncMock(),
    )
    with pytest.raises(ValueError, match="wss:// or a loopback"):
        await client.start()


@pytest.fixture
async def start_client(monkeypatch):
    clients = []

    async def start(*connections, on_event=None, **config_overrides):
        session = FakeSession(connections)
        monkeypatch.setattr(onebot_client.aiohttp, "ClientSession", lambda: session)
        transitions = asyncio.Queue()

        async def on_session_change(old, new):
            transitions.put_nowait((old, new))

        client = OneBotWSClient(
            BridgeConfig(onebot_reconnect_delay_sec=0.001, **config_overrides),
            on_event if on_event is not None else AsyncMock(),
            on_session_change,
        )
        clients.append(client)
        await client.start()
        return client, session, transitions

    yield start

    for client in clients:
        await client.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("expected_qq", ["", "10001", "99999"])
async def test_login_sets_account_state_and_sends_bearer_if_configured(start_client, expected_qq):
    ws = FakeWebSocket()
    token = "fixture-token" if expected_qq else ""
    url = "wss://onebot.invalid/socket"
    client, session, transitions = await start_client(
        ws, expected_self_qq=expected_qq, onebot_token=token, onebot_ws_url=url
    )

    before, connected = await next_item(transitions)
    authorized = expected_qq != "99999"
    assert before.reason == "disconnected"
    assert connected.connected is True
    assert connected.authorized is authorized
    assert (connected.account_id, connected.nickname) == ("10001", "Bot")
    assert connected.connection_id
    if authorized:
        assert connected.reason == "ok"
    else:
        assert connected.reason == "logged_in_account_mismatch (got 10001, expected 99999)"
    assert client.session_state == connected

    await client.start()
    assert session.calls == [
        (url, {
            "headers": {"Authorization": f"Bearer {token}"} if token else {},
            "heartbeat": 30.0,
            "autoping": True,
        })
    ]

    await client.stop()
    previous, stopped = await next_item(transitions)
    assert previous == connected
    assert client.session_state == stopped
    assert (stopped.connected, stopped.authorized, stopped.reason) == (False, False, "stopped")
    assert stopped.account_id is None
    assert stopped.connection_id is None
    assert ws.closed and session.closed


@pytest.mark.asyncio
async def test_reconnects_after_connection_error_and_empty_login(start_client):
    bad_login = FakeWebSocket(user_id=" ")
    healthy = FakeWebSocket()
    client, session, transitions = await start_client(
        OSError("dial failed"), bad_login, healthy
    )

    _, dial_error = await next_item(transitions)
    _, login_error = await next_item(transitions)
    _, connected = await next_item(transitions)
    assert not dial_error.connected
    assert dial_error.reason == "connection_error: OSError"
    assert "dial failed" not in dial_error.reason
    assert not login_error.connected
    assert login_error.reason == "connection_error: OneBotSendError"
    assert "user_id" not in login_error.reason
    assert connected.authorized
    assert client.session_state == connected
    assert bad_login.closed
    assert len(session.calls) == 3


@pytest.mark.asyncio
async def test_disconnect_fails_pending_action_cancels_events_and_reconnects(start_client):
    first_ws = FakeWebSocket()
    second_ws = FakeWebSocket()
    handling = asyncio.Event()
    cancelled = asyncio.Event()

    async def on_event(event, state):
        handling.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    client, _, transitions = await start_client(first_ws, second_ws, on_event=on_event)
    _, first = await next_item(transitions)
    first_ws.feed_json({"post_type": "message"})
    await asyncio.wait_for(handling.wait(), timeout=2)

    pending = asyncio.create_task(client.call_action("pending", {}))
    try:
        await next_item(first_ws.actions)
        await first_ws.close()
        with pytest.raises(OneBotUncertainSendError, match="disconnected before action receipt"):
            await asyncio.wait_for(pending, timeout=2)

        previous, disconnected = await next_item(transitions)
        assert previous == first and not disconnected.authorized
        _, second = await next_item(transitions)
        assert second.connected and second.authorized
        assert second.connection_id != first.connection_id
        assert cancelled.is_set()
        assert client._pending == {}
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_concurrent_actions_match_out_of_order_string_echoes(start_client):
    ws = FakeWebSocket()
    client, _, transitions = await start_client(ws)
    await next_item(transitions)
    first = asyncio.create_task(client.call_action("first", {"id": 1}))
    second = asyncio.create_task(client.call_action("second", {"id": 2}))
    try:
        frames = {}
        for _ in range(2):
            frame = await next_item(ws.actions)
            frames[frame["action"]] = frame
        assert frames["first"]["params"] == {"id": 1}
        assert frames["second"]["params"] == {"id": 2}
        assert frames["first"]["echo"] != frames["second"]["echo"]

        ws.feed_json({"echo": "unknown", "status": "ok"})
        ws.feed_json({"echo": ["invalid"], "status": "ok"})
        second_response = ws.reply(frames["second"], data={"id": 2})
        assert await asyncio.wait_for(second, timeout=2) == second_response
        assert not first.done()
        assert set(client._pending) == {frames["first"]["echo"]}

        first_response = ws.reply(frames["first"], data={"id": 1})
        assert await asyncio.wait_for(first, timeout=2) == first_response
        assert client._pending == {}
    finally:
        first.cancel()
        second.cancel()
        await asyncio.gather(first, second, return_exceptions=True)


@pytest.mark.asyncio
async def test_action_timeout_cleans_pending_and_late_receipt_is_ignored(start_client):
    ws = FakeWebSocket()
    client, _, transitions = await start_client(ws, onebot_action_timeout_sec=0.05)
    await next_item(transitions)

    with pytest.raises(OneBotUncertainSendError, match="Timed out waiting.*missing"):
        await client.call_action("missing", {})
    timed_out_frame = await next_item(ws.actions)
    assert client._pending == {}

    # A synchronously queued action response avoids racing the next deadline.
    send_json = ws.send_json

    async def reply_immediately(frame):
        await send_json(frame)
        ws.reply(timed_out_frame, data="late")
        ws.reply(frame, data="current")

    ws.send_json = reply_immediately
    assert (await client.call_action("next", {}))["data"] == "current"
    assert client._pending == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("closed_socket", [False, True])
async def test_action_without_open_websocket_raises(closed_socket):
    client = OneBotWSClient(BridgeConfig(), AsyncMock())
    if closed_socket:
        ws = FakeWebSocket()
        await ws.close()
        client._ws = ws

    with pytest.raises(OneBotSendError, match="WebSocket is not connected"):
        await client.call_action("send_private_msg", {})
    assert client._pending == {}


@pytest.mark.asyncio
async def test_action_send_error_preserves_cause_and_cleans_pending(start_client):
    ws = FakeWebSocket()
    client, _, transitions = await start_client(ws)
    await next_item(transitions)
    ws.send_error = OSError("broken pipe")

    with pytest.raises(OneBotSendError, match="Failed sending action sample: broken pipe") as exc:
        await client.call_action("sample", {})
    assert exc.value.__cause__ is ws.send_error
    assert client._pending == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "detail"),
    [
        ({"status": "FAILED", "wording": "denied"}, "denied"),
        ({"retcode": 100, "message": "unsupported"}, "unsupported"),
    ],
)
async def test_failed_action_receipt_raises_send_error(start_client, fields, detail):
    ws = FakeWebSocket()
    client, _, transitions = await start_client(ws)
    await next_item(transitions)
    pending = asyncio.create_task(client.call_action("sample", {}))
    try:
        ws.reply(await next_item(ws.actions), **fields)
        with pytest.raises(OneBotSendError, match=detail):
            await asyncio.wait_for(pending, timeout=2)
        assert client._pending == {}
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_frame", [aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR])
async def test_reader_filters_frames_and_recovers_from_event_callback_error(
    start_client, caplog, terminal_frame
):
    ws = FakeWebSocket()
    events = asyncio.Queue()

    async def on_event(payload, state):
        events.put_nowait((payload, state))
        if payload["post_type"] == "message":
            raise RuntimeError("handler failed")

    client, _, transitions = await start_client(ws, FakeWebSocket(), on_event=on_event)
    _, connected = await next_item(transitions)
    message = {"post_type": "message", "message_id": 1}
    notice = {"post_type": "notice", "notice_type": "notify"}

    ws.feed_frame(aiohttp.WSMsgType.BINARY, b"ignored")
    ws.feed_frame(aiohttp.WSMsgType.TEXT, "{invalid")
    ws.feed_json(["not an object"])
    ws.feed_json({"post_type": "meta_event"})
    ws.feed_json(message)
    ws.feed_json(notice)
    assert await next_item(events) == (message, connected)
    assert await next_item(events) == (notice, connected)

    ws.feed_frame(terminal_frame)
    ws.feed_json({"post_type": "notice", "ignored": True})
    _, disconnected = await next_item(transitions)
    assert not disconnected.connected
    _, reconnected = await next_item(transitions)
    assert reconnected == client.session_state
    assert reconnected.connection_id != connected.connection_id
    assert events.empty()
    assert "Ignored non-JSON OneBot WS frame" in caplog.text
    assert "Unhandled error while processing OneBot event" in caplog.text


def test_event_task_limit_must_be_positive():
    with pytest.raises(ValueError, match="max_event_tasks must be positive"):
        OneBotWSClient(BridgeConfig(), AsyncMock(), max_event_tasks=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("eof", [False, True], ids=["close", "eof"])
async def test_reconnect_blocks_actions_during_login_and_after_mismatch(start_client, eof):
    first = FakeWebSocket()
    second = FakeWebSocket()
    second.send_json = AsyncMock(side_effect=second.actions.put_nowait)
    client, _, transitions = await start_client(first, second, expected_self_qq="10001")
    _, authorized = await next_item(transitions)
    if eof:
        first.frames.put_nowait(None)
    else:
        await first.close()
    handshake = await next_item(second.actions)
    assert handshake["action"] == "get_login_info"
    previous, disconnected = await next_item(transitions)
    assert previous == authorized and not disconnected.authorized
    with pytest.raises(OneBotSendError):
        await asyncio.wait_for(client.call_action("send_private_msg", {}), 1)
    second.reply(handshake, data={"user_id": "99999"})
    _, mismatch = await next_item(transitions)
    assert mismatch.connected and not mismatch.authorized
    with pytest.raises(OneBotSendError):
        await client.call_action("send_private_msg", {})
    assert second.actions.empty()
