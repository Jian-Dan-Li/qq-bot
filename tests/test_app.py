from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from aiohttp.test_utils import TestClient, TestServer

from qq_voice_bridge import app as app_module
from qq_voice_bridge.app import BridgeApplication, DemoOneBotTransport
from qq_voice_bridge.config import BridgeConfig


@pytest.mark.asyncio
async def test_demo_transport_records_send_results_and_message_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timestamp = "2026-01-01T00:00:00+00:00"
    monkeypatch.setattr(app_module, "utc_now_iso", lambda: timestamp)
    transport = DemoOneBotTransport(account_id="123", nickname="Demo")
    audio = tmp_path / "sample.wav"
    image = tmp_path / "sample.png"

    assert transport.recent_sent() == []
    assert transport.session_state.connected and transport.session_state.authorized
    assert transport.session_state.account_id == "123"
    assert transport.session_state.nickname == "Demo"
    assert transport.session_state.reason == "demo_mode"
    assert re.fullmatch(r"demo-[0-9a-f]{8}", transport.session_state.connection_id)
    messages = [
        await transport.send_text("group", "555", "hello", at_user_id="456"),
        await transport.send_text("private", "456", "hello", at_user_id="789"),
        await transport.send_voice("private", "456", audio),
        await transport.send_image("group", "555", image),
        await transport.send_image("private", "456", image, as_sticker=False),
    ]
    for result in messages:
        assert result["status"] == "ok" and result["retcode"] == 0
        assert re.fullmatch(r"[0-9a-f]{8}", result["data"]["message_id"])
    assert await transport.send_poke("group", "555", "456") == {
        "status": "ok",
        "retcode": 0,
        "data": None,
    }

    assert transport.recent_sent() == [
        {
            "timestamp": timestamp,
            "chat_type": chat_type,
            "target_id": target,
            "kind": kind,
            "content": content,
        }
        for chat_type, target, kind, content in [
            ("group", "555", "poke", "poke->456"),
            ("private", "456", "image", "sample.png"),
            ("group", "555", "sticker", "sample.png"),
            ("private", "456", "record (voice)", str(audio)),
            ("private", "456", "text", "hello"),
            ("group", "555", "text", "@456 hello"),
        ]
    ]


@pytest.mark.asyncio
async def test_demo_transport_keeps_only_50_most_recent_messages() -> None:
    transport = DemoOneBotTransport()
    for index in range(53):
        await transport.send_text("private", "456", f"message {index}")

    recent = transport.recent_sent()
    assert [item["content"] for item in recent] == [
        f"message {index}" for index in range(52, 2, -1)
    ]
    recent.clear()
    assert len(transport.recent_sent()) == 50


@pytest.fixture
def demo_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> BridgeConfig:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(
        app_module,
        "OneBotWSClient",
        Mock(side_effect=AssertionError("Demo mode must not create a websocket client")),
    )
    return BridgeConfig(
        admin_token="production-token",
        outbox_dir=tmp_path / "original_outbox",
        settings_file=tmp_path / "original_settings.json",
        memory_file=tmp_path / "original_memory.json",
        stickers_dir=tmp_path / "original_stickers",
        tts_emotion_refs_file=tmp_path / "original_refs.json",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("token", "expected_token"),
    [(" demo-token ", "demo-token"), ("production-token", "generated-demo-token")],
)
async def test_demo_mode_initializes_transport_callbacks_and_isolated_paths(
    demo_config: BridgeConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    token: str,
    expected_token: str,
) -> None:
    token_factory = Mock(return_value="generated-demo-token")
    monkeypatch.setattr(app_module.secrets, "token_urlsafe", token_factory)
    app = BridgeApplication(demo_config, demo_mode=True, demo_token=token)
    root = app.config.outbox_dir.parent
    try:
        transport = app._demo_transport
        assert isinstance(transport, DemoOneBotTransport)
        assert transport.session_state.account_id == "100001"
        assert app._ws_client is None
        assert app._worker._transport is transport
        assert app._admin._demo_simulate == app._simulate_demo_message
        assert app._admin._demo_messages == transport.recent_sent
        assert app.config.allowed_private_qq == frozenset({"200002"})
        assert app.config.admin_token == expected_token
        assert demo_config.admin_token == "production-token"
        assert demo_config.allowed_private_qq == frozenset()
        assert root.parent == tmp_path
        assert root.is_dir()
        for field in (
            "outbox_dir",
            "settings_file",
            "memory_file",
            "stickers_dir",
            "tts_emotion_refs_file",
        ):
            assert getattr(app.config, field).parent == root
            assert not getattr(demo_config, field).exists()
        if expected_token == "generated-demo-token":
            token_factory.assert_called_once_with(24)
        else:
            token_factory.assert_not_called()
    finally:
        await app.stop()
    assert not root.exists()


@pytest.mark.asyncio
async def test_demo_health_tracks_delivered_reply_and_skips_external_probes(demo_config):
    app = BridgeApplication(demo_config, demo_mode=True, demo_token="demo-secret")
    await app._worker.start()
    try:
        async with TestClient(TestServer(app._admin.app)) as client:
            headers = {"Authorization": "Bearer demo-secret"}
            await app._simulate_demo_message("/ping", "200002")
            async with asyncio.timeout(2):
                while app._worker.pending_count or app._worker.is_busy:
                    await asyncio.sleep(0.01)
            status = await (await client.get("/api/status", headers=headers)).json()
            assert status["demo_mode"] and status["demo_sent"][0]["content"] == "pong"
            assert status["health_stats"]["sources"]["private"] == 1
            result = await (await client.post("/api/diagnostics", headers=headers)).json()
            assert all(result[item]["status"] == "skipped" for item in ("primary", "fallback", "tts"))
    finally:
        await app.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sender_id", "expected_sender", "accepted"),
    [
        ("", "200002", True),
        ("200002", "200002", True),
        ("999999", "999999", False),
    ],
    ids=["default-sender", "allowed-sender", "blocked-sender"],
)
async def test_simulate_demo_message_dispatches_private_event(
    demo_config: BridgeConfig,
    monkeypatch: pytest.MonkeyPatch,
    sender_id: str,
    expected_sender: str,
    accepted: bool,
) -> None:
    app = BridgeApplication(demo_config, demo_mode=True)
    handler = AsyncMock(wraps=app._handler.handle_event)
    monkeypatch.setattr(app._handler, "handle_event", handler)
    try:
        assert await app._simulate_demo_message("/ping", sender_id) == {
            "accepted": accepted,
            "sender_id": expected_sender,
            "text": "/ping",
        }
        assert handler.await_count == 1
        event, session = handler.await_args.args
        assert app._demo_transport is not None
        assert session is app._demo_transport.session_state
        assert re.fullmatch(r"demo-[0-9a-f]{8}", event["message_id"])
        assert event == {
            "post_type": "message",
            "message_type": "private",
            "self_id": session.account_id,
            "user_id": expected_sender,
            "message_id": event["message_id"],
            "message": [{"type": "text", "data": {"text": "/ping"}}],
        }
        assert app._worker.pending_count == (1 if accepted else 0)
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_demo_lifecycle_cancels_cleanup_after_recovering_from_error(
    demo_config: BridgeConfig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app = BridgeApplication(demo_config, demo_mode=True)
    transport = app._demo_transport
    assert transport is not None
    admin_start = AsyncMock()
    admin_stop = AsyncMock()
    llm_close = AsyncMock(wraps=app._llm.close)
    tts_close = AsyncMock(wraps=app._tts.close)
    demo_start = AsyncMock(wraps=transport.start)
    demo_stop = AsyncMock(wraps=transport.stop)
    cleanup = Mock(side_effect=[OSError("cleanup failed"), 2])
    monkeypatch.setattr(app._admin, "start", admin_start)
    monkeypatch.setattr(app._admin, "stop", admin_stop)
    monkeypatch.setattr(app._llm, "close", llm_close)
    monkeypatch.setattr(app._tts, "close", tts_close)
    monkeypatch.setattr(transport, "start", demo_start)
    monkeypatch.setattr(transport, "stop", demo_stop)
    monkeypatch.setattr(app._tts, "cleanup_expired_files", cleanup)

    sleeping = asyncio.Event()
    cancelled = asyncio.Event()
    never_wake = asyncio.Event()

    async def controlled_sleep(_seconds: int) -> None:
        if cleanup.call_count == 1:
            return
        sleeping.set()
        try:
            await never_wake.wait()
        finally:
            cancelled.set()

    cleanup_sleep = AsyncMock(side_effect=controlled_sleep)
    monkeypatch.setattr(
        app_module,
        "asyncio",
        SimpleNamespace(
            create_task=asyncio.create_task,
            sleep=cleanup_sleep,
            CancelledError=asyncio.CancelledError,
        ),
    )
    root = app.config.outbox_dir.parent
    caplog.set_level("INFO", logger=app_module.__name__)

    try:
        await app.start()
        assert app.config.outbox_dir.is_dir()
        admin_start.assert_awaited_once_with()
        demo_start.assert_awaited_once_with()
        task = app._cleanup_task
        runner = app._worker._runner_task
        assert task is not None and runner is not None
        await asyncio.wait_for(sleeping.wait(), timeout=2)
        assert not task.done() and not runner.done()
        assert cleanup.call_args_list == [call(), call()]
        assert cleanup_sleep.await_args_list == [call(3600), call(3600)]
        assert "Error during periodic outbox cleanup." in caplog.messages
        assert "Cleaned up 2 expired uncertain WAV file(s)." in caplog.messages
    finally:
        await asyncio.wait_for(app.stop(), timeout=2)

    assert cancelled.is_set()
    assert task.cancelled()
    assert runner.done()
    assert app._cleanup_task is None
    assert app._worker._runner_task is None
    admin_stop.assert_awaited_once_with()
    demo_stop.assert_awaited_once_with()
    llm_close.assert_awaited_once_with()
    tts_close.assert_awaited_once_with()
    assert not root.exists()


@pytest.mark.asyncio
async def test_session_change_replaces_handler_only_on_account_switch(demo_config):
    from dataclasses import replace

    app = BridgeApplication(demo_config, demo_mode=True)
    session = app._demo_transport.session_state
    app._worker.on_session_change = AsyncMock()
    handler = app._handler
    disconnected = replace(session, account_id=None, connected=False, authorized=False)
    await app._dispatch_session_change(session, disconnected)
    await app._dispatch_session_change(disconnected, replace(session, connection_id="reconnect"))
    assert app._handler is handler
    await app._dispatch_session_change(disconnected, replace(session, account_id="other"))
    assert app._handler is not handler
    assert app._worker._crowd_checker.__self__ is app._handler
    assert app._worker._on_bot_message_sent.__self__ is app._handler
