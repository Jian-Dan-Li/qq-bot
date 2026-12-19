from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
import httpx
from aiohttp.test_utils import TestClient, TestServer

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task
from qq_voice_bridge._bilibili import BILIBILI_CONTEXT_HEADER, BilibiliVideoSummary, is_allowed_cover_url
from qq_voice_bridge._image_gen import (
    MAX_IMAGE_GEN_PROMPT_CHARS, ImageGenClient, ImageGenError, ImageGenRefundableError,
)
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.app import BridgeApplication
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.handlers import MessageHandler
from qq_voice_bridge.onebot_client import OneBotUncertainSendError
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker


@pytest.fixture
def bridge(tmp_path):
    cfg = replace(
        _cfg(tmp_path), allowed_private_qq=frozenset({"20002"}), allowed_group_ids=frozenset({"88"}),
        group_chime_enabled=False, group_other_cooldown_sec=0, group_cooldown_sec=0,
        image_gen_api_key="private-test-key", image_gen_base_url="https://private.invalid",
        image_gen_model="model", admin_token="token", llm_provider="gemini",
        stickers_dir=tmp_path / "stickers", tts_emotion_refs_file=tmp_path / "refs.json",
        vision_max_images=1, vision_max_bytes=78901,
    )
    client = ImageGenClient(outbox_dir=cfg.outbox_dir)
    client.generate_bytes = AsyncMock(return_value=(b"image", ".png"))
    client.cleanup_file = Mock(wraps=client.cleanup_file)
    transport = FakeTransport()
    transport.send_image = AsyncMock(return_value={})
    worker = BridgeWorker(
        cfg, AccountSettingsStore(cfg.settings_file), FakeLLM(), FakeTTS(cfg.outbox_dir),
        transport, image_gen_client=client, bilibili_resolver=AsyncMock(),
    )
    yield worker
    worker.long_memory.close()


@pytest.fixture
def message(bridge):
    handler = MessageHandler(bridge._config, bridge.enqueue, settings=bridge._settings)

    async def send(text, *, group=False, at=False, owner=True):
        segments = [{"type": "text", "data": {"text": text}}]
        if at:
            segments.insert(0, {"type": "at", "data": {"qq": "10001"}})
        event = {
            "post_type": "message", "message_type": "group" if group else "private",
            "user_id": 20002 if owner else 33, "group_id": 88, "message": segments,
        }
        if not await handler.handle_event(event, bridge._transport.session_state):
            return False
        await bridge.process_one(bridge._queue.popleft())
        return True

    return send


@pytest.mark.asyncio
async def test_bilibili_routing_and_vision(bridge, message, monkeypatch):
    link = "https://www.bilibili.com/video/BV1xx411c7mD"
    cover = "https://i0.hdslb.com/cover.jpg"
    resolve = bridge._bilibili.resolve_from_texts
    resolve.return_value = BilibiliVideoSummary(
        "BV1xx411c7mD", "隔离标题", "up", "生活", 1, 2, 3, 4, 5, 6, 7, "", (), "", cover
    )
    download = AsyncMock(return_value=[])
    monkeypatch.setattr("qq_voice_bridge.worker.download_images_for_vision", download)
    assert not await message(link, group=True, owner=False)
    resolve.assert_not_awaited()
    assert await message(link)
    resolve.assert_awaited_once_with(link, "", scope_key="private:20002")
    download.assert_not_awaited()
    assert BILIBILI_CONTEXT_HEADER in bridge._llm.calls[-1][0]
    bridge._settings.set_media_tools({"bilibili_cover_vision_enabled": True})
    assert await message("/ask " + link, group=True, at=True, owner=False)
    resolve.assert_awaited_with(link, "", scope_key="group:88")
    assert BILIBILI_CONTEXT_HEADER in bridge._llm.calls[-1][0]
    download.assert_awaited_once_with(
        (cover,),
        max_images=1,
        max_bytes=78901,
        allowed_hosts=None,
        url_validator=is_allowed_cover_url,
    )
    for key in ("private:20002", "group:88"):
        history = str(bridge.memory.get_history("10001", key))
        assert link in history and "隔离标题" not in history and BILIBILI_CONTEXT_HEADER not in history
    await bridge.process_one(replace(_task("ask", "评价"), quoted_context=link, image_urls=("own",)))
    download.assert_awaited_with(("own",), max_images=1, max_bytes=78901, allowed_hosts=None)
    prompt = bridge._llm.calls[-1][0]
    assert prompt.index(link) < prompt.index(BILIBILI_CONTEXT_HEADER) < prompt.index("评价")
    resolve.reset_mock()
    bridge._settings.set_group_policy("88", {"bilibili_enabled": False})
    assert await message(link, group=True, at=True)
    bridge._settings.set_media_tools({"bilibili_enabled": False})
    assert await message(link)
    resolve.assert_not_awaited()


@pytest.mark.asyncio
async def test_unverified_forward_only_sends_a_notice_without_using_a_model(bridge):
    from qq_voice_bridge._rich_message import FORWARD_UNAVAILABLE

    lookup = AsyncMock(return_value={"messages": [{"message": "unverified"}]})
    handler = MessageHandler(
        bridge._config, bridge.enqueue, settings=bridge._settings, fetch_forward_msg=lookup,
    )
    event = {
        "post_type": "message", "message_type": "private", "user_id": 20002,
        "message": [{"type": "forward", "data": {"id": "forward-test"}}],
    }
    assert await handler.handle_event(event, bridge._transport.session_state)
    await bridge.process_one(bridge._queue.popleft())
    assert bridge._transport.sent_texts == [("private", "20002", FORWARD_UNAVAILABLE)]
    assert not bridge._llm.calls


@pytest.mark.asyncio
async def test_draw_routing(bridge, message):
    settings = bridge._settings
    upstream = bridge._image_gen.generate_bytes
    transport = bridge._transport
    assert await message("/draw 小猫")
    assert "未开启" in transport.sent_texts[-1][2]
    settings.set_media_tools({"image_gen_enabled": True})
    for text, expected in [("/画图", "用法"), ("/draw", "用法"),
                           ("/draw " + "猫" * (MAX_IMAGE_GEN_PROMPT_CHARS + 1), "字")]:
        assert await message(text)
        assert expected in transport.sent_texts[-1][2]
    assert not await message("/draw 猫", group=True, owner=False)
    assert await message("/draw 猫", group=True, at=True, owner=False)
    assert "未向" in transport.sent_texts[-1][2]
    upstream.assert_not_awaited()
    assert await message("/画图 小猫")
    upstream.assert_awaited_once_with("小猫")
    assert await message("/draw 猫", group=True)
    settings.set_group_policy("88", {"image_gen_enabled": True})
    assert await message("/画图 狗", group=True, owner=False)
    path = bridge._image_gen.cleanup_file.call_args.args[0]
    transport.send_image.assert_awaited_with("group", "88", path, as_sticker=False)
    assert not path.exists() and bridge._image_gen.cleanup_file.call_count == 3
    assert await message("/draw 猫", group=True, owner=False)
    assert "冷却" in transport.sent_texts[-1][2]
    settings.set_media_tools({"image_gen_scope": "owner_only"})
    assert await message("/draw 猫", group=True, owner=False)
    assert "未向" in transport.sent_texts[-1][2]
    settings.set_group_policy("88", {"muted": True})
    assert not await message("/draw 猫", group=True)
    assert upstream.await_count == 3


@pytest.mark.asyncio
async def test_draw_limits_and_single_flight(bridge, message):
    patch = bridge._settings.set_media_tools
    patch({"image_gen_enabled": True, "image_gen_global_daily_limit": 1})
    assert await message("/draw 花")
    assert await message("/draw 花")
    assert "全局" in bridge._transport.sent_texts[-1][2]
    patch({"image_gen_global_daily_limit": 5, "image_gen_group_daily_limit": 0})
    assert await message("/draw 花", group=True)
    assert "本群" in bridge._transport.sent_texts[-1][2]
    lease, _ = bridge._image_gen_quota.acquire(chat_type="private", sender_id="1", target_id="1")
    assert await message("/draw 花")
    assert "正在绘制" in bridge._transport.sent_texts[-1][2]
    bridge._image_gen_quota.release(lease, success=False)
    bridge._image_gen.generate_bytes.assert_awaited_once()
    bridge._image_gen = None
    assert await message("/draw 花")
    assert "配置" in bridge._transport.sent_texts[-1][2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["preflight", "upstream", "send", "timeout", "uncertain", "cancel", "revoked"]
)
async def test_draw_rollback_and_cleanup(bridge, message, failure):
    bridge._settings.set_media_tools({"image_gen_enabled": True})
    client = bridge._image_gen
    if failure == "preflight":
        client.generate_bytes.side_effect = ImageGenRefundableError("private-test-key")
    elif failure == "upstream":
        client.generate_bytes.side_effect = ImageGenError("private-test-key")
    elif failure == "revoked":
        async def revoke(prompt):
            bridge._settings.set_media_tools({"image_gen_enabled": False})
            return b"image", ".png"
        client.generate_bytes.side_effect = revoke
    elif failure == "uncertain":
        bridge._transport.send_image.side_effect = OneBotUncertainSendError(
            "timeout waiting receipt"
        )
    else:
        bridge._transport.send_image.side_effect = {
            "send": RuntimeError("private-test-key"), "timeout": TimeoutError(), "cancel": asyncio.CancelledError()
        }[failure]
    if failure == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await message("/draw 山", group=True)
    else:
        assert await message("/draw 山", group=True)
    quota = bridge.image_gen_quota_snapshot()
    assert quota["in_flight"] == 0
    kept = failure != "preflight"
    if kept:
        # An upstream attempt may be billable even when no file is delivered.
        assert quota["global_used"] == 1
        assert quota["group_used"] == {"88": 1}
    else:
        # A preflight failure releases both daily reservations and cooldown.
        assert quota["global_used"] == 0 and not quota["group_used"]
    retained = failure in {"cancel", "uncertain"}
    if failure in {"preflight", "upstream"}:
        client.cleanup_file.assert_not_called()
    elif retained:
        # Uncertain/cancelled delivery keeps the file for TTL cleanup.
        client.cleanup_file.assert_not_called()
        files = list(bridge._config.outbox_dir.iterdir())
        assert len(files) == 1 and files[0].name.startswith("draw-")
    else:
        client.cleanup_file.assert_called_once()
        assert not list(bridge._config.outbox_dir.iterdir())
    if failure in {"preflight", "upstream", "revoked"}:
        bridge._transport.send_image.assert_not_awaited()
    if failure == "uncertain":
        assert "未确认" in bridge._transport.sent_texts[-1][2]
    assert "private-test-key" not in str((bridge._transport.sent_texts, bridge.recent_logs()))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["preflight", "auth", "connect", "timeout", "invalid-image", "disk", "server-error"],
)
async def test_draw_refunds_only_demonstrably_unbilled_attempts(bridge, message, monkeypatch, failure):
    bridge._settings.set_media_tools({"image_gen_enabled": True, "image_gen_scope": "group_opt_in"})
    bridge._settings.set_group_policy("88", {"image_gen_enabled": True})
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        if failure == "connect":
            raise httpx.ConnectTimeout("synthetic connection timeout")
        if failure == "timeout":
            raise httpx.ReadTimeout("synthetic timeout")
        if failure == "auth":
            return httpx.Response(401)
        if failure == "server-error":
            return httpx.Response(502)
        return httpx.Response(200, json={
            "data": [{"b64_json": "invalid!" if failure == "invalid-image" else "iVBORw0KGgoAAA=="}],
        })

    def reject_write(*args):
        raise OSError("synthetic disk failure")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        image_gen = ImageGenClient(
            api_key="" if failure == "preflight" else "test-key",
            model="test", http_client=http, outbox_dir=bridge._config.outbox_dir,
        )
        bridge._image_gen = image_gen
        if failure == "disk":
            monkeypatch.setattr(type(bridge._config.outbox_dir), "write_bytes", reject_write)
        assert await message("/draw test", group=True, owner=False)
        quota = bridge.image_gen_quota_snapshot()
        refunded = failure in {"preflight", "auth", "connect"}
        assert quota["global_used"] == (0 if refunded else 1)
        assert quota["group_used"] == ({} if refunded else {"88": 1})
        assert quota["in_flight"] == 0
        assert calls == (0 if failure == "preflight" else 1)
        assert await message("/draw test again", group=True, owner=False)
        assert ("冷却" in bridge._transport.sent_texts[-1][2]) == (not refunded)
        if failure in {"auth", "connect"}:
            assert calls == 2
        bridge._transport.send_image.assert_not_awaited()


def test_media_persistence(tmp_path):
    cfg = _cfg(tmp_path)
    path = cfg.settings_file
    path.write_text('{"group_policies":{"88":{"muted":true}}}', encoding="utf8")
    store = AccountSettingsStore(path)
    policy = store.resolve_group_policy("88", cfg)
    assert policy.muted and policy.bilibili_enabled and not policy.image_gen_enabled
    assert not store.get_media_tools(cfg)["image_gen_enabled"]
    store.set_media_tools({"image_gen_enabled": True})
    store.set_media_tools({"image_gen_global_daily_limit": 0})
    store.set_group_policy("88", {"bilibili_enabled": False, "image_gen_enabled": True})
    store = AccountSettingsStore(path)
    assert store.resolve_group_policy("88", cfg).image_gen_enabled
    assert not store.resolve_group_policy("88", cfg).bilibili_enabled
    media = store.get_media_tools(cfg)
    assert media["image_gen_enabled"] and media["image_gen_global_daily_limit"] == 0
    before = path.read_bytes()
    for key, values in {
        "image_gen_enabled": [1], "bilibili_cover_vision_enabled": ["true"],
        "image_gen_scope": [[], "all"], "image_gen_provider": ["openai"],
        "image_gen_global_daily_limit": [True, 501, 1.0],
        "image_gen_group_daily_limit": [-1, 201, False],
        "image_gen_user_cooldown_sec": [True, float("nan"), float("inf"), -1, 86401],
    }.items():
        for value in values:
            with pytest.raises(ValueError):
                store.set_media_tools({key: value})
    for key in ("bilibili_enabled", "image_gen_enabled"):
        with pytest.raises(ValueError):
            store.set_group_policy("88", {key: 1})
    assert path.read_bytes() == before
    for broken in ("{", '{"media_tools":{"image_gen_enabled":1}}'):
        path.write_text(broken, encoding="utf8")
        with pytest.raises(OSError):
            AccountSettingsStore(path).set_media_tools({"image_gen_enabled": True})
        assert path.read_text(encoding="utf8") == broken


def test_media_env(monkeypatch, tmp_path):
    monkeypatch.setenv("IMAGE_GEN_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fallback")
    monkeypatch.setenv("GEMINI_BASE_URL", "https://fallback.invalid")
    monkeypatch.setenv("IMAGE_GEN_API_KEY", "")
    monkeypatch.setenv("IMAGE_GEN_BASE_URL", "")
    monkeypatch.setenv("BILIBILI_ENABLED", "false")
    monkeypatch.setenv("IMAGE_GEN_GROUP_DAILY_LIMIT", "0")
    cfg = BridgeConfig.from_env(tmp_path / "missing")
    assert cfg.effective_image_gen_api_key() == "fallback"
    assert cfg.effective_image_gen_base_url() == "https://fallback.invalid"
    assert not cfg.bilibili_enabled and cfg.image_gen_group_daily_limit == 0
    for key, value in [("IMAGE_GEN_MAX_BYTES", str(16 * 1024**2 + 1)), ("IMAGE_GEN_SCOPE", "all"),
                       ("IMAGE_GEN_PROVIDER", "unknown"), ("BILIBILI_TIMEOUT_SEC", "nan")]:
        with monkeypatch.context() as env:
            env.setenv(key, value)
            with pytest.raises(ValueError):
                BridgeConfig.from_env(tmp_path / "missing")


@pytest.mark.asyncio
async def test_media_admin(bridge, message):
    admin = AdminServer(bridge._config, bridge._settings, bridge._transport, bridge)
    auth = {"Authorization": "Bearer token"}
    route = "/api/media-tools"
    patch = {"image_gen_enabled": True, "image_gen_global_daily_limit": 3}
    async with TestClient(TestServer(admin.app)) as client:
        status = await (await client.get("/api/status", headers=auth)).json()
        assert status["media_tools"]["image_gen_configured"]
        assert status["image_gen_quota"]["global_used"] == 0
        assert (await client.post(route, json=patch)).status == 401
        assert (await client.post(route, headers={**auth, "Host": "bad.invalid"}, json=patch)).status == 403
        assert (await client.post(route, headers=auth, json={"image_gen_enabled": 1})).status == 400
        assert (await client.post(route, headers=auth, json={"x": "a" * 4096})).status == 413
        assert not bridge._settings.get_media_tools(bridge._config)["image_gen_enabled"]
        result = await (await client.post(route, headers=auth, json=patch)).json()
        assert result["media_tools"]["image_gen_enabled"]
        assert result["image_gen_quota"]["global_limit"] == 3
        for secret in ("private-test-key", "private.invalid"):
            assert secret not in json.dumps([status, result])
        policy = {"image_gen_enabled": True, "bilibili_enabled": False}
        response = await client.post("/api/group-policy", headers=auth, json={"group_id": "88", "policy": policy})
        assert response.status == 200
        assert bridge._settings.get_group_policies()["88"] == policy
        assert await message("/draw 猫", group=True, owner=False)
        bridge._transport.send_image.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancel_during_file_write(bridge, message):
    bridge._settings.set_media_tools({"image_gen_enabled": True})
    written, resume = asyncio.Event(), asyncio.Event()
    client = bridge._image_gen
    generate = client.generate_to_file

    async def delayed_path(prompt):
        path = await generate(prompt)
        written.set()
        await resume.wait()
        return path

    client.generate_to_file = delayed_path
    task = asyncio.create_task(message("/draw 山"))
    try:
        await asyncio.wait_for(written.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert bridge.image_gen_quota_snapshot()["in_flight"] == 1
        assert await message("/draw 海")
        client.generate_bytes.assert_awaited_once()
    finally:
        resume.set()
        await bridge.stop()
    assert bridge.image_gen_quota_snapshot()["in_flight"] == 0
    assert bridge.image_gen_quota_snapshot()["global_used"] == 1
    client.cleanup_file.assert_called_once()
    assert not list(bridge._config.outbox_dir.iterdir())
    bridge._transport.send_image.assert_not_awaited()


def test_image_gen_key_inheritance_requires_same_origin(tmp_path):
    cfg = replace(
        _cfg(tmp_path),
        image_gen_provider="gemini",
        gemini_api_key="main-gemini-key",
        openai_api_key="main-openai-key",
    )
    # Empty custom base URL inherits the provider key.
    assert cfg.effective_image_gen_api_key() == "main-gemini-key"
    # Same origin (including explicit default port / path) may inherit.
    for url in (
        "https://generativelanguage.googleapis.com",
        "https://generativelanguage.googleapis.com/v1beta",
        "https://GENERATIVELANGUAGE.GOOGLEAPIS.COM:443/v1",
    ):
        assert replace(cfg, image_gen_base_url=url).effective_image_gen_api_key() == "main-gemini-key"
    # Cross-origin custom URLs must never receive the main LLM key.
    for url in (
        "https://evil.example",
        "https://generativelanguage.googleapis.com:8443",
        "http://127.0.0.1:8080",
        "http://example.com",
    ):
        assert replace(cfg, image_gen_base_url=url).effective_image_gen_api_key() == ""
    # An explicit image key is always used for the configured endpoint.
    explicit = replace(cfg, image_gen_base_url="https://evil.example", image_gen_api_key="custom-key")
    assert explicit.effective_image_gen_api_key() == "custom-key"

    openai_cfg = replace(
        cfg,
        image_gen_provider="openai",
        openai_base_url="https://proxy.example/v1",
    )
    assert replace(openai_cfg, image_gen_base_url="https://proxy.example").effective_image_gen_api_key() == "main-openai-key"
    assert replace(openai_cfg, image_gen_base_url="https://api.openai.com").effective_image_gen_api_key() == ""


@pytest.mark.parametrize(
    "kwargs",
    [
        {"image_gen_base_url": "http://example.com"},
        {"image_gen_base_url": "ftp://example.com"},
        {"image_gen_base_url": "api.openai.com/v1"},
        {"image_gen_base_url": "https://example.com/\r\nX-Injected: 1"},
        {"image_gen_base_url": "https://user:pass@example.com"},
        {"image_gen_timeout_sec": 0},
        {"image_gen_timeout_sec": float("inf")},
        {"image_gen_timeout_sec": float("nan")},
        {"image_gen_timeout_sec": True},
        {"image_gen_global_daily_limit": -1},
        {"image_gen_global_daily_limit": 501},
        {"image_gen_global_daily_limit": True},
        {"image_gen_global_daily_limit": 1.0},
        {"image_gen_group_daily_limit": -1},
        {"image_gen_group_daily_limit": 201},
        {"image_gen_group_daily_limit": False},
        {"image_gen_user_cooldown_sec": -1},
        {"image_gen_user_cooldown_sec": 86401},
        {"image_gen_user_cooldown_sec": float("nan")},
        {"image_gen_user_cooldown_sec": float("inf")},
        {"image_gen_user_cooldown_sec": True},
    ],
)
def test_validate_rejects_invalid_image_gen_config(kwargs):
    with pytest.raises(ValueError):
        BridgeConfig(**kwargs).validate()


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com/v1",
        "http://127.0.0.1:8080/v1",
        "http://localhost:9000",
        "http://[::1]:1234/v1",
    ],
)
def test_validate_accepts_valid_image_gen_base_urls(url):
    BridgeConfig(image_gen_base_url=url).validate()


@pytest.mark.asyncio
async def test_app_wires_persistent_image_gen_quota(tmp_path):
    cfg = replace(
        _cfg(tmp_path),
        stickers_dir=tmp_path / "stickers",
        long_memory_file=tmp_path / "long_memory.db",
        tts_emotion_refs_file=tmp_path / "refs.json",
    )
    app = BridgeApplication(cfg)
    try:
        quota_path = cfg.settings_file.parent / "image_gen_quota.json"
        guard = app._worker._image_gen_quota
        assert guard._state_path == quota_path
        lease, msg = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
        assert lease is not None and msg == ""
        guard.release(lease, success=True)
        assert json.loads(quota_path.read_text(encoding="utf-8"))["global_used"] == 1
        restarted = BridgeApplication(cfg)
        try:
            assert restarted._worker._image_gen_quota.snapshot()["global_used"] == 1
        finally:
            await restarted.stop()
    finally:
        await app.stop()
