from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import Mock

import aiohttp
from aiohttp.test_utils import TestClient, TestServer
import httpx
import pytest

from qq_voice_bridge._health_stats import HealthStats
from qq_voice_bridge import stickers
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.llm_client import CloudLLMClient, extract_sticker_tag
from qq_voice_bridge.models import ChatMessage, ChatType, CommandTask, SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.stickers import StickerStore
from qq_voice_bridge.worker import BridgeWorker

# Minimal valid 1x1 PNG header bytes (passes magic-byte check)
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
GIF_BYTES = b"GIF89a" + b"\x00" * 24


def test_sticker_upload_grants_group_read_after_publish(tmp_path: Path, monkeypatch) -> None:
    store = StickerStore(tmp_path / "stickers")
    chmod_calls = []
    real_chmod = Path.chmod

    def record_chmod(path: Path, mode: int) -> None:
        assert path.read_bytes() == PNG_BYTES
        chmod_calls.append((path, mode))
        if os.name == "posix":
            real_chmod(path, mode)

    monkeypatch.setattr(stickers, "os", Mock(wraps=os, name="sticker_os"))
    monkeypatch.setattr(stickers.os, "name", "posix")
    monkeypatch.setattr(Path, "chmod", record_chmod)
    uploaded = store.save_upload("happy", "cat.png", PNG_BYTES)
    path = store.resolve_file("happy", str(uploaded["name"]))
    assert path is not None
    assert chmod_calls == [(path, 0o640)]
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_sticker_store_upload_pick_security_and_delete(tmp_path: Path) -> None:
    store = StickerStore(tmp_path / "stickers")
    assert store.has_any() is False
    assert store.available_categories() == []

    # Reject non-image payload
    with pytest.raises(ValueError, match="不是有效的图片"):
        store.save_upload("tsundere", "evil.png", b"not-an-image-at-all")

    # Reject invalid category
    with pytest.raises(ValueError, match="不支持的表情包分类"):
        store.save_upload("unknown_cat", "a.png", PNG_BYTES)

    # Upload 2 images into tsundere
    item1 = store.save_upload("tsundere", "a.png", PNG_BYTES)
    item2 = store.save_upload("tsundere", "b.gif", GIF_BYTES)
    assert store.has_any() is True
    assert store.available_categories() == ["tsundere"]
    assert item1["name"].endswith(".png")
    assert item2["name"].endswith(".gif")

    # Picking twice avoids immediate repeat
    first = store.pick("tsundere", "group:1", random_fn=lambda: 0.0)
    second = store.pick("tsundere", "group:1", random_fn=lambda: 0.0)
    assert first is not None and second is not None
    assert first != second

    # Path traversal is blocked
    assert store.resolve_file("tsundere", "../secret.txt") is None
    assert store.resolve_file("tsundere", "..\\secret.txt") is None
    assert store.delete("tsundere", "../secret.txt") is False

    # Delete works
    assert store.delete("tsundere", str(item1["name"])) is True
    assert store.delete("tsundere", str(item1["name"])) is False
    assert store.summary()["total"] == 1


@pytest.mark.parametrize("kind", ["symlink", "junction", "outside_root", "other_category"])
def test_unsafe_category_is_rejected_by_all_sticker_operations(tmp_path, monkeypatch, kind) -> None:
    store = StickerStore(tmp_path / "stickers")
    category = store.root_dir / "happy"
    image = category / "cat.png"
    image.write_bytes(PNG_BYTES)
    assert store.summary()["counts"]["happy"] == 1

    if kind in {"symlink", "junction"}:
        probe = "is_symlink" if kind == "symlink" else "is_junction"
        real_probe = getattr(Path, probe, lambda path: False)
        monkeypatch.setattr(Path, probe, lambda path: path == category or real_probe(path), raising=False)
    else:
        outside = tmp_path / "elsewhere" if kind == "outside_root" else store.root_dir / "angry"
        real_resolve = Path.resolve
        monkeypatch.setattr(Path, "resolve", lambda path, *a, **kw: outside if path == category else real_resolve(path, *a, **kw))

    store.ensure_dirs()
    assert store.summary()["counts"]["happy"] == 0
    assert not store.has_any()
    assert store.resolve_file("happy", image.name) is None
    assert store.pick("happy", "chat") is None
    assert store.pick_from_any(["happy"], "chat") is None
    assert not store.delete("happy", image.name)
    with pytest.raises(ValueError):
        store.save_upload("happy", "new.png", PNG_BYTES)
    assert list(category.iterdir()) == [image]


@pytest.mark.parametrize("kind", ["symlink", "outside_root", "other_category"])
def test_unsafe_sticker_file_is_rejected_even_when_listing_is_cached(tmp_path, monkeypatch, kind) -> None:
    store = StickerStore(tmp_path / "stickers")
    image = store.root_dir / "happy" / "stk-0123456789ab.png"
    image.write_bytes(PNG_BYTES)
    assert store.summary()["total"] == 1

    if kind == "symlink":
        real_probe = Path.is_symlink
        monkeypatch.setattr(Path, "is_symlink", lambda path: path == image or real_probe(path))
    else:
        outside = tmp_path if kind == "outside_root" else store.root_dir / "angry"
        real_resolve = Path.resolve
        monkeypatch.setattr(Path, "resolve", lambda path, *a, **kw: outside / image.name if path == image else real_resolve(path, *a, **kw))

    assert store.summary()["total"] == 0
    assert store.available_categories() == []
    assert store.resolve_file("happy", image.name) is None
    assert store.pick("happy", "chat") is None
    assert store.pick_from_any(["happy"], "chat") is None
    assert not store.delete("happy", image.name)
    monkeypatch.setattr(stickers.uuid, "uuid4", lambda: Mock(hex="0123456789ab"))
    with pytest.raises(ValueError):
        store.save_upload("happy", "new.png", PNG_BYTES + b"new")
    assert image.read_bytes() == PNG_BYTES


@pytest.mark.asyncio
async def test_llm_extract_sticker_tag_strips_marker_from_reply() -> None:
    text, tag = extract_sticker_tag("哼，才不是特意等你的！[EMO:tsundere]", ["tsundere", "happy"])
    assert text == "哼，才不是特意等你的！"
    assert tag == "tsundere"

    # Unpopulated category is stripped cleanly and ignored
    text2, tag2 = extract_sticker_tag("晚安啦【EMO:sleepy】", ["tsundere"])
    assert text2 == "晚安啦"
    assert tag2 is None

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "行吧行吧，就帮你这一次！[EMO:tsundere]"}]}}
                ]
            },
        )

    cfg = BridgeConfig(
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        gemini_api_key="AIza-test",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = CloudLLMClient(cfg, http_client=http_client)
        reply, sticker = await client.generate_reply_with_sticker(
            "帮我看看", sticker_categories=["tsundere"]
        )
    assert reply == "行吧行吧，就帮你这一次！"
    assert sticker == "tsundere"


class _StickerFakeLLM:
    def __init__(self, reply: str = "哼，真拿你没办法！", sticker: str | None = "tsundere") -> None:
        self.reply = reply
        self.sticker = sticker
        self.seen_categories: list[Sequence[str] | None] = []

    async def generate_reply(
        self, prompt: str, *, history: Sequence[ChatMessage] | None = None, persona: str | None = None
    ) -> str:
        self.seen_categories.append(None)
        return self.reply

    async def generate_reply_with_sticker(
        self,
        prompt: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        persona: str | None = None,
        sticker_categories: Sequence[str] | None = None,
    ) -> tuple[str, str | None]:
        self.seen_categories.append(sticker_categories)
        return self.reply, self.sticker


class _StickerFakeTTS:
    async def synthesize(self, text: str, *, text_lang: str | None = None) -> Path:
        raise AssertionError("TTS should not be called in text mode")

    def cleanup_file(self, path: Path) -> None:
        return


class _StickerFakeTransport:
    def __init__(self) -> None:
        self._state = SessionState(
            connected=True,
            authorized=True,
            account_id="10001",
            nickname="Bot",
            connection_id="c1",
            reason="ok",
        )
        self.sent_texts: list[str] = []
        self.sent_images: list[tuple[ChatType, str, Path, bool]] = []

    @property
    def session_state(self) -> SessionState:
        return self._state

    async def send_text(
        self, chat_type: ChatType, target_id: str, text: str, *, at_user_id: str | None = None
    ) -> dict[str, Any]:
        self.sent_texts.append(text)
        return {"status": "ok", "retcode": 0, "data": {"message_id": "m1"}}

    async def send_voice(
        self, chat_type: ChatType, target_id: str, audio_path: Path
    ) -> dict[str, Any]:
        return {"status": "ok", "retcode": 0}

    async def send_image(
        self, chat_type: ChatType, target_id: str, image_path: Path, *, as_sticker: bool = True
    ) -> dict[str, Any]:
        self.sent_images.append((chat_type, target_id, image_path, as_sticker))
        return {"status": "ok", "retcode": 0, "data": {"message_id": "img1"}}


@pytest.mark.asyncio
async def test_worker_skips_when_empty_and_sends_sticker_with_cooldown(tmp_path: Path) -> None:
    store = StickerStore(tmp_path / "stickers")
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
        stickers_dir=store.root_dir,
        sticker_enabled=True,
        sticker_prob=1.0,
        sticker_cooldown_sec=45.0,
    )
    settings = AccountSettingsStore(
        cfg.settings_file,
        default_sticker_enabled=True,
        default_sticker_prob=1.0,
    )
    settings.set_mode("10001", "text")
    llm = _StickerFakeLLM()
    transport = _StickerFakeTransport()
    stats = HealthStats()
    worker = BridgeWorker(
        cfg,
        settings,
        llm,
        _StickerFakeTTS(),
        transport,
        health_stats=stats,
        random_fn=lambda: 0.0,
        sticker_store=store,
    )

    task = CommandTask(
        request_id="r1",
        account_id="10001",
        connection_id="c1",
        chat_type="group",
        target_id="88888",
        sender_id="30003",
        message_id="m1",
        command="chat",
        argument="哈基米你好",
    )

    # 1. Empty store -> zero sticker prompt overhead, zero images sent
    await worker.process_one(task)
    assert len(transport.sent_texts) == 1
    assert len(transport.sent_images) == 0
    assert llm.seen_categories[-1] is None

    # 2. Upload 1 image -> sends text + sticker as QQ sticker (subType=1)
    store.save_upload("tsundere", "cat.png", PNG_BYTES)
    await worker.process_one(task)
    assert len(transport.sent_images) == 1
    assert transport.sent_images[0][0] == "group"
    assert transport.sent_images[0][3] is True
    assert llm.seen_categories[-1] == ["tsundere"]

    # 3. Immediate next message within 45s cooldown -> skips sticker cleanly
    await worker.process_one(task)
    assert len(transport.sent_images) == 1
    assert stats.snapshot()["sticker"] == 1
    assert stats.snapshot()["sources"]["group"] == 3


@pytest.mark.asyncio
async def test_admin_server_sticker_upload_settings_get_and_delete(tmp_path: Path) -> None:
    store = StickerStore(tmp_path / "stickers")
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
        stickers_dir=store.root_dir,
        admin_token="secret-token",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    transport = _StickerFakeTransport()
    worker = BridgeWorker(cfg, settings, _StickerFakeLLM(), _StickerFakeTTS(), transport, sticker_store=store)
    admin = AdminServer(cfg, settings, transport, worker, sticker_store=store)

    async with TestClient(TestServer(admin.app)) as client:
        # Unauthenticated settings change -> 401
        r0 = await client.post("/api/stickers/settings", json={"enabled": False, "prob": 0.4})
        assert r0.status == 401

        # Authenticated settings change -> 200 & persisted
        headers = {"Authorization": "Bearer secret-token"}
        r1 = await client.post(
            "/api/stickers/settings", json={"enabled": True, "prob": 0.4}, headers=headers
        )
        assert r1.status == 200
        body1 = await r1.json()
        assert body1["sticker_enabled"] is True
        assert body1["sticker_prob"] == pytest.approx(0.4)

        # Multipart upload
        form = aiohttp.FormData()
        form.add_field("category", "tsundere")
        form.add_field("file", PNG_BYTES, filename="demo.png", content_type="image/png")
        r2 = await client.post("/api/stickers/upload", data=form, headers=headers)
        assert r2.status == 200
        body2 = await r2.json()
        assert len(body2["uploaded"]) == 1
        fname = body2["uploaded"][0]["name"]

        # Preview GET
        r3 = await client.get(f"/api/stickers/tsundere/{fname}")
        assert r3.status == 401
        r3 = await client.get(f"/api/stickers/tsundere/{fname}", headers=headers)
        assert r3.status == 200
        assert await r3.read() == PNG_BYTES

        # Delete
        r4 = await client.delete(f"/api/stickers/tsundere/{fname}", headers=headers)
        assert r4.status == 200
        assert (await r4.json())["stickers"]["total"] == 0
