from __future__ import annotations

import asyncio
import base64
import socket
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import aiohttp
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
import pytest

from qq_voice_bridge import _admin_stickers as admin_stickers_module
from qq_voice_bridge import _vision_media
from qq_voice_bridge._bilibili import BilibiliResolver
from qq_voice_bridge._vision_media import (
    _CachedVisionImage,
    _DownloadedImage,
    _VisionDownloadCache,
    download_images_for_vision,
)
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.models import ImageAttachment, SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.stickers import (
    StickerStore,
    detect_image_extension,
    validate_image_payload,
)
from qq_voice_bridge.worker import BridgeWorker

AUTH = {"Authorization": "Bearer secret-token"}
BV = "BV1aB2cD3eF4"
VIEW = f"https://api.bilibili.com/x/web-interface/view?bvid={BV}"


# ---------------------------------------------------------------------------
# Image payload builders
# ---------------------------------------------------------------------------


def make_png(width: int = 1, height: int = 1) -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n"
        + (13).to_bytes(4, "big")
        + b"IHDR"
        + width.to_bytes(4, "big")
        + height.to_bytes(4, "big")
        + b"\x08\x02\x00\x00\x00"
        + b"\x00\x00\x00\x00"
    )


def make_jpeg() -> bytes:
    app0 = b"\xff\xe0" + (16).to_bytes(2, "big") + b"JFIF\x00" + b"\x00" * 9
    sos = b"\xff\xda" + (8).to_bytes(2, "big") + b"\x01\x01\x00\x00\x3f\x00"
    return b"\xff\xd8" + app0 + sos + b"\x12\x34\x56" + b"\xff\xd9"


def make_gif(header: bytes = b"GIF89a", width: int = 1, height: int = 1) -> bytes:
    return (
        header
        + width.to_bytes(2, "little")
        + height.to_bytes(2, "little")
        + b"\x00\x00\x00"
        + b";"
    )


def make_webp(fourcc: bytes = b"VP8 ") -> bytes:
    payload = fourcc + (4).to_bytes(4, "little") + b"\x00\x00\x00\x00"
    return b"RIFF" + (4 + len(payload)).to_bytes(4, "little") + b"WEBP" + payload


VALID_PNG = make_png()
VALID_JPEG = make_jpeg()
VALID_GIF = make_gif()
VALID_GIF87 = make_gif(b"GIF87a")
VALID_WEBP = make_webp()
VALID_WEBP_LOSSY = make_webp(b"VP8L")
VALID_WEBP_EXTENDED = make_webp(b"VP8X")

# Legacy header-only fixtures kept for compatibility with existing tests.
LEGACY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
LEGACY_GIF = b"GIF89a" + b"\x00" * 24

INVALID_PAYLOADS = [
    b"",
    b"not an image at all",
    # Truncated PNGs
    b"\x89PNG\r\n\x1a\n",
    b"\x89PNG\r\n\x1a\n" + b"\x00" * 10,
    b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR",
    # Corrupted PNG: zero dimensions / wrong IHDR length / garbage chunk
    make_png(width=0),
    make_png(height=0),
    b"\x89PNG\r\n\x1a\n" + (7).to_bytes(4, "big") + b"IHDR" + b"\x00" * 20,
    b"\x89PNG\r\n\x1a\n" + b"garbage-chunk-header-and-data" * 2,
    # Truncated / corrupted JPEG
    b"\xff\xd8",
    b"\xff\xd8\xff",
    b"\xff\xd8\xff\xe0",
    make_jpeg()[:-2],  # missing EOI
    b"\xff\xd8\xff\xe0" + b"garbage" * 5,
    b"\xff\xd8\x00" + b"\x00" * 32,
    # Truncated / corrupted GIF
    b"GIF89a",
    b"GIF89a\x01\x00",
    b"GIF89a" + b"\x00" * 6 + b"\x01",
    # Truncated / corrupted WEBP
    b"RIFF\x00\x00\x00\x00WEBP",
    b"RIFF" + (100).to_bytes(4, "little") + b"WEBP" + b"VP8 " + (4).to_bytes(4, "little"),
    b"RIFF" + (16).to_bytes(4, "little") + b"WEBP" + b"XXXX" + (4).to_bytes(4, "little"),
    b"RIFF" + (16).to_bytes(4, "little") + b"WEBP" + b"VP8 " + (99).to_bytes(4, "little"),
]


# ---------------------------------------------------------------------------
# Vision media mock network + cache fixture
# ---------------------------------------------------------------------------


class _MediaMock:
    def __init__(self) -> None:
        self.routes: dict[str, tuple[int, dict[str, str], list[bytes]]] = {}
        self.requests: list[str] = []
        self.dns: dict[str, list[str]] = {"img.example": ["93.184.216.34"]}
        self.gate: asyncio.Event | None = None
        self.active = 0
        self.max_active = 0

    def set_gate(self, gate: asyncio.Event | None) -> None:
        self.gate = gate


@pytest.fixture
async def mock_media(monkeypatch: pytest.MonkeyPatch):
    media = _MediaMock()

    async def getaddrinfo(host, port, **_kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))
            for ip in media.dns[host]
        ]

    @asynccontextmanager
    async def get(session, url, *, allow_redirects):
        assert allow_redirects is False
        raw = str(url)
        media.requests.append(raw)
        media.active += 1
        media.max_active = max(media.max_active, media.active)
        try:
            gate = media.gate
            if gate is not None:
                await gate.wait()
            status, headers, chunks = media.routes[raw]

            async def iter_chunked(_size):
                for chunk in chunks:
                    yield chunk

            yield SimpleNamespace(
                status=status,
                headers=headers,
                content=SimpleNamespace(iter_chunked=iter_chunked),
            )
        finally:
            media.active -= 1

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(aiohttp.ClientSession, "get", get)
    yield media


@pytest.fixture(autouse=True)
def reset_vision_cache():
    cache = _vision_media._MEDIA_CACHE
    original = (cache._ttl, cache._max_entries, cache._concurrency)
    cache.reset()
    yield cache
    cache._ttl, cache._max_entries, cache._concurrency = original
    cache.reset()


async def _wait_until(predicate, *, timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


# ---------------------------------------------------------------------------
# 1. Image payload integrity validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (VALID_PNG, ".png"),
        (VALID_JPEG, ".jpg"),
        (VALID_GIF, ".gif"),
        (VALID_GIF87, ".gif"),
        (VALID_WEBP, ".webp"),
        (VALID_WEBP_LOSSY, ".webp"),
        (VALID_WEBP_EXTENDED, ".webp"),
        (LEGACY_PNG, ".png"),
        (LEGACY_GIF, ".gif"),
        (bytearray(VALID_PNG), ".png"),
    ],
)
def test_validate_image_payload_accepts_valid_images(payload, expected) -> None:
    assert validate_image_payload(payload) == expected


@pytest.mark.parametrize("payload", INVALID_PAYLOADS)
def test_validate_image_payload_rejects_truncated_and_corrupt_images(payload) -> None:
    assert validate_image_payload(payload) is None


def test_validate_image_payload_handles_bad_types_and_preserves_detect_compatibility() -> None:
    assert validate_image_payload(None) is None
    assert validate_image_payload("not-bytes") is None  # type: ignore[arg-type]
    assert validate_image_payload(12345) is None  # type: ignore[arg-type]
    # detect_image_extension remains the lenient magic-byte compatibility helper.
    assert detect_image_extension(LEGACY_PNG) == ".png"
    assert detect_image_extension(LEGACY_GIF) == ".gif"
    assert detect_image_extension(VALID_JPEG) == ".jpg"
    assert detect_image_extension(VALID_WEBP) == ".webp"
    assert detect_image_extension(b"not-an-image") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", INVALID_PAYLOADS)
async def test_vision_download_rejects_invalid_image_payloads(mock_media, payload) -> None:
    url = "https://img.example/bad.png"
    mock_media.routes[url] = (200, {"Content-Type": "image/png"}, [payload])
    assert await download_images_for_vision([url]) == []
    assert mock_media.requests == [url]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "mime"),
    [
        (VALID_PNG, "image/png"),
        (VALID_JPEG, "image/jpeg"),
        (VALID_GIF, "image/gif"),
        (VALID_WEBP, "image/webp"),
        (LEGACY_PNG, "image/png"),
    ],
)
async def test_vision_download_accepts_valid_image_payloads(mock_media, payload, mime) -> None:
    url = "https://img.example/ok.img"
    mock_media.routes[url] = (200, {"Content-Type": mime}, [payload])
    results = await download_images_for_vision([url])
    assert len(results) == 1
    assert results[0].mime_type == mime
    assert base64.b64decode(results[0].data_b64) == payload


@pytest.mark.parametrize("payload", INVALID_PAYLOADS)
def test_sticker_upload_rejects_invalid_image_payloads(tmp_path: Path, payload) -> None:
    store = StickerStore(tmp_path / "stickers")
    if not payload:
        with pytest.raises(ValueError, match="为空"):
            store.save_upload("happy", "broken.png", payload)
    else:
        with pytest.raises(ValueError, match="不是有效的图片"):
            store.save_upload("happy", "broken.png", payload)
    assert store.summary()["total"] == 0


@pytest.mark.parametrize(
    ("payload", "ext"),
    [
        (VALID_PNG, ".png"),
        (VALID_JPEG, ".jpg"),
        (VALID_GIF, ".gif"),
        (VALID_WEBP, ".webp"),
        (LEGACY_PNG, ".png"),
    ],
)
def test_sticker_upload_accepts_valid_image_payloads(tmp_path: Path, payload, ext) -> None:
    store = StickerStore(tmp_path / "stickers")
    uploaded = store.save_upload("happy", f"image{ext}", payload)
    assert str(uploaded["name"]).endswith(ext)
    saved = store.resolve_file("happy", str(uploaded["name"]))
    assert saved is not None and saved.read_bytes() == payload


# ---------------------------------------------------------------------------
# 2. Per-session vision download deduplication and isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vision_download_single_flight_and_short_ttl_dedup(mock_media, reset_vision_cache) -> None:
    url = "https://img.example/dedup.png"
    mock_media.routes[url] = (200, {"Content-Type": "image/png"}, [VALID_PNG])
    gate = asyncio.Event()
    mock_media.set_gate(gate)
    scope = "10001:group:88"

    tasks = [
        asyncio.create_task(download_images_for_vision([url], scope_key=scope))
        for _ in range(3)
    ]
    await _wait_until(lambda: len(mock_media.requests) == 1)
    await asyncio.sleep(0.02)
    assert mock_media.requests == [url]  # concurrent duplicates share one fetch
    gate.set()
    results = await asyncio.wait_for(asyncio.gather(*tasks), 2)
    assert all(len(result) == 1 for result in results)
    assert len({result[0].data_b64 for result in results}) == 1

    # Repeat within TTL hits the cache without another HTTP request.
    mock_media.set_gate(None)
    cached = await download_images_for_vision([url], scope_key=scope)
    assert len(cached) == 1 and cached[0] == results[0][0]
    assert mock_media.requests == [url]


@pytest.mark.asyncio
async def test_vision_download_cache_expires_after_short_ttl(
    mock_media, reset_vision_cache
) -> None:
    reset_vision_cache._ttl = 0.05
    reset_vision_cache.reset()
    url = "https://img.example/ttl.png"
    mock_media.routes[url] = (200, {"Content-Type": "image/png"}, [VALID_PNG])
    scope = "10001:group:88"
    assert len(await download_images_for_vision([url], scope_key=scope)) == 1
    assert len(await download_images_for_vision([url], scope_key=scope)) == 1
    assert mock_media.requests == [url]
    await asyncio.sleep(0.08)
    assert len(await download_images_for_vision([url], scope_key=scope)) == 1
    assert mock_media.requests == [url, url]


@pytest.mark.asyncio
async def test_vision_download_cache_is_strictly_isolated_per_scope(mock_media) -> None:
    url = "https://img.example/shared.png"
    png_a = make_png(width=1)
    png_b = make_png(width=2)
    png_c = make_png(width=3)
    mock_media.routes[url] = (200, {"Content-Type": "image/png"}, [png_a])

    first = await download_images_for_vision([url], scope_key="10001:group:88")
    assert first and base64.b64decode(first[0].data_b64) == png_a
    assert mock_media.requests == [url]

    # Different account and different chat must not reuse scope 1's cache entry.
    mock_media.routes[url] = (200, {"Content-Type": "image/png"}, [png_b])
    other_account = await download_images_for_vision([url], scope_key="10002:group:88")
    assert other_account and base64.b64decode(other_account[0].data_b64) == png_b
    other_chat = await download_images_for_vision([url], scope_key="10001:group:99")
    assert other_chat and base64.b64decode(other_chat[0].data_b64) == png_b
    assert mock_media.requests == [url, url, url]

    # Each scope keeps its own copy and never sees another scope's payload.
    mock_media.routes[url] = (200, {"Content-Type": "image/png"}, [png_c])
    again_a = await download_images_for_vision([url], scope_key="10001:group:88")
    again_b = await download_images_for_vision([url], scope_key="10002:group:88")
    assert again_a and base64.b64decode(again_a[0].data_b64) == png_a
    assert again_b and base64.b64decode(again_b[0].data_b64) == png_b
    assert mock_media.requests == [url, url, url]


@pytest.mark.asyncio
async def test_vision_download_without_scope_does_not_cache(mock_media) -> None:
    url = "https://img.example/unscoped.png"
    mock_media.routes[url] = (200, {"Content-Type": "image/png"}, [VALID_PNG])
    assert len(await download_images_for_vision([url])) == 1
    assert len(await download_images_for_vision([url])) == 1
    assert mock_media.requests == [url, url]


def test_vision_download_cache_is_bounded_and_ttl_aware() -> None:
    cache = _VisionDownloadCache(ttl_sec=10.0, max_entries=2, concurrency=1)

    def entry(scope: str, expires: float) -> _CachedVisionImage:
        attachment = ImageAttachment("image/png", "")
        result = _DownloadedImage(attachment, "https://img.example/a.png", ("https://img.example/a.png",), 1)
        return _CachedVisionImage(scope, "https://img.example/a.png", result, expires)

    key = lambda scope: (scope, "https://img.example/a.png")  # noqa: E731
    cache.put(key("a"), entry("a", 100.0))
    cache.put(key("b"), entry("b", 100.0))
    cache.put(key("c"), entry("c", 100.0))
    assert cache.get(key("a"), 1.0) is None  # evicted by LRU bound
    assert cache.get(key("b"), 1.0) is not None
    assert cache.get(key("c"), 1.0) is not None
    assert cache.get(key("b"), 101.0) is None  # expired


@pytest.mark.asyncio
async def test_vision_cache_hit_still_enforces_validator_allowlist_and_max_bytes(
    mock_media,
) -> None:
    url = "https://img.example/a.png"
    mock_media.routes[url] = (200, {"Content-Type": "image/png"}, [VALID_PNG])
    scope = "10001:group:88"
    assert len(await download_images_for_vision([url], scope_key=scope)) == 1
    assert mock_media.requests == [url]

    # Cached entry larger than the caller's max_bytes is rejected without refetch.
    assert await download_images_for_vision([url], scope_key=scope, max_bytes=10) == []
    # Cached entry rejected by the caller's url_validator is rejected without refetch.
    seen: list[str] = []

    def reject(candidate: str) -> bool:
        seen.append(candidate)
        return False

    assert await download_images_for_vision([url], scope_key=scope, url_validator=reject) == []
    assert seen == [url]
    # Cached entry outside the caller's allowlist is rejected without refetch.
    assert await download_images_for_vision(
        [url], scope_key=scope, allowed_hosts={"other.example"}
    ) == []
    # A permissive validator still gets the cached copy without any HTTP traffic.
    accepted = await download_images_for_vision(
        [url], scope_key=scope, url_validator=lambda candidate: candidate == url
    )
    assert len(accepted) == 1
    assert mock_media.requests == [url]


@pytest.mark.asyncio
async def test_vision_download_semaphore_bounds_concurrency(mock_media, reset_vision_cache) -> None:
    reset_vision_cache._concurrency = 2
    reset_vision_cache.reset()
    gate = asyncio.Event()
    mock_media.set_gate(gate)
    urls = [f"https://img.example/{index}.png" for index in range(4)]
    for url in urls:
        mock_media.routes[url] = (200, {"Content-Type": "image/png"}, [VALID_PNG])

    tasks = [asyncio.create_task(download_images_for_vision([url])) for url in urls]
    await _wait_until(lambda: mock_media.active == 2)
    await asyncio.sleep(0.02)
    assert mock_media.max_active == 2
    gate.set()
    results = await asyncio.wait_for(asyncio.gather(*tasks), 2)
    assert all(len(result) == 1 for result in results)
    assert len(mock_media.requests) == 4
    assert mock_media.max_active == 2


# ---------------------------------------------------------------------------
# 3. Sticker upload concurrency hardening
# ---------------------------------------------------------------------------


class _DummyTransport:
    def __init__(self) -> None:
        self._state = SessionState(
            connected=True,
            authorized=True,
            account_id="10001",
            nickname="Bot",
            connection_id="c1",
            reason="ok",
        )

    @property
    def session_state(self) -> SessionState:
        return self._state

    async def send_text(self, chat_type, target_id, text) -> dict[str, Any]:
        return {"status": "ok", "retcode": 0}

    async def send_voice(self, chat_type, target_id, audio_path) -> dict[str, Any]:
        return {"status": "ok", "retcode": 0}


class _DummyLLM:
    async def generate_reply(self, prompt: str) -> str:
        return "ok"


class _DummyTTS:
    async def synthesize(self, text: str) -> Path:
        raise RuntimeError("unused")

    def cleanup_file(self, path: Path) -> None:
        return


def _make_admin(tmp_path: Path) -> tuple[AdminServer, StickerStore]:
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
        stickers_dir=tmp_path / "stickers",
        tts_emotion_refs_file=tmp_path / "voice_refs.json",
        admin_token="secret-token",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    transport = _DummyTransport()
    store = StickerStore(cfg.stickers_dir)
    worker = BridgeWorker(cfg, settings, _DummyLLM(), _DummyTTS(), transport, sticker_store=store)
    admin = AdminServer(cfg, settings, transport, worker, sticker_store=store)
    return admin, store


def _upload_form(payload: bytes) -> FormData:
    form = FormData()
    form.add_field("category", "happy")
    form.add_field("file", payload, filename="upload.png", content_type="image/png")
    return form


@pytest.mark.asyncio
async def test_admin_sticker_upload_rejects_corrupt_payload(tmp_path: Path) -> None:
    admin, store = _make_admin(tmp_path)
    async with TestClient(TestServer(admin.app)) as client:
        response = await client.post(
            "/api/stickers/upload", data=_upload_form(make_png(width=0)), headers=AUTH
        )
        assert response.status == 400
        body = await response.json()
        assert body["uploaded"] == []
        assert body["errors"]
        ok = await client.post(
            "/api/stickers/upload", data=_upload_form(VALID_PNG), headers=AUTH
        )
        assert ok.status == 200
        assert len((await ok.json())["uploaded"]) == 1
    assert store.summary()["total"] == 1


@pytest.mark.asyncio
async def test_sticker_upload_semaphore_spans_disk_save_without_blocking_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    admin, _ = _make_admin(tmp_path)
    monkeypatch.setattr(admin_stickers_module, "_MAX_CONCURRENT_UPLOADS", 2)
    release = threading.Event()
    both_saving = threading.Event()
    lock = threading.Lock()
    state = {"active": 0}
    original_save = admin._save_sticker_upload

    def blocking_save(category, pending_files):
        with lock:
            state["active"] += 1
            slot = state["active"]
            if slot == 2:
                both_saving.set()
        if slot <= 2:
            release.wait(5)
        return original_save(category, pending_files)

    monkeypatch.setattr(admin, "_save_sticker_upload", blocking_save)

    async with TestClient(TestServer(admin.app)) as client:
        pending = [
            asyncio.create_task(
                client.post("/api/stickers/upload", data=_upload_form(VALID_PNG), headers=AUTH)
            )
            for _ in range(2)
        ]
        try:
            assert await asyncio.to_thread(both_saving.wait, 5)
            # Both combined upload slots are held by in-flight disk saves.
            rejected = await asyncio.wait_for(
                client.post("/api/stickers/upload", data=_upload_form(VALID_PNG), headers=AUTH),
                timeout=2,
            )
            assert rejected.status == 429
            # The event loop still serves unrelated requests while saves block threads.
            status = await asyncio.wait_for(client.get("/api/status", headers=AUTH), timeout=2)
            assert status.status == 200
            ticks = 0

            async def ticker() -> None:
                nonlocal ticks
                for _ in range(5):
                    ticks += 1
                    await asyncio.sleep(0)

            await asyncio.wait_for(ticker(), timeout=2)
            assert ticks == 5
        finally:
            release.set()
            completed = await asyncio.wait_for(asyncio.gather(*pending), timeout=5)
        assert [response.status for response in completed] == [200, 200]
        # The gate is released once the disk saves finish.
        ok = await client.post(
            "/api/stickers/upload", data=_upload_form(VALID_PNG), headers=AUTH
        )
        assert ok.status == 200


# ---------------------------------------------------------------------------
# 4. Bilibili single-flight dedup + scope isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bilibili_concurrent_same_scope_lookups_coalesce() -> None:
    release = asyncio.Event()
    started = asyncio.Event()
    calls: list[str] = []

    async def get(url: str) -> dict:
        calls.append(url)
        started.set()
        await release.wait()
        return {"code": 0, "data": {"title": "视频"}}

    resolver = BilibiliResolver(http_get=get)
    scope = "10001:group:88"
    first_task = asyncio.create_task(resolver.resolve_from_texts(BV, scope_key=scope))
    await asyncio.wait_for(started.wait(), 1)
    second_task = asyncio.create_task(resolver.resolve_from_texts(BV, scope_key=scope))
    await asyncio.sleep(0.02)
    assert calls == [VIEW]  # second lookup coalesced onto the in-flight fetch
    release.set()
    first, second = await asyncio.wait_for(asyncio.gather(first_task, second_task), 2)
    assert first is not None and second is not None
    assert first is second
    assert calls == [VIEW]


@pytest.mark.asyncio
async def test_bilibili_lookup_single_flight_isolated_across_scopes() -> None:
    release = asyncio.Event()
    both_started = asyncio.Event()
    calls: list[str] = []

    async def get(url: str) -> dict:
        calls.append(url)
        if len(calls) >= 2:
            both_started.set()
        await release.wait()
        return {"code": 0, "data": {"title": "视频"}}

    resolver = BilibiliResolver(http_get=get)
    first_task = asyncio.create_task(
        resolver.resolve_from_texts(BV, scope_key="10001:group:88")
    )
    await _wait_until(lambda: len(calls) == 1)
    second_task = asyncio.create_task(
        resolver.resolve_from_texts(BV, scope_key="10002:group:88")
    )
    await asyncio.wait_for(both_started.wait(), 1)
    assert calls == [VIEW, VIEW]  # different scopes never share an in-flight lookup
    release.set()
    first, second = await asyncio.wait_for(asyncio.gather(first_task, second_task), 2)
    assert first is not None and second is not None
    assert first is not second
    assert calls.count(VIEW) == 2


@pytest.mark.asyncio
async def test_bilibili_different_keys_in_same_scope_keep_cooldown_guard() -> None:
    release = asyncio.Event()
    started = asyncio.Event()
    calls: list[str] = []

    async def get(url: str) -> dict:
        calls.append(url)
        started.set()
        await release.wait()
        return {"code": 0, "data": {"title": "视频"}}

    resolver = BilibiliResolver(http_get=get, clock=lambda: 0.0)
    scope = "10001:group:88"
    first_task = asyncio.create_task(resolver.resolve_from_texts(BV, scope_key=scope))
    await asyncio.wait_for(started.wait(), 1)
    assert await resolver.resolve_from_texts("BV0123456789", scope_key=scope) is None
    release.set()
    first = await asyncio.wait_for(first_task, 2)
    assert first is not None
    assert calls == [VIEW]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        "not-a-dict",
        {"code": 0, "data": "bad"},
        {"code": 0, "data": []},
        {"code": -101},
        {"code": "0", "data": {}},
    ],
)
async def test_bilibili_malformed_or_timed_out_responses_return_none(payload) -> None:
    async def get(url: str):
        if payload is None:
            await asyncio.Event().wait()
        return payload

    resolver = BilibiliResolver(http_get=get, timeout_sec=0.05)
    assert await resolver.resolve_from_texts(BV, scope_key="10001:group:88") is None


@pytest.mark.asyncio
async def test_bilibili_timeout_returns_none_for_concurrent_waiters() -> None:
    calls: list[str] = []

    async def get(url: str):
        calls.append(url)
        await asyncio.Event().wait()

    resolver = BilibiliResolver(http_get=get, timeout_sec=0.05)
    scope = "10001:group:88"
    results = await asyncio.wait_for(
        asyncio.gather(
            resolver.resolve_from_texts(BV, scope_key=scope),
            resolver.resolve_from_texts(BV, scope_key=scope),
        ),
        2,
    )
    assert results == [None, None]
    assert calls == [VIEW]
