from __future__ import annotations

import asyncio
import base64
import socket
from contextlib import asynccontextmanager
from types import SimpleNamespace

import aiohttp
import pytest
from yarl import URL

from qq_voice_bridge.llm_client import download_images_for_vision
from qq_voice_bridge.models import ImageAttachment


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.fixture
async def mock_media(monkeypatch: pytest.MonkeyPatch):
    dns = {"img.example": ["93.184.216.34"], "mixed.example": ["93.184.216.34", "10.0.0.1"]}
    routes = {}
    lookups = []
    requests = []

    async def getaddrinfo(host, port, **_kwargs):
        lookups.append(host)
        return [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))
            for ip in dns[host]
        ]

    @asynccontextmanager
    async def get(session, url, *, allow_redirects):
        assert allow_redirects is False
        url = URL(url)
        requests.append(str(url))
        if url.raw_host in dns:
            resolved = await session.connector._resolver.resolve(url.raw_host, url.port)
            assert [entry["host"] for entry in resolved] == dns[url.raw_host]
        status, headers, chunks = routes[str(url)]

        async def iter_chunked(_size):
            for chunk in chunks:
                yield chunk

        yield SimpleNamespace(
            status=status, headers=headers, content=SimpleNamespace(iter_chunked=iter_chunked),
        )

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(aiohttp.ClientSession, "get", get)
    return routes, requests, lookups


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [
    "http://127.0.0.1/a.png",
    "http://10.0.0.1/a.png",
    "http://169.254.169.254/a.png",
    "http://[::1]/a.png",
    "http://[::ffff:127.0.0.1]/a.png",
    "http://224.0.0.1/a.png",
    "http://0.0.0.0/a.png",
    "https://mixed.example/a.png",
    "https://user:password@img.example/a.png",
    "https://@img.example/a.png",
    "https:///a.png",
    "file:///a.png",
])
async def test_vision_rejects_unsafe_targets_before_http(mock_media, url):
    _, requests, _ = mock_media
    assert await download_images_for_vision([url]) == []
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ["http://127.0.0.1/a.png", "//mixed.example/a.png"])
async def test_vision_validates_every_redirect_target(mock_media, location):
    routes, requests, _ = mock_media
    initial = "https://img.example/redirect"
    routes[initial] = (302, {"Location": location}, [])
    assert await download_images_for_vision([initial]) == []
    assert requests == [initial]


@pytest.mark.asyncio
async def test_vision_downloads_public_image_with_pinned_dns_and_stream_limits(mock_media):
    routes, requests, lookups = mock_media
    prefix = "https://img.example/"
    routes.update({
        prefix + "big": (200, {"Content-Type": "image/png"}, [PNG, b"x" * 512]),
        prefix + "wrong-type": (200, {"Content-Type": "text/plain"}, [PNG]),
        prefix + "wrong-header": (200, {"Content-Type": "image/png"}, [b"not an image"]),
        prefix + "redirect": (301, {"Location": "/ok"}, []),
        prefix + "ok": (200, {"Content-Type": "image/png"}, [PNG]),
    })
    assert await download_images_for_vision(
        [prefix + name for name in ("big", "wrong-type", "wrong-header", "redirect")],
        max_bytes=512,
    ) == [ImageAttachment("image/png", base64.b64encode(PNG).decode("ascii"))]
    assert len(requests) == 5
    assert lookups == ["img.example"] * len(requests)


@pytest.mark.asyncio
async def test_vision_stops_after_three_redirects(mock_media):
    routes, requests, _ = mock_media
    prefix = "https://img.example/"
    for step in range(4):
        routes[prefix + str(step)] = (307, {"Location": str(step + 1)}, [])
    routes[prefix + "4"] = (200, {"Content-Type": "image/png"}, [PNG])
    assert await download_images_for_vision([prefix + "0"]) == []
    assert requests == [prefix + str(step) for step in range(4)]


@pytest.mark.asyncio
async def test_vision_applies_optional_allowlist_on_redirect(mock_media):
    routes, requests, lookups = mock_media
    initial = "https://img.example/redirect"
    routes[initial] = (308, {"Location": "https://other.example/a.png"}, [])
    assert await download_images_for_vision([initial], allowed_hosts={"IMG.EXAMPLE"}) == []
    assert requests == [initial]
    assert lookups == ["img.example"]
