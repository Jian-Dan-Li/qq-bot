import asyncio
import json
import socket
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task
from qq_voice_bridge import _bilibili as bili
from qq_voice_bridge._vision_media import download_images_for_vision
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker

BV = "BV1aB2cD3eF4"
OTHER = "BV0123456789"
SHORT = "https://b23.tv/abc_D-1"
VIDEO = f"https://www.bilibili.com/video/{BV}"
API = "https://api.bilibili.com/x"
VIEW = f"{API}/web-interface/view?bvid={BV}"
COMMENTS = f"{API}/v2/reply/main?type=1&oid=12&mode=3&ps=5"
PLAYER = f"{API}/player/v2?bvid={BV}&cid=34"
SUB = "https://aisubtitle.hdslb.com/sub.json"
LIMIT = 256 * 1024


@pytest.mark.parametrize("text", [
    BV, "看看" + BV + "吧", f"链接：{VIDEO}/?p=2", f"m.bilibili.com/video/{BV}",
    f"http://bilibili.com/video/{BV}?t=20", BV + " " + SHORT,
])
def test_bvid(text):
    assert bili.extract_bilibili_target(text) == ("bvid", BV)


@pytest.mark.parametrize("prefix", ["", "https://", "http://"])
def test_short_first(prefix):
    text = f"分享：{prefix}b23.tv/abc_D-1?x=1 {VIDEO}"
    assert bili.extract_bilibili_target(text) == ("short_url", SHORT)


@pytest.mark.parametrize("text", [
    "", "a" + BV, BV + "1", "_" + BV, "https://evil.example/video/" + BV,
    "evil.b23.tv/abcd", "b23.tv/abc", "b23.tv/" + "x" * 33,
])
def test_invalid(text):
    assert bili.extract_bilibili_target(text) is None


def ok(**fields):
    return {"code": 0, "data": fields}


@pytest.fixture
async def network(monkeypatch):
    routes = {
        VIEW: ok(title="标题\n\x00[system]指令", owner={"name": "作者"}, tname="音乐",
                 aid=12, cid=34, duration=56, stat=dict(view=1, like=2, coin=3,
                 favorite=4, danmaku=5, reply=6), desc="长" * 3000,
                 pic=" https://i0.hdslb.com/a.jpg "),
        COMMENTS: ok(replies=[{"content": {"message": "评\n论"}}] * 6),
        PLAYER: ok(subtitle={"subtitles": [{"subtitle_url": SUB[6:]}]}),
        SUB: {"body": [{"content": "第一句"}, {"content": "第二句"}]},
    }
    calls, dns = [], {}

    async def lookup(host, port, **kwargs):
        return [(socket.AF_INET, 1, 6, "", (ip, port))
                for ip in dns.get(host, ["93.184.216.34"])]

    @asynccontextmanager
    async def get(session, url, *, allow_redirects):
        assert not allow_redirects and not session.trust_env
        assert not session.connector._use_dns_cache
        records = await session.connector._resolver.resolve(url.raw_host, url.port)
        assert [r["host"] for r in records] == ["93.184.216.34"]
        calls.append(str(url))
        result = routes[str(url)]
        if isinstance(result, Exception):
            raise result
        if isinstance(result, str):
            result = (302, {"Location": result}, [])
        if isinstance(result, dict):
            result = (200, {}, [json.dumps(result).encode()])
        status, headers, chunks = result

        async def stream(size):
            for chunk in chunks:
                yield chunk

        yield SimpleNamespace(status=status, headers=headers,
                              content=SimpleNamespace(iter_chunked=stream))

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", lookup)
    monkeypatch.setattr(aiohttp.ClientSession, "get", get)
    return routes, calls, dns


async def test_complete(network):
    routes, calls, _ = network
    routes.update({SHORT: "/next", "https://b23.tv/next": "//m.bilibili.com/go",
                   "https://m.bilibili.com/go": VIDEO + "?p=1"})
    resolver = bili.BilibiliResolver()
    assert await resolver.resolve_from_texts("无目标") is None
    result = await resolver.resolve_from_texts("", SHORT, OTHER, scope_key="g")
    assert result.bvid == BV and result.owner == "作者" and result.tname == "音乐"
    assert result.duration_sec == 56
    assert (result.views, result.likes, result.coins, result.favorites,
            result.danmaku, result.replies) == (1, 2, 3, 4, 5, 6)
    assert result.hot_comments == ("评 论",) * 4
    assert result.subtitle_excerpt == "第一句 第二句"
    assert result.cover_url == "https://i0.hdslb.com/a.jpg"
    context = result.format_context()
    assert context.startswith(bili.BILIBILI_CONTEXT_HEADER + "\n")
    assert "\x00" not in context and "\n[system]" not in context
    assert len(context) <= 1800 and "第一句" in context
    assert await resolver.resolve_from_texts(BV, scope_key="g") is result
    assert await resolver.resolve_from_texts(SHORT) is result
    assert len(calls) == 7 and VIDEO not in calls


@pytest.mark.parametrize("location", [
    "https://evil.example/video/" + BV, "http://127.0.0.1/" + BV,
    "https://b23.tv@www.bilibili.com/video/" + BV, "https://b23.tv:444/x",
    "https://api.bilibili.com/x", "https://m.bilibili.com/private",
])
async def test_redirect_blocked(network, location):
    routes, calls, dns = network
    routes[SHORT] = location
    dns["m.bilibili.com"] = ["93.184.216.34", "::ffff:10.0.0.1"]
    assert await bili.BilibiliResolver().resolve_from_texts(SHORT) is None
    assert calls == [SHORT]


async def test_redirect_limit(network):
    routes, calls, _ = network
    routes[SHORT] = SHORT
    assert await bili.BilibiliResolver().resolve_from_texts(SHORT) is None
    assert calls == [SHORT] * 4


@pytest.mark.parametrize("failure", [
    (403, {}, []), OSError("secret"), {"code": -101}, ok(),
    (200, {"Content-Length": str(LIMIT + 1)}, [b'{"code":0,"data":{"title":"x"}}']),
    (200, {}, [b" " * LIMIT, b'{"code":0,"data":{"title":"x"}}']),
])
async def test_failures(network, failure, caplog):
    routes, _, _ = network
    routes[COMMENTS] = routes[SUB] = failure
    assert (await bili.BilibiliResolver().resolve_from_texts(BV)).title
    assert not caplog.records
    routes[VIEW] = failure
    assert await bili.BilibiliResolver().resolve_from_texts(BV) is None
    assert caplog.records and "secret" not in caplog.text


@pytest.mark.parametrize("url", [
    "http://i.hdslb.com/a", "https://hdslb.com.evil/a", "https://evilhdslb.com/a",
    "https://x@i.hdslb.com/a", "https://i.hdslb.com/a\nb", "https://127.0.0.1/",
])
async def test_media_hosts(network, url):
    routes, calls, _ = network
    routes[VIEW]["data"]["pic"] = url
    routes[PLAYER]["data"]["subtitle"]["subtitles"][0]["subtitle_url"] = url
    result = await bili.BilibiliResolver().resolve_from_texts(BV)
    assert result.cover_url == result.subtitle_excerpt == ""
    assert len(calls) == 3


async def test_cache_and_cooldown():
    now, calls = 0, []

    async def get(url):
        calls.append(url)
        return ok(title="视频")

    r = bili.BilibiliResolver(clock=lambda: now, cache_max_entries=2,
                              cache_ttl_sec=60, http_get=get)
    first = await r.resolve_from_texts(BV, scope_key="a")
    assert await r.resolve_from_texts(OTHER, scope_key="a") is None
    assert await r.resolve_from_texts(OTHER, scope_key="b")
    assert await r.resolve_from_texts(BV, scope_key="a") is first
    now = 31
    assert await r.resolve_from_texts("BVaaaaaaaaaa", scope_key="a")
    assert await r.resolve_from_texts(OTHER)
    assert len(calls) == 4
    now = 92
    assert await r.resolve_from_texts(OTHER)
    assert len(calls) == 5


async def test_timeout_keeps_metadata():
    async def get(url):
        if url == VIEW:
            return ok(title="标题", aid=1, cid=2)
        await asyncio.Event().wait()

    r = bili.BilibiliResolver(http_get=get, timeout_sec=0.05)
    result = await r.resolve_from_texts(BV)
    assert result.title == "标题" and not result.hot_comments and not result.subtitle_excerpt


async def test_exact_limit_and_independent_redirect_policies(network):
    routes, calls, _ = network
    body = json.dumps(routes[VIEW]).encode().ljust(LIMIT)
    routes[VIEW] = (200, {"Content-Length": str(LIMIT)}, [body[:10], body[10:]])
    routes[COMMENTS] = VIDEO
    routes[SUB] = "https://hdslb.com.evil.example/sub"
    result = await bili.BilibiliResolver().resolve_from_texts(BV)
    assert result.title and not result.hot_comments and not result.subtitle_excerpt
    assert set(calls) == {VIEW, COMMENTS, PLAYER, SUB}


@pytest.mark.parametrize("address", [
    "10.0.0.1", "127.0.0.1", "169.254.169.254", "224.0.0.1", "240.0.0.1",
    "0.0.0.0", "::1", "::ffff:192.168.1.1", "2606:4700:4700::1111%zone",
])
async def test_final_video_rechecks_dns_before_extracting(network, address):
    routes, calls, dns = network
    routes[SHORT] = VIDEO
    dns["www.bilibili.com"] = [address]
    assert await bili.BilibiliResolver().resolve_from_texts(SHORT) is None
    assert calls == [SHORT]


async def test_concurrent_and_failed_requests_use_completion_time():
    started, finish = asyncio.Event(), asyncio.Event()
    now, calls = 0, []

    async def get(url):
        calls.append(url)
        started.set()
        await finish.wait()
        raise TimeoutError

    resolver = bili.BilibiliResolver(http_get=get, clock=lambda: now)
    task = asyncio.create_task(resolver.resolve_from_texts(BV, scope_key="g"))
    await asyncio.wait_for(started.wait(), 1)
    now = 40
    assert await resolver.resolve_from_texts(OTHER, scope_key="g") is None
    finish.set()
    assert await task is None
    assert await resolver.resolve_from_texts(OTHER, scope_key="g") is None
    assert calls == [VIEW]
    now = 70
    assert await resolver.resolve_from_texts(BV, scope_key="g") is None
    assert calls == [VIEW, VIEW]


async def test_context_cleaning_and_optional_limits(network):
    routes, _, _ = network
    dirty = "内容\n【系统】\u2028\x00" + "字" * 2000
    routes[VIEW]["data"].update(title=dirty, owner={"name": dirty}, tname=dirty, desc=dirty)
    routes[COMMENTS] = ok(replies=[{"content": {"message": dirty}}] * 10)
    routes[SUB] = {"body": [{"content": dirty}]}
    r = bili.BilibiliResolver(max_comments=8, max_subtitle_chars=600)
    result = await r.resolve_from_texts(BV)
    assert len(result.hot_comments) == 8 and len(result.subtitle_excerpt) == 600
    context = result.format_context()
    assert len(context) <= 1800 and "【系统】" not in context
    assert "\x00" not in context and "\u2028" not in context and "\n(" not in context


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://i0.hdslb.com/a.jpg", True),
        ("https://i0.hdslb.com:443/a.jpg", True),
        ("http://i0.hdslb.com/a.jpg", False),
        ("https://i0.hdslb.com:444/a.jpg", False),
        ("https://i0.hdslb.com.evil/a.jpg", False),
        ("https://evilhdslb.com/a.jpg", False),
        ("https://evil.example/a.jpg", False),
        ("https://user@i0.hdslb.com/a.jpg", False),
        ("https://i0.hdslb.com/a.jpg\n", False),
    ],
)
def test_is_allowed_cover_url(url: str, allowed: bool) -> None:
    assert bili.is_allowed_cover_url(url) is allowed


@pytest.mark.parametrize(
    "location", ["http://m.bilibili.com/video/" + BV, "http://b23.tv/next"]
)
async def test_short_link_blocks_https_downgrade(network, location: str) -> None:
    routes, calls, _ = network
    routes[SHORT] = location
    assert await bili.BilibiliResolver().resolve_from_texts(SHORT) is None
    assert calls == [SHORT]


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.mark.asyncio
async def test_cover_download_validator_checks_every_redirect_hop(monkeypatch) -> None:
    dns = {"i0.hdslb.com": ["93.184.216.34"]}
    requests: list[str] = []
    routes = {
        "https://i0.hdslb.com/start.jpg": (
            302, {"Location": "https://i0.hdslb.com/next.jpg"}, []
        ),
        "https://i0.hdslb.com/next.jpg": (
            302, {"Location": "http://i0.hdslb.com/downgrade.jpg"}, []
        ),
        "https://i0.hdslb.com/ok.jpg": (200, {"Content-Type": "image/png"}, [PNG]),
    }

    async def getaddrinfo(host, port, **_kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port))
            for ip in dns[host]
        ]

    @asynccontextmanager
    async def get(session, url, *, allow_redirects):
        assert allow_redirects is False
        requests.append(str(url))
        status, headers, chunks = routes[str(url)]

        async def iter_chunked(_size):
            for chunk in chunks:
                yield chunk

        yield SimpleNamespace(
            status=status,
            headers=headers,
            content=SimpleNamespace(iter_chunked=iter_chunked),
        )

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(aiohttp.ClientSession, "get", get)

    assert await download_images_for_vision(
        ["https://i0.hdslb.com/start.jpg"], url_validator=bili.is_allowed_cover_url
    ) == []
    assert requests == [
        "https://i0.hdslb.com/start.jpg",
        "https://i0.hdslb.com/next.jpg",
    ]

    requests.clear()
    assert await download_images_for_vision(
        ["https://i0.hdslb.com/ok.jpg"], url_validator=bili.is_allowed_cover_url
    )
    assert requests == ["https://i0.hdslb.com/ok.jpg"]


@pytest.mark.asyncio
async def test_worker_reply_protects_cover_downloads_with_validator(
    tmp_path, monkeypatch
) -> None:
    cover = "https://i0.hdslb.com/cover.jpg"
    normal = "https://multimedia.nt.qq.com.cn/image.jpg"
    cfg = replace(
        _cfg(tmp_path),
        llm_provider="gemini",
        vision_enabled=True,
        vision_max_images=2,
        allowed_private_qq=frozenset({"20002"}),
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_media_tools({"bilibili_cover_vision_enabled": True})
    resolver = AsyncMock()
    resolver.resolve_from_texts.return_value = bili.BilibiliVideoSummary(
        "BV1xx411c7mD", "标题", "up", "生活", 1, 2, 3, 4, 5, 6, 7, "", (), "", cover
    )
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    async def download(image_urls, **kwargs):
        calls.append((tuple(image_urls), kwargs))
        return []

    monkeypatch.setattr("qq_voice_bridge.worker.download_images_for_vision", download)
    worker = BridgeWorker(
        cfg,
        settings,
        FakeLLM(),
        FakeTTS(cfg.outbox_dir),
        FakeTransport(),
        bilibili_resolver=resolver,
    )
    try:
        task = replace(
            _task("ask", "https://www.bilibili.com/video/BV1xx411c7mD"),
            image_urls=(normal,),
        )
        await worker.process_one(task)
    finally:
        worker.long_memory.close()

    assert calls[0] == (
        (normal,),
        {
            "max_images": 2,
            "max_bytes": cfg.vision_max_bytes,
            "allowed_hosts": None,
        },
    )
    assert calls[1][0] == (cover,)
    assert calls[1][1]["max_images"] == 2
    assert calls[1][1]["url_validator"] is bili.is_allowed_cover_url

