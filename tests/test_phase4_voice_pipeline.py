from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import wave

import httpx
import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task, pcm_wav
from qq_voice_bridge import tts_client
from qq_voice_bridge._tts_audio import concatenate_pcm_wavs
from qq_voice_bridge._tts_text import clean_tts_text, split_tts_segments
from qq_voice_bridge._voice_policy import VoiceDeliveryHistory, voice_policy_defaults
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.tts_client import GPTSoVITSClient, TTSError
from qq_voice_bridge.worker import BridgeWorker


@pytest.fixture
def config(tmp_path):
    return replace(
        _cfg(tmp_path), tts_url="http://127.0.0.1:9880/tts",
        tts_ref_audio="synthetic.wav", tts_ref_text="synthetic reference",
        tts_emotion_refs_file=tmp_path / "refs.json",
    )


def test_speech_cleanup_preserves_spoken_information():
    raw = (
        "# 日程\n> 预报**晴朗**，*适合走路*。\n"
        "1. 2026-12-23 14:30，完成85%，走 3.5 km，带 2 kg。\n\n"
        "[安排](https://example.invalid/plan) 用 `Python`，延迟20ms，内存8GB和512 MB，气温25°C。\n"
        "```python\nprivate_code()\n```\n[CQ:at,qq=synthetic] https://example.invalid/path\n***"
    )
    speech = clean_tts_text(raw)
    for expected in (
        "日程", "预报晴朗", "适合走路", "2026年12月23日", "14点30分", "百分之85",
        "3.5千米", "2千克", "安排", "用Python", "20毫秒", "8吉字节", "512兆字节", "25摄氏度",
    ):
        assert expected in speech
    assert all(syntax not in speech for syntax in ("private_code", "http", "CQ", "`", "#", "*", ">"))
    assert clean_tts_text("```python\nprint('unfinished')") == ""
    assert clean_tts_text("见https://example.invalid/plan，之后继续。") == "见，之后继续。"
    assert clean_tts_text("English   phrase with 8 GB", text_lang="en") == "English phrase with 8 GB"


def test_segmentation_prefers_spoken_boundaries():
    text = "第一句有自然停顿。第二句用逗号，继续把意思讲完。第三句也能结束。"
    chunks = split_tts_segments(text, max_chars=18)
    assert chunks[0] == "第一句有自然停顿。"
    assert "".join(chunks) == text
    assert all(0 < len(chunk) <= 18 for chunk in chunks)
    assert split_tts_segments("简短的一句话。") == ["简短的一句话。"]
    assert split_tts_segments("甲" * 21, max_chars=10) == ["甲" * 10, "甲" * 10, "甲"]


@pytest.mark.parametrize("width", [1, 2, 3])
def test_pcm_concatenation_adds_silence_and_checks_format(width):
    segments = [pcm_wav(100, width=width), pcm_wav(200, width=width)]
    assert concatenate_pcm_wavs(segments, max_bytes=10000) == pcm_wav(100, -100, 200, width=width)
    with pytest.raises(wave.Error, match="formats differ"):
        concatenate_pcm_wavs([segments[0], pcm_wav(100, channels=2)], max_bytes=10000)
    with pytest.raises(wave.Error, match="too large"):
        concatenate_pcm_wavs(segments, max_bytes=len(segments[0]))


@pytest.mark.asyncio
async def test_connection_reuse_health_and_clean_shutdown(config, monkeypatch):
    calls, clients = [], []
    async_client = httpx.AsyncClient

    def respond(request):
        calls.append(request.method)
        if request.method == "HEAD":
            return httpx.Response(405, headers={"Allow": "GET, POST"})
        return httpx.Response(200, content=pcm_wav(100))

    def create(**kwargs):
        limits = kwargs["limits"]
        assert limits.max_keepalive_connections > 0 and limits.keepalive_expiry > 0
        assert kwargs["trust_env"] is False
        result = async_client(**kwargs, transport=httpx.MockTransport(respond))
        clients.append(result)
        return result

    monkeypatch.setattr(tts_client.httpx, "AsyncClient", create)
    client = GPTSoVITSClient(config)
    assert client.metrics_snapshot()["status"] == "unknown"
    assert not await client.warmup(force=False)
    assert calls == []
    assert await client.check_health()
    assert calls == ["HEAD"]
    assert await client.synthesize_bytes("synthetic short reply") == pcm_wav(100)
    assert await client.synthesize_bytes("another reply") == pcm_wav(100)
    assert len(clients) == 1 and calls == ["HEAD", "POST", "POST"]
    await client.close()
    assert clients[0].is_closed


@pytest.mark.asyncio
async def test_long_synthesis_calls_segments_in_order(config):
    text = "这一段可以自然停顿。" * 34
    segments = []

    def respond(request):
        segments.append(json.loads(request.content)["text"])
        return httpx.Response(200, content=pcm_wav(100))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        result = await GPTSoVITSClient(config, http).synthesize_bytes(text)
    assert "".join(segments) == text and len(segments) >= 3
    assert result == pcm_wav(*([100, -100] * (len(segments) - 1)), 100)


@pytest.mark.asyncio
async def test_warmup_single_flight_and_deadline(config, monkeypatch):
    monkeypatch.setattr(tts_client, "_PROBE_TIMEOUT_SEC", .15)
    config = replace(config, tts_warmup_enabled=True)
    started = asyncio.Event()
    released = asyncio.Event()
    requests = []

    async def respond(request):
        requests.append(request)
        started.set()
        await released.wait()
        return httpx.Response(200, content=pcm_wav(100))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(config, http)
        callers = [asyncio.create_task(client.warmup(force=False)) for _ in range(3)]
        await asyncio.wait_for(started.wait(), timeout=1)
        released.set()
        assert await asyncio.gather(*callers) == [True, True, True]
        assert len(requests) == 1
        released.clear()
        assert not await asyncio.wait_for(client.warmup(), timeout=1)
        assert client.metrics_snapshot()["failure_reasons"] == {"timeout": 1}
        await client.close()
        assert not http.is_closed


@pytest.mark.asyncio
async def test_queue_fifo_dedup_and_cancelled_waiter(config):
    config = replace(config, tts_max_concurrency=1, tts_max_queue=1)
    release = asyncio.Event()
    started = asyncio.Event()
    requests = []

    async def respond(request):
        requests.append(json.loads(request.content)["text"])
        started.set()
        await release.wait()
        return httpx.Response(200, content=pcm_wav(100))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(config, http)
        first = asyncio.create_task(client.synthesize_bytes("first"))
        await asyncio.wait_for(started.wait(), timeout=1)
        duplicate = asyncio.create_task(client.synthesize_bytes("first"))
        second = asyncio.create_task(client.synthesize_bytes("second"))
        await asyncio.sleep(0)
        assert client.metrics_snapshot()["in_flight"] == client.metrics_snapshot()["queued"] == 1
        with pytest.raises(TTSError) as blocked:
            await client.synthesize_bytes("third")
        assert blocked.value.reason == "queue_full"
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        assert await asyncio.gather(duplicate, second) == [pcm_wav(100)] * 2
        assert requests == ["first", "second"]
        assert client.metrics_snapshot()["in_flight"] == client.metrics_snapshot()["queued"] == 0


@pytest.mark.asyncio
async def test_hot_concurrency_and_shorter_duplicate_timeout(config):
    settings = AccountSettingsStore(config.settings_file)
    settings.set_voice_policy({"max_concurrency": 1, "timeout_sec": 2.0})
    calls = asyncio.Queue()
    release = asyncio.Event()

    async def respond(request):
        await calls.put(json.loads(request.content)["text"])
        await release.wait()
        return httpx.Response(200, content=pcm_wav(100))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(config, http, settings=settings)
        first = asyncio.create_task(client.synthesize_bytes("first"))
        assert await asyncio.wait_for(calls.get(), timeout=1) == "first"
        second = asyncio.create_task(client.synthesize_bytes("second"))
        await asyncio.sleep(0)
        assert client.metrics_snapshot()["queued"] == 1
        settings.set_voice_policy({"max_concurrency": 2, "timeout_sec": .05})
        duplicate = asyncio.create_task(client.synthesize_bytes("first"))
        # A new distinct request observes the raised limit, but queued work still goes first.
        admission = asyncio.create_task(client.synthesize_bytes("third"))
        assert await asyncio.wait_for(calls.get(), timeout=1) == "second"
        assert client.metrics_snapshot()["in_flight"] == 2
        with pytest.raises(TTSError) as timeout:
            await asyncio.wait_for(duplicate, timeout=1)
        assert timeout.value.reason == "timeout" and not first.done()
        await asyncio.gather(admission, return_exceptions=True)
        release.set()
        assert await asyncio.gather(first, second) == [pcm_wav(100)] * 2
        assert calls.empty()


@pytest.mark.asyncio
async def test_service_deadline_with_no_http_response_opens_circuit(config):
    config = replace(config, tts_timeout_sec=.05, tts_circuit_failure_threshold=1)

    async def respond(request):
        await asyncio.Event().wait()

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(config, http)
        with pytest.raises(TTSError) as timeout:
            await asyncio.wait_for(client.synthesize_bytes("blocked response"), timeout=1)
        assert timeout.value.reason == "timeout"
        assert client.metrics_snapshot()["circuit_state"] == "open"


@pytest.mark.asyncio
async def test_circuit_threshold_half_open_probe_and_reset(config):
    config = replace(config, tts_circuit_failure_threshold=2)
    now = [100.0]
    probe_started = asyncio.Event()
    probe_release = asyncio.Event()
    requests = []

    async def respond(request):
        requests.append(request)
        if len(requests) <= 2:
            return httpx.Response(503, text="PRIVATE_UPSTREAM_DETAIL")
        probe_started.set()
        await probe_release.wait()
        return httpx.Response(200, content=pcm_wav(100))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(config, http, clock=lambda: now[0])
        for _ in range(2):
            with pytest.raises(TTSError, match="HTTP 503") as failure:
                await client.synthesize_bytes("try")
            assert failure.value.reason == "http_error" and "PRIVATE_UPSTREAM_DETAIL" not in str(failure.value)
        metrics = client.metrics_snapshot()
        assert (metrics["status"], metrics["circuit_state"], metrics["remaining_cooldown_sec"]) == (
            "circuit_open", "open", 60.0,
        )
        assert not await client.check_health()
        with pytest.raises(TTSError) as blocked:
            await client.synthesize_bytes("blocked")
        assert blocked.value.reason == "circuit_open" and len(requests) == 2
        now[0] += 60
        assert client.metrics_snapshot()["circuit_state"] == "half_open"
        probe = asyncio.create_task(client.synthesize_bytes("probe"))
        await asyncio.wait_for(probe_started.wait(), timeout=1)
        with pytest.raises(TTSError) as blocked:
            await client.synthesize_bytes("other")
        assert blocked.value.reason == "circuit_open"
        probe_release.set()
        assert await probe == pcm_wav(100)
        metrics = client.metrics_snapshot()
        assert (metrics["status"], metrics["circuit_state"], metrics["success_rate"]) == ("ready", "closed", .2)
        assert metrics["failure_reasons"] == {"http_error": 2, "circuit_open": 2}
        client.reset_circuit()
        assert client.metrics_snapshot()["status"] == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize(("failure", "calls"), [
    ("timeout", 1), ("connection", 2), ("invalid_wav", 1), ("silent_audio", 2), ("empty_text", 0),
])
async def test_failure_taxonomy_and_bounded_retry(config, failure, calls):
    requests = []

    def respond(request):
        requests.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("private upstream detail")
        if failure == "connection":
            raise httpx.ConnectError("private upstream detail")
        return httpx.Response(200, content=pcm_wav(-100) if failure == "silent_audio" else b"not audio")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(config, http)
        with pytest.raises(TTSError) as error:
            await client.synthesize_bytes("~~~ only code ~~~" if failure == "empty_text" else "test")
    assert error.value.reason == failure and len(requests) == calls
    assert "private upstream detail" not in str(error.value)
    assert client.metrics_snapshot()["failure_reasons"] == {failure: 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [True, False])
async def test_text_fallback_respects_setting(config, fallback):
    settings = AccountSettingsStore(config.settings_file)
    settings.set_mode("10001", "voice", active_account_id="10001")
    settings.set_voice_policy({"fallback_to_text": fallback, "circuit_failure_threshold": 1})
    transport = FakeTransport()
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        worker = BridgeWorker(config, settings, FakeLLM(reply="文字回答"), GPTSoVITSClient(config, http, settings=settings), transport)
        await worker.process_one(_task("ask", "合成问题"))
        await worker.process_one(_task("say", "强制语音的台词"))
    assert not transport.sent_voices and len(calls) == 1
    assert [text for _, _, text in transport.sent_texts] == (["文字回答", "强制语音的台词"] if fallback else [])


@pytest.mark.parametrize("reply", [
    "```python\nprint(1)\n```", "公式 $x^2$。", "公式 x = 2。", "参见 https://example.invalid",
    "|列一|列二|\n|---|---|\n|第一项|第二项|", "字" * 50,
])
def test_automatic_voice_skips_complex_or_long_replies(reply):
    rule = voice_policy_defaults()["private"] | {"max_chars": 40}
    assert VoiceDeliveryHistory().skip_reason(("a", "private:u"), rule, reply, now=100) in {
        "voice_content", "voice_length",
    }


def test_voice_limits_and_scopes():
    history = VoiceDeliveryHistory(capacity=2)
    rules = {"max_chars": 20, "cooldown_sec": 10, "max_per_window": 2, "window_sec": 30,
             "max_consecutive": 1, "skip_code_formula_url": True}
    key = ("a", "private:u")
    history.record(key, voice=True, now=100)
    assert history.skip_reason(key, rules, "短句", now=105) == "voice_cooldown"
    assert history.skip_reason(key, rules, "短句", now=110) == "voice_streak"
    history.record(key, voice=False, now=111)
    history.record(key, voice=True, now=112)
    assert history.skip_reason(key, rules, "短句", now=125) == "voice_rate"
    assert not history.skip_reason(("b", "private:u"), rules, "短句", now=125)
    assert not history.skip_reason(("a", "group:u"), rules, "短句", now=125)
    history.record(("b", "private:u"), voice=True, now=126)
    history.record(("a", "group:u"), voice=True, now=127)
    assert not history.skip_reason(key, rules, "短句", now=128)


@pytest.mark.asyncio
async def test_worker_uses_independent_rules_and_preserves_manual_overrides(config):
    settings = AccountSettingsStore(config.settings_file)
    account_id = "10001"
    settings.set_mode(account_id, "text_mostly", active_account_id=account_id)
    settings.set_voice_policy({
        "smart_strategy_enabled": True,
        "private": {"max_chars": 40},
        "group": {"max_chars": 4},
    })
    tts, transport = FakeTTS(config.outbox_dir), FakeTransport()
    llm = FakeLLM(reply="这一句适合私聊朗读。")
    worker = BridgeWorker(config, settings, llm, tts, transport, random_fn=lambda: 0.0)
    await worker.process_one(_task("ask", "合成问题"))
    group = replace(_task("ask", "合成问题"), chat_type="group", target_id="30001")
    await worker.process_one(group)
    assert [kind for kind, _, _ in transport.sent_voices] == ["private"]
    await worker.process_one(replace(group, request_id="forced-group", wants_voice=True))
    settings.set_mode(account_id, "both", active_account_id=account_id)
    await worker.process_one(replace(group, request_id="manual-both"))
    settings.set_mode(account_id, "text", active_account_id=account_id)
    await worker.process_one(_task("ask", "文字模式"))
    assert len(transport.sent_voices) == 3
    await worker.process_one(_task("say", "显式强制语音"))
    assert transport.sent_voices[-1][0] == "private" and len(transport.sent_voices) == 4


def test_voice_policy_validation_persistence_and_legacy_loading(config):
    config.settings_file.write_text("{}", encoding="utf-8")
    settings = AccountSettingsStore(config.settings_file)
    assert not settings.get_voice_policy()["smart_strategy_enabled"]
    settings.set_voice_policy({"max_concurrency": 3, "group": {"max_chars": 22}})
    settings.set_voice_policy({"group": {"cooldown_sec": 45.5}, "fallback_to_text": False})
    restored = AccountSettingsStore(config.settings_file).get_voice_policy(config)
    assert restored["max_concurrency"] == 3 and restored["max_queue"] == 4
    assert restored["group"]["max_chars"] == 22 and restored["group"]["cooldown_sec"] == 45.5
    assert restored["private"] == voice_policy_defaults()["private"]
    assert not restored["fallback_to_text"]
    before = config.settings_file.read_bytes()
    for invalid in (
        {"max_queue": True}, {"max_concurrency": 0}, {"timeout_sec": float("nan")},
        {"group": {"cooldown_sec": float("inf")}}, {"private": {"max_per_window": True}},
        {"warmup_enabled": 1}, {"group": False},
    ):
        with pytest.raises(ValueError):
            settings.set_voice_policy(invalid)
        assert config.settings_file.read_bytes() == before
