from __future__ import annotations

import asyncio
import json
import os
import threading
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from qq_voice_bridge import tts_client
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.tts_client import (
    GPTSoVITSClient,
    TTSError,
    VoiceRefProfile,
    fix_invalid_japanese_small_kana,
    infer_voice_emotion,
    is_valid_wav_bytes,
    parse_say_emotion_prefix,
)


def test_parse_say_emotion_prefix_variants() -> None:
    assert parse_say_emotion_prefix("#强烈 我的灯将净化邪恶！") == ("intense", "我的灯将净化邪恶！")
    assert parse_say_emotion_prefix("#激昂 绝对不原谅！") == ("intense", "绝对不原谅！")
    assert parse_say_emotion_prefix("#深情 所以回来吧，沃尔夫。") == ("soft", "所以回来吧，沃尔夫。")
    assert parse_say_emotion_prefix("【威严】无谓的辩解毫无意义。") == ("stern", "无谓的辩解毫无意义。")
    assert parse_say_emotion_prefix("[surprised] 诶！？怎么是你！") == ("surprised", "诶！？怎么是你！")
    assert parse_say_emotion_prefix("#不存在标签 随便说一句") == ("", "#不存在标签 随便说一句")
    assert parse_say_emotion_prefix("今天天气不错") == ("", "今天天气不错")


def test_fix_invalid_japanese_small_kana() -> None:
    # Stray small ya/yu/yo repaired to full size
    assert fix_invalid_japanese_small_kana("ゃみが淵にある") == "やみが淵にある"
    assert fix_invalid_japanese_small_kana("だゃらゅかょ") == "だやらゆかよ"
    assert fix_invalid_japanese_small_kana("アャカュ") == "アヤカユ"
    # Valid palatalized digraphs preserved untouched
    assert fix_invalid_japanese_small_kana("ちょっとしゃべっちゃったよ、きょうりゅう、デュエル") == (
        "ちょっとしゃべっちゃったよ、きょうりゅう、デュエル"
    )


def test_infer_voice_emotion_heuristics() -> None:
    avail = ["normal", "intense", "stern", "surprised", "soft"]
    assert infer_voice_emotion("我的灯将净化邪恶！", avail) == "intense"
    assert infer_voice_emotion("无谓的辩解，在此宣判。", avail) == "stern"
    assert infer_voice_emotion("恐魚！？ああ、あなたですか。", avail) == "surprised"
    assert infer_voice_emotion("诶！？吓我一跳！", avail) == "surprised"
    assert infer_voice_emotion("所以回来吧，再一次……在我的面前现身吧。沃尔夫。", avail) == "soft"
    assert infer_voice_emotion("今天天气真不错。", avail) == "normal"
    # Respects available list
    assert infer_voice_emotion("无谓的辩解，在此宣判。", ["normal", "intense"]) == "normal"


@pytest.mark.asyncio
async def test_gpt_sovits_client_switches_emotion_ref_and_falls_back(tmp_path: Path) -> None:
    refs_file = tmp_path / "voice_refs.json"
    refs_file.write_text(
        json.dumps(
            {
                "normal": {
                    "ref_audio": "D:/qq-voice/voices/ref_normal.wav",
                    "ref_text": "normal prompt",
                    "ref_lang": "all_ja",
                },
                "intense": {
                    "ref_audio": "D:/qq-voice/voices/ref_intense.wav",
                    "ref_text": "我が灯火が邪悪を払う！",
                    "ref_lang": "all_ja",
                    "sample_steps": 8,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    captured_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=WAV_BYTES)

    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        tts_ref_audio="D:/qq-voice/voices/fallback.wav",
        tts_ref_text="fallback prompt",
        tts_ref_lang="all_ja",
        tts_sample_steps=4,
        tts_emotion_refs_file=refs_file,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GPTSoVITSClient(cfg, http_client=http_client)
        assert client.available_emotions() == ["normal", "intense"]

        p1 = await client.synthesize("「我が刃が海を斬り裂く！」", text_lang="ja", emotion="intense")
        p2 = await client.synthesize("こんにちは。", text_lang="ja", emotion="unknown_mood")
        client.cleanup_file(p1)
        client.cleanup_file(p2)

    assert len(captured_payloads) == 2
    assert captured_payloads[0]["text"] == "我が刃が海を斬り裂く！"
    assert captured_payloads[0]["ref_audio_path"] == "D:/qq-voice/voices/ref_intense.wav"
    assert captured_payloads[0]["prompt_text"] == "我が灯火が邪悪を払う！"
    assert captured_payloads[0]["sample_steps"] == 8
    assert captured_payloads[1]["ref_audio_path"] == "D:/qq-voice/voices/ref_normal.wav"
    assert captured_payloads[1]["sample_steps"] == 4



@pytest.fixture
def tts_config(tmp_path: Path) -> BridgeConfig:
    return BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        tts_url="https://tts.example.invalid/tts",
        tts_emotion_refs_file=tmp_path / "refs.json",
        tts_ref_audio=str(tmp_path / "reference.wav"),
        tts_ref_text="Fallback prompt",
        tts_ref_lang="all_ja",
        uncertain_file_retention_sec=60,
    )


def test_load_emotion_refs_normalizes_and_filters_profiles(tts_config: BridgeConfig) -> None:
    tts_config.tts_emotion_refs_file.write_text(
        json.dumps(
            {
                " ANGRY ": {
                    "ref_audio": " intense.wav ",
                    "ref_text": " Intense prompt ",
                    "ref_lang": " all_ja ",
                    "sample_steps": 8,
                    "speed_factor": 1.25,
                    "temperature": 0.8,
                },
                "温柔": {
                    "ref_audio": "soft.wav",
                    "ref_text": "Soft prompt",
                    "sample_steps": 101,
                    "top_k": 101,
                    "speed_factor": 2.1,
                    "temperature": 0.09,
                },
                "happy": {"ref_audio": "happy.wav", "ref_text": " "},
                "stern": {"ref_text": "Missing audio"},
                "normal": "not a profile",
                " ": {"ref_audio": "blank.wav", "ref_text": "Blank key"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    client = GPTSoVITSClient(tts_config)

    assert client._load_emotion_refs() == {
        "intense": VoiceRefProfile("intense.wav", "Intense prompt", "all_ja", 8, 1.25, 0.8),
        "soft": VoiceRefProfile("soft.wav", "Soft prompt"),
    }
    assert client.available_emotions() == ["normal", "intense", "soft"]


def test_load_emotion_refs_reloads_and_preserves_cache_on_bad_json(
    tts_config: BridgeConfig, caplog,
) -> None:
    path = tts_config.tts_emotion_refs_file
    client = GPTSoVITSClient(tts_config)
    assert client.available_emotions() == []

    def write_refs(contents: str, mtime: int) -> None:
        path.write_text(contents, encoding="utf-8")
        os.utime(path, (mtime, mtime))

    write_refs('{"calm": {"ref_audio": "normal.wav", "ref_text": "Normal"}}', 1_700_000_000)
    assert client.available_emotions() == ["normal"]
    write_refs('{"happy": {"ref_audio": "happy.wav", "ref_text": "Happy"}}', 1_700_000_010)
    assert client.available_emotions() == ["normal", "happy"]
    write_refs("{broken", 1_700_000_020)
    assert client.available_emotions() == ["normal", "happy"]
    assert caplog.records and str(path) not in caplog.text
    write_refs("[]", 1_700_000_030)
    assert client.available_emotions() == []
    path.unlink()
    assert client._load_emotion_refs() == {}


def test_resolve_ref_profile_uses_alias_then_file_default(tts_config: BridgeConfig) -> None:
    tts_config.tts_emotion_refs_file.write_text(
        json.dumps(
            {
                "normal": {"ref_audio": "normal.wav", "ref_text": "Normal"},
                "intense": {"ref_audio": "intense.wav", "ref_text": "Intense"},
            }
        ),
        encoding="utf-8",
    )
    client = GPTSoVITSClient(tts_config)

    assert client._resolve_ref_profile("  BATTLE  ") == (
        "intense",
        VoiceRefProfile("intense.wav", "Intense"),
    )
    assert client._resolve_ref_profile("unknown") == (
        "normal",
        VoiceRefProfile("normal.wav", "Normal"),
    )


def test_resolve_ref_profile_uses_config_default_when_file_has_no_normal(
    tts_config: BridgeConfig,
) -> None:
    tts_config.tts_emotion_refs_file.write_text(
        '{"soft": {"ref_audio": "soft.wav", "ref_text": "Soft"}}', encoding="utf-8"
    )
    client = GPTSoVITSClient(tts_config)

    assert client._resolve_ref_profile(None) == (
        "normal",
        VoiceRefProfile(tts_config.tts_ref_audio, tts_config.tts_ref_text, "all_ja"),
    )


def test_resolve_ref_profile_requires_a_complete_fallback(tmp_path: Path) -> None:
    refs_file = tmp_path / "refs.json"
    refs_file.write_text(
        '{"soft": {"ref_audio": "soft.wav", "ref_text": "Soft"}}', encoding="utf-8"
    )
    client = GPTSoVITSClient(
        BridgeConfig(
            tts_emotion_refs_file=refs_file,
            tts_ref_audio=str(tmp_path / "reference.wav"),
            tts_ref_text="",
        )
    )

    assert client.available_emotions() == ["soft"]
    with pytest.raises(TTSError, match="TTS_REF_AUDIO and TTS_REF_TEXT"):
        client._resolve_ref_profile("unknown")


# A mono, 8-bit PCM WAV containing two samples.
WAV_BYTES = bytes.fromhex(
    "52494646 26000000 57415645 666d7420 10000000 0100 0100"
    " 401f0000 401f0000 0100 0800 64617461 02000000 807f"
)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"\xff" * 44, id="invalid-bytes"),
        pytest.param(WAV_BYTES[:43], id="short"),
        pytest.param(b"RIFX" + WAV_BYTES[4:], id="wrong-riff"),
        pytest.param(WAV_BYTES[:8] + b"AVI " + WAV_BYTES[12:], id="wrong-wave"),
    ],
)
def test_is_valid_wav_bytes_rejects_invalid_payloads(payload: bytes) -> None:
    assert not is_valid_wav_bytes(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("http", "GPT-SoVITS HTTP 503"),
        ("timeout", "GPT-SoVITS synthesis timed out"),
        ("invalid-audio", "GPT-SoVITS returned invalid WAV payload"),
    ],
)
async def test_synthesize_failure_leaves_no_output(
    tts_config: BridgeConfig, failure: str, message: str, caplog
) -> None:
    tts_config = replace(tts_config, tts_url=tts_config.tts_url + "?key=private-secret")
    caplog.set_level("INFO")

    def respond(request: httpx.Request) -> httpx.Response:
        if failure == "timeout":
            raise httpx.ReadTimeout("token=private-secret", request=request)
        if failure == "http":
            return httpx.Response(503, text=f"Traceback: {tts_config.tts_ref_audio} private-secret")
        return httpx.Response(200, json={"error": "no audio"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        with pytest.raises(TTSError, match=message) as exc_info:
            await GPTSoVITSClient(tts_config, http_client=http).synthesize("Hello")

    assert "private-secret" not in str(exc_info.value) + caplog.text
    assert exc_info.value.__cause__ is None
    assert list(tts_config.outbox_dir.glob("*")) == []


@pytest.mark.parametrize("length,reads", [("10000", 0), ("1", 2), (None, 2)])
async def test_abort_oversized_wav_before_buffering_rest(tts_config, monkeypatch, length, reads):
    monkeypatch.setattr(tts_client, "MAX_WAV_BYTES", len(WAV_BYTES), raising=False)
    consumed = []

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for chunk in (WAV_BYTES, b"x", b"unread"):
                consumed.append(chunk)
                yield chunk

    def respond(request):
        headers = {"Content-Length": length} if length else {}
        return httpx.Response(200, headers=headers, stream=Stream())

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        with pytest.raises(TTSError, match="too large"):
            await GPTSoVITSClient(tts_config, http).synthesize("hi")
    assert len(consumed) == reads
    assert not tts_config.outbox_dir.exists()


def test_cleanup_failure_warns_without_path(tts_config, tmp_path, caplog):
    GPTSoVITSClient(tts_config).cleanup_file(tmp_path)
    assert caplog.records and caplog.records[-1].levelname == "WARNING"
    assert str(tmp_path) not in caplog.text


@pytest.mark.asyncio
async def test_synthesize_persists_wav_bytes(tts_config: BridgeConfig) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == tts_config.tts_url
        assert request.headers["Content-Type"] == "application/json; charset=utf-8"
        payload = json.loads(request.content)
        assert payload["text"] == "Hello"
        assert payload["ref_audio_path"] == tts_config.tts_ref_audio
        assert payload["media_type"] == "wav"
        return httpx.Response(200, content=WAV_BYTES)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        result = await GPTSoVITSClient(tts_config, http_client=http).synthesize("  Hello  ")

    assert result.parent == tts_config.outbox_dir.resolve()
    assert result.match("tts-*.wav")
    assert result.read_bytes() == WAV_BYTES
    assert is_valid_wav_bytes(result.read_bytes())
    assert list(result.parent.iterdir()) == [result]


@pytest.mark.asyncio
async def test_cancelled_synthesize_cleans_orphan_wav_after_persist(
    tts_config: BridgeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    real_persist = GPTSoVITSClient._persist_wav_atomic

    def blocking_persist(self: GPTSoVITSClient, audio_bytes: bytes) -> Path:
        started.set()
        assert release.wait(timeout=5)
        return real_persist(self, audio_bytes)

    monkeypatch.setattr(GPTSoVITSClient, "_persist_wav_atomic", blocking_persist)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=WAV_BYTES)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(tts_config, http_client=http)
        task = asyncio.create_task(client.synthesize("Hello"))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            assert client._persist_tasks
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

        for _ in range(200):
            if not client._persist_tasks and not list(tts_config.outbox_dir.glob("tts-*.wav")):
                break
            await asyncio.sleep(0.01)

        assert not client._persist_tasks
        assert list(tts_config.outbox_dir.glob("tts-*.wav")) == []
        assert list(tts_config.outbox_dir.glob(".*.tmp")) == []


@pytest.mark.asyncio
async def test_synthesize_writes_atomically_via_to_thread(
    tts_config: BridgeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=WAV_BYTES)

    real_to_thread = asyncio.to_thread
    dispatched: list[object] = []
    write_threads: list[int] = []
    real_write_bytes = Path.write_bytes

    def spy_to_thread(func, /, *args, **kwargs):
        dispatched.append(func)
        return real_to_thread(func, *args, **kwargs)

    def spy_write_bytes(self: Path, data: bytes) -> int:
        write_threads.append(threading.get_ident())
        return real_write_bytes(self, data)

    monkeypatch.setattr(tts_client.asyncio, "to_thread", spy_to_thread)
    monkeypatch.setattr(Path, "write_bytes", spy_write_bytes)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        result = await GPTSoVITSClient(tts_config, http_client=http).synthesize("Hello")

    assert any(
        getattr(func, "__func__", func) is GPTSoVITSClient._persist_wav_atomic
        for func in dispatched
    )
    assert write_threads and write_threads[0] != threading.get_ident()
    assert result.parent == tts_config.outbox_dir.resolve()
    assert result.match("tts-*.wav")
    assert result.read_bytes() == WAV_BYTES
    assert list(result.parent.iterdir()) == [result]
    assert list(result.parent.glob(".*.tmp")) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["write", "replace"])
async def test_synthesize_cleans_tmp_and_sanitizes_oserror(
    tts_config: BridgeConfig,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    caplog,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=WAV_BYTES)

    secret_path = str(tts_config.outbox_dir / "private-secret")

    if stage == "write":
        real_write_bytes = Path.write_bytes

        def failing_write_bytes(self: Path, data: bytes) -> int:
            real_write_bytes(self, data[:8])
            raise OSError(f"disk full at {self} private-secret")

        monkeypatch.setattr(Path, "write_bytes", failing_write_bytes)
    else:
        def failing_replace(src, dst):
            raise OSError(f"replace failed {src} -> {dst} private-secret")

        monkeypatch.setattr(tts_client.os, "replace", failing_replace)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(tts_config, http_client=http)
        with pytest.raises(TTSError) as exc_info:
            await client.synthesize("Hello")

    assert str(exc_info.value) == "Failed to write synthesized WAV."
    assert exc_info.value.__cause__ is None
    assert "private-secret" not in str(exc_info.value) + caplog.text
    assert secret_path not in str(exc_info.value) + caplog.text
    assert str(tts_config.outbox_dir) not in str(exc_info.value) + caplog.text
    assert list(tts_config.outbox_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_synthesize_cleanup_failure_does_not_mask_ttserror(
    tts_config: BridgeConfig, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=WAV_BYTES)

    def failing_replace(src, dst):
        raise OSError(f"replace failed {src} private-secret")

    def failing_cleanup(path: Path) -> None:
        raise OSError(f"cannot remove {path} private-secret")

    monkeypatch.setattr(tts_client.os, "replace", failing_replace)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(tts_config, http_client=http)
        monkeypatch.setattr(client, "cleanup_file", failing_cleanup)
        with pytest.raises(TTSError) as exc_info:
            await client.synthesize("Hello")

    assert str(exc_info.value) == "Failed to write synthesized WAV."
    assert exc_info.value.__cause__ is None
    assert "private-secret" not in caplog.text
    assert caplog.records and caplog.records[-1].levelname == "WARNING"


def test_cleanup_file_removes_file_and_tolerates_missing_path(
    tts_config: BridgeConfig, tmp_path: Path
) -> None:
    audio = tmp_path / "tts-message.wav"
    audio.write_bytes(WAV_BYTES)
    client = GPTSoVITSClient(tts_config)

    client.cleanup_file(audio)
    assert not audio.exists()
    client.cleanup_file(audio)


def test_cleanup_expired_files_only_removes_matching_wavs_at_or_past_ttl(
    tts_config: BridgeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_700_000_000
    monkeypatch.setattr(tts_client.time, "time", lambda: now)
    client = GPTSoVITSClient(tts_config)
    assert client.cleanup_expired_files() == 0
    outbox = tts_config.outbox_dir
    outbox.mkdir()
    for name, age in {
        "tts-expired.wav": 61,
        "tts-at-boundary.wav": 60,
        "tts-fresh.wav": 59,
        "manual.wav": 90,
        ".tts-expired.wav.tmp": 90,
        ".tts-fresh.wav.tmp": 10,
    }.items():
        audio = outbox / name
        audio.write_bytes(WAV_BYTES)
        os.utime(audio, (now - age, now - age))

    assert client.cleanup_expired_files() == 3
    assert {item.name for item in outbox.iterdir()} == {
        "tts-fresh.wav",
        "manual.wav",
        ".tts-fresh.wav.tmp",
    }
    assert client.cleanup_expired_files() == 0
    assert client.cleanup_expired_files(retention_sec=30) == 1
    assert {item.name for item in outbox.iterdir()} == {"manual.wav", ".tts-fresh.wav.tmp"}


@pytest.mark.asyncio
async def test_gpt_sovits_client_forwards_advanced_tuning_and_dedupes_aux_refs(
    tmp_path: Path,
) -> None:
    refs_file = tmp_path / "voice_refs.json"
    refs_file.write_text(
        json.dumps(
            {
                "normal": {
                    "ref_audio": "E:/refs/normal.wav",
                    "ref_text": "normal prompt",
                    "ref_lang": "all_ja",
                    "top_k": 10,
                    "top_p": 0.9,
                    "temperature": 0.85,
                    "repetition_penalty": 1.35,
                    "cfg_rate": 1.3,
                    "fragment_interval": 0.25,
                    "aux_ref_audio_paths": [
                        "E:/refs/normal.wav",
                        "E:/refs/soft.wav",
                        "E:/refs/soft.wav",
                        "E:/refs/stern.wav",
                    ],
                },
                "stern": {
                    "ref_audio": "E:/refs/stern.wav",
                    "ref_text": "stern prompt",
                    "ref_lang": "all_ja",
                    "top_k": True,  # bool must be ignored in favor of config fallback
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    captured: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=WAV_BYTES)

    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        tts_ref_audio="E:/refs/fallback.wav",
        tts_ref_text="fallback",
        tts_ref_lang="all_ja",
        tts_emotion_refs_file=refs_file,
        tts_aux_ref_audios=("E:/refs/normal.wav", "E:/refs/stern.wav"),
        tts_top_k=12,
        tts_top_p=0.95,
        tts_temperature=0.9,
        tts_repetition_penalty=1.3,
        tts_speed_factor=1.05,
        tts_cfg_rate=0.0,
        tts_fragment_interval=0.3,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = GPTSoVITSClient(cfg, http_client=http_client)
        p1 = await client.synthesize("テスト", text_lang="ja", emotion="normal")
        p2 = await client.synthesize("テスト二", text_lang="ja", emotion="stern")
        client.cleanup_file(p1)
        client.cleanup_file(p2)

    assert len(captured) == 2
    assert captured[0]["top_k"] == 10
    assert captured[0]["top_p"] == 0.9
    assert captured[0]["temperature"] == 0.85
    assert captured[0]["repetition_penalty"] == 1.35
    assert captured[0]["cfg_rate"] == 1.3
    assert captured[0]["fragment_interval"] == 0.25
    assert captured[0]["speed_factor"] == 1.05
    assert captured[0]["aux_ref_audio_paths"] == ["E:/refs/soft.wav", "E:/refs/stern.wav"]

    assert captured[1]["top_k"] == 12
    assert captured[1]["top_p"] == 0.95
    assert captured[1]["temperature"] == 0.9
    assert captured[1]["aux_ref_audio_paths"] == ["E:/refs/normal.wav"]


@pytest.mark.asyncio
async def test_tts_tuning_priority_and_hot_updates(tts_config: BridgeConfig, tmp_path: Path) -> None:
    config = replace(tts_config, tts_top_k=4, tts_top_p=0.8, tts_temperature=0.4, tts_speed_factor=0.9)
    config.tts_emotion_refs_file.write_text(json.dumps({
        "soft": {"ref_audio": "soft.wav", "ref_text": "ref", "temperature": 1.4,
                 "aux_ref_audio_paths": ["extra.wav"]},
    }), encoding="utf-8")
    settings = AccountSettingsStore(tmp_path / "settings.json")
    payloads = []

    def synth(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, content=WAV_BYTES)

    async with httpx.AsyncClient(transport=httpx.MockTransport(synth)) as http:
        client = GPTSoVITSClient(config, http, settings=settings)
        settings.set_tts_tuning({"top_k": 7, "temperature": 1.2, "use_aux_refs": False})
        client.cleanup_file(await client.synthesize("hi", emotion="soft"))
        client.cleanup_file(await client.synthesize(
            "hi", emotion="soft", tuning={"temperature": 1.7, "use_aux_refs": True}
        ))
        settings.set_tts_tuning({})
        client.cleanup_file(await client.synthesize("hi", emotion="soft"))
    a, b, c = payloads
    assert (a["top_k"], a["top_p"], a["temperature"], a["speed_factor"]) == (7, 0.8, 1.4, 0.9)
    assert "aux_ref_audio_paths" not in a
    assert b["temperature"] == 1.7 and b["aux_ref_audio_paths"] == ["extra.wav"]
    assert c["top_k"] == 4 and c["temperature"] == 1.4 and c["aux_ref_audio_paths"] == ["extra.wav"]
    assert all("use_aux_refs" not in payload for payload in payloads)
