import logging
from dataclasses import replace

import httpx
import pytest

from conftest import FakeLLM, FakeTransport, _cfg, _task, pcm_wav
from qq_voice_bridge._tts_audio import normalize_pauses
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.tts_client import GPTSoVITSClient, TTSError
from qq_voice_bridge.worker import BridgeWorker


@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("channels", [1, 2])
def test_trim_preserves_pcm_and_natural_breaks(width, channels):
    def wav(*ms):
        return pcm_wav(*ms, channels=channels, width=width)

    audio = wav(-800, 100, -2000, 200, -1500, 150, -12000, 300, -700)
    expected = wav(-200, 100, -450, 200, -1500, 150, -450, 300, -200)
    assert normalize_pauses(audio) == expected
    assert normalize_pauses(expected) is expected
    assert normalize_pauses(wav(-500)) is None
    assert normalize_pauses(wav(100, -100, 200)) == wav(100, -100, 200)


@pytest.mark.asyncio
async def test_retry_only_silent_wav(tmp_path, caplog):
    config = replace(_cfg(tmp_path), tts_ref_audio="private.wav", tts_ref_text="secret")
    requests = []
    responses = iter([pcm_wav(-900), pcm_wav(100, -3000, 100), pcm_wav(100)[:-20]])

    def respond(request):
        requests.append(request.content)
        return httpx.Response(200, content=next(responses))

    caplog.set_level(logging.INFO)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = GPTSoVITSClient(config, http)
        assert await client.synthesize_bytes("private input") == pcm_wav(100, -450, 100)
        assert len(requests) == 2 and requests[0] == requests[1]
        with pytest.raises(TTSError, match="invalid WAV"):
            await client.synthesize_bytes("private input")
        assert len(requests) == 3
    assert "longest=3.00s" in caplog.text
    assert all(word not in caplog.text for word in ["private.wav", "secret", "private input"])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,command", [("voice", "chat"), ("both", "chat"), ("voice", "clear")])
async def test_silent_retry_falls_back_once(tmp_path, mode, command):
    cfg = replace(_cfg(tmp_path), tts_ref_audio="test.wav", tts_ref_text="ref", tts_text_lang="ja")
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", mode, active_account_id="10001")
    transport = FakeTransport()
    requests = []

    def respond(request):
        requests.append(request.content)
        return httpx.Response(200, content=pcm_wav(-1000))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        worker = BridgeWorker(cfg, settings, FakeLLM(reply="fallback"), GPTSoVITSClient(cfg, http), transport)
        await worker.process_one(_task(command, "hi"))
    assert len(requests) == 2
    assert not transport.sent_voices and len(transport.sent_texts) == 1
    assert not list(cfg.outbox_dir.glob("*.wav"))
    if command == "chat":
        assert transport.sent_texts[0][-1] == "fallback"
        assert len(worker.memory.get_history("10001", "private:20002")) == 2
