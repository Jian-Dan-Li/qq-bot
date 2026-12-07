from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.tts_client import (
    GPTSoVITSClient,
    fix_invalid_japanese_small_kana,
    infer_voice_emotion,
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
        return httpx.Response(200, content=b"RIFF" + b"\x00" * 4 + b"WAVE" + b"\x00" * 40)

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
