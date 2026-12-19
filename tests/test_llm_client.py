from __future__ import annotations

import json
import httpx
import pytest

from qq_voice_bridge._health_stats import HealthStats
from qq_voice_bridge import llm_client
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.llm_client import CloudLLMClient, LLMError
from qq_voice_bridge.models import ChatMessage


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["gemini", "openai", "deepseek"])
@pytest.mark.parametrize("status", [200, 400])
@pytest.mark.parametrize("mode", ["chunked", "declared", "compressed"])
async def test_http_response_budget_closes_stream_early(monkeypatch, provider, status, mode) -> None:
    monkeypatch.setattr(llm_client, "MAX_LLM_RESPONSE_BYTES", 10)

    class ResponseStream(httpx.AsyncByteStream):
        chunks_read = 0
        closed = False

        async def __aiter__(self):
            for _ in range(4):
                self.chunks_read += 1
                yield b"secret"

        async def aclose(self):
            self.closed = True

    stream = ResponseStream()

    def respond(request):
        assert request.headers["Accept-Encoding"] == "identity"
        headers = {
            "chunked": {}, "declared": {"Content-Length": "100"},
            "compressed": {"Content-Encoding": "gzip"},
        }[mode]
        return httpx.Response(status, headers=headers, stream=stream)

    config = BridgeConfig(
        llm_provider=provider, llm_model="test-model", gemini_api_key="test-key",
        openai_api_key="test-key", deepseek_api_key="test-key",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        with pytest.raises(LLMError, match="byte limit|response encoding") as error:
            await CloudLLMClient(config, http).generate_reply("hello")
    assert "secret" not in str(error.value)
    assert stream.closed
    assert stream.chunks_read == (2 if mode == "chunked" else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["gemini", "openai", "deepseek"])
async def test_http_error_summary_is_sanitized(provider: str) -> None:
    body = (
        '\x1b[31mupstream denied\x1b[0m\r\nAuthorization: Bearer bearer-secret\n'
        '{"x-goog-api-key": "json-secret", "message": "known-key"}\x00\u202e'
        + "x" * 2000
        + "END"
    )
    cfg = BridgeConfig(
        llm_provider=provider,
        llm_model="test-model",
        gemini_api_key="known-key",
        openai_api_key="known-key",
        deepseek_api_key="known-key",
    )
    transport = httpx.MockTransport(lambda _: httpx.Response(400, text=body))
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = CloudLLMClient(cfg, http_client=http_client)
        with pytest.raises(LLMError, match=r"HTTP 400: upstream denied") as caught:
            await client.generate_reply("hello")

    message = str(caught.value)
    assert message.isprintable()
    assert len(message) <= 200
    for fragment in ("bearer-secret", "json-secret", "known-key", "[31m", "END"):
        assert fragment not in message


@pytest.mark.asyncio
async def test_deepseek_provider_sends_chat_completions_with_history_and_persona() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "**大熊猫**是中国特有的珍稀动物，主要以竹子为食。",
                        }
                    }
                ]
            },
        )

    cfg = BridgeConfig(
        llm_provider="deepseek",
        llm_model="deepseek-chat",
        deepseek_api_key="sk-ds-test",
        gemini_api_key="should-not-be-used",
    )
    history = [
        ChatMessage(role="user", content="我叫阿明"),
        ChatMessage(role="assistant", content="你好呀阿明！"),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = CloudLLMClient(cfg, http_client=http_client)
        reply = await client.generate_reply(
            "用两句话介绍熊猫",
            history=history,
            persona="你是元气少女小星喵。",
        )

    assert reply == "大熊猫是中国特有的珍稀动物，主要以竹子为食。"
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["auth"] == "Bearer sk-ds-test"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "deepseek-chat"
    assert body["stream"] is False
    assert len(body["messages"]) == 4
    assert "你是元气少女小星喵。" in body["messages"][0]["content"]
    assert body["messages"][1]["content"] == "我叫阿明"
    assert body["messages"][2]["content"] == "你好呀阿明！"
    assert body["messages"][3]["content"] == "用两句话介绍熊猫"


@pytest.mark.asyncio
async def test_deepseek_missing_key_raises_llm_error() -> None:
    cfg = BridgeConfig(
        llm_provider="deepseek",
        llm_model="deepseek-chat",
        deepseek_api_key="",
        gemini_api_key="unused-gemini-key",
    )
    client = CloudLLMClient(cfg)
    with pytest.raises(LLMError, match="deepseek"):
        await client.generate_reply("你好")


@pytest.mark.asyncio
async def test_bilingual_ja_reply_parses_json_and_strips_stage_directions() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '```json\n{"text": "（叹气）真是拿你没办法，早点睡吧。", "voice_ja": "（ため息）ほんと仕方ないわね、早く寝なさいよ。"}\n```',
                        }
                    }
                ]
            },
        )

    cfg = BridgeConfig(
        llm_provider="deepseek",
        llm_model="deepseek-chat",
        deepseek_api_key="sk-ds-test",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = CloudLLMClient(cfg, http_client=http_client)
        result = await client.generate_bilingual_ja_reply("我好困啊")

    assert result.text == "真是拿你没办法，早点睡吧。"
    assert result.voice_text == "ほんと仕方ないわね、早く寝なさいよ。"


@pytest.mark.asyncio
async def test_gemini_429_automatically_falls_back_to_fallback_model() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "gemini-3.5-flash-lite" in str(request.url):
            return httpx.Response(429, text="quota exceeded")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "切到备用模型啦，继续聊吧！"}]}}
                ]
            },
        )

    cfg = BridgeConfig(
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        llm_fallback_model="gemini-3.1-flash-lite",
        gemini_api_key="AIza-test",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        stats = HealthStats()
        client = CloudLLMClient(cfg, http_client=http_client, health_stats=stats)
        reply = await client.generate_reply("小星喵在吗")

    assert reply == "切到备用模型啦，继续聊吧！"
    snapshot = stats.snapshot()
    assert snapshot["llm_success"] == snapshot["llm_failure"] == snapshot["fallback"] == 1
    assert len(seen_urls) == 2
    assert "gemini-3.5-flash-lite" in seen_urls[0]
    assert "gemini-3.1-flash-lite" in seen_urls[1]


@pytest.mark.asyncio
async def test_gemini_sends_cf_aig_authorization_header_when_configured() -> None:
    captured: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["goog_key"] = request.headers.get("x-goog-api-key")
        captured["cf_auth"] = request.headers.get("cf-aig-authorization")
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "走网关成功啦！"}]}}]},
        )

    cfg = BridgeConfig(
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        gemini_api_key="AIza-test",
        gemini_base_url="https://gateway.ai.cloudflare.com/v1/acc123/qq-bot/google-ai-studio",
        cf_aig_token="cf-token-xyz",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = CloudLLMClient(cfg, http_client=http_client)
        reply = await client.generate_reply("你好")

    assert reply == "走网关成功啦！"
    assert (
        captured["url"]
        == "https://gateway.ai.cloudflare.com/v1/acc123/qq-bot/google-ai-studio/v1beta/models/gemini-3.5-flash-lite:generateContent"
    )
    assert captured["goog_key"] == "AIza-test"
    assert captured["cf_auth"] == "Bearer cf-token-xyz"


@pytest.mark.asyncio
async def test_gemini_vision_sends_inline_data() -> None:
    from qq_voice_bridge.models import ImageAttachment

    captured_body: dict[str, object] = {}

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "这路线图看着有点阴间呀！[EMO:laugh]"}]}}]},
        )

    cfg = BridgeConfig(
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        gemini_api_key="AIza-test",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(gemini_handler)) as http_client:
        client = CloudLLMClient(cfg, http_client=http_client)
        reply, sticker = await client.generate_reply_with_sticker(
            "评价一下这张图",
            sticker_categories=["laugh"],
            images=[ImageAttachment(mime_type="image/png", data_b64="AAAA")],
        )

    assert reply == "这路线图看着有点阴间呀！"
    assert sticker == "laugh"
    contents = captured_body["contents"]
    assert isinstance(contents, list)
    parts = contents[-1]["parts"]
    assert parts[1] == {"inlineData": {"mimeType": "image/png", "data": "AAAA"}}


@pytest.mark.asyncio
async def test_translate_to_japanese_omits_chat_persona_and_passes_kana_verbatim() -> None:
    captured: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "私の灯火が悪を浄化する！"}]}}]},
        )

    cfg = BridgeConfig(
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        gemini_api_key="AIza-test",
        bot_persona="傲娇猫娘小星喵人设",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = CloudLLMClient(cfg, http_client=http_client)
        ja = await client.translate_to_japanese("我的灯将净化邪恶！", persona="傲娇猫娘小星喵人设")
        assert ja == "私の灯火が悪を浄化する！"
        assert len(captured) == 1
        sys_text = captured[0]["systemInstruction"]["parts"][0]["text"]
        assert "傲娇猫娘小星喵人设" not in sys_text
        assert captured[0]["generationConfig"]["temperature"] == 0.2

        # Already Japanese kana -> verbatim without calling LLM
        ja2 = await client.translate_to_japanese("ばか！何やってるの！")
        assert ja2 == "ばか！何やってるの！"
        assert len(captured) == 1


@pytest.mark.asyncio
async def test_bilingual_ja_reply_parses_voice_emotion_when_enabled() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"text": "绝对不会放过你！", "voice_ja": "絶対に許さないわ！", "emotion": "intense"}'
                                }
                            ]
                        }
                    }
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
        res = await client.generate_bilingual_ja_reply(
            "你生气了吗",
            voice_emotions=["normal", "intense", "stern", "surprised"],
        )

    assert res.text == "绝对不会放过你！"
    assert res.voice_text == "絶対に許さないわ！"
    assert res.emotion == "intense"
    sys_text = captured["systemInstruction"]["parts"][0]["text"]
    assert "intense" in sys_text and "stern" in sys_text and "surprised" in sys_text


@pytest.mark.asyncio
async def test_gemini_503_automatically_falls_back_to_fallback_model() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "gemini-3.5-flash-lite" in str(request.url):
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "我が灯火が邪悪を払う！"}]}}]},
        )

    cfg = BridgeConfig(
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        llm_fallback_model="gemini-3.1-flash-lite",
        gemini_api_key="AIza-test",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = CloudLLMClient(cfg, http_client=http_client)
        ja = await client.translate_to_japanese("我的灯将净化邪恶！")

    assert ja == "我が灯火が邪悪を払う！"
    assert len(seen_urls) == 2
    assert "gemini-3.5-flash-lite" in seen_urls[0]
    assert "gemini-3.1-flash-lite" in seen_urls[1]


