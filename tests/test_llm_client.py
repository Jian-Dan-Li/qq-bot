from __future__ import annotations

import json
import httpx
import pytest

from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.llm_client import CloudLLMClient, LLMError
from qq_voice_bridge.models import ChatMessage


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
            persona="你是元气少女哈基米。",
        )

    assert reply == "大熊猫是中国特有的珍稀动物，主要以竹子为食。"
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["auth"] == "Bearer sk-ds-test"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "deepseek-chat"
    assert body["stream"] is False
    assert len(body["messages"]) == 4
    assert "你是元气少女哈基米。" in body["messages"][0]["content"]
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
        client = CloudLLMClient(cfg, http_client=http_client)
        reply = await client.generate_reply("哈基米在吗")

    assert reply == "切到备用模型啦，继续聊吧！"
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


