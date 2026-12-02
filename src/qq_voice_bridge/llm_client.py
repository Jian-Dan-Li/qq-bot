from __future__ import annotations

import json
import logging
import re
from typing import Protocol, Sequence

import httpx

from .config import BridgeConfig, DEFAULT_PERSONA
from .models import BilingualReply, ChatMessage

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when cloud LLM text generation fails."""


class LLMRateLimitError(LLMError):
    """Raised when the cloud LLM provider responds with HTTP 429."""


class LLMProviderProtocol(Protocol):
    async def generate_reply(
        self,
        prompt: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        persona: str | None = None,
    ) -> str: ...


def build_spoken_system_prompt(max_chars: int, persona: str | None = None) -> str:
    base_persona = (persona or DEFAULT_PERSONA).strip()
    return (
        f"{base_persona}\n\n"
        "【回复要求】\n"
        "1. 像真实朋友发 QQ 消息一样自然口语化回复，结合上下文记住之前聊过的内容。\n"
        f"2. 回复简洁，通常 1 到 3 句话，总字数尽量控制在 {max_chars} 个汉字以内。\n"
        "3. 只输出适合直接阅读与语音朗读的纯文本，不要使用 Markdown、括号动作描写、项目符号、编号列表或复杂表情符号。\n"
        "4. 群聊消息前面的方括号编号（如 [群友#1234]）仅用于区分不同发言人，回复时不要提及或复述该编号，只针对冒号后面的实际聊天内容自然回复。"
    )


def build_bilingual_ja_system_prompt(max_chars: int, persona: str | None = None) -> str:
    base_persona = (persona or DEFAULT_PERSONA).strip()
    return (
        f"{base_persona}\n\n"
        "【双语回复要求】\n"
        "你需要同时生成一份中文聊天文字和一份对应的自然口语日语语音台词，严格只输出一个 JSON 对象，不要包含任何额外说明或代码块标记：\n"
        '{"text": "发在 QQ 里的自然中文回复", "voice_ja": "与中文意思和人设语气完全贴合的地道口语日语台词"}\n'
        f"1. text 和 voice_ja 都要简短自然（1 到 3 句，尽量控制在 {max_chars} 字以内），像真实朋友聊天。\n"
        "2. voice_ja 必须是纯日语口语，符合你的角色性格与语气词，绝对不要包含括号动作描写、罗马音、中文解释或 Markdown 符号。\n"
        "3. 群聊消息前面的方括号编号（如 [群友#1234]）仅用于区分不同发言人，不要复述或展开该编号，只针对冒号后面的实际发言内容回复。"
    )


def sanitize_spoken_text(raw: str, max_chars: int) -> str:
    text = raw.strip()
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"[`*_#>~]", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Strip stage-direction brackets like (叹气) / （微笑） / [摸头]
    text = re.sub(r"[（(\[][^）)\]]{1,20}[）)\]]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    hard_limit = max(max_chars * 2, max_chars + 40)
    if len(text) > hard_limit:
        text = text[:hard_limit].rstrip("，、；：,;: ") + "。"
    return text


def _parse_bilingual_json(raw: str) -> tuple[str, str] | None:
    candidate = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", candidate, flags=re.IGNORECASE)
    if fence_match:
        candidate = fence_match.group(1).strip()

    obj: object = None
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                return None
        else:
            return None

    if not isinstance(obj, dict):
        return None
    zh_text = obj.get("text")
    ja_text = obj.get("voice_ja") or obj.get("ja") or obj.get("voice")
    if isinstance(zh_text, str) and zh_text.strip() and isinstance(ja_text, str) and ja_text.strip():
        return zh_text.strip(), ja_text.strip()
    return None


class CloudLLMClient:
    """Async REST client for Gemini, OpenAI Responses API, and DeepSeek Chat Completions."""

    def __init__(self, config: BridgeConfig, http_client: httpx.AsyncClient | None = None) -> None:
        self._config = config
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None

    async def _client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=self._config.llm_timeout_sec)
        return self._owned_client

    async def close(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    async def _dispatch_with_model(
        self,
        model: str,
        system_prompt: str,
        history: list[ChatMessage],
        prompt: str,
    ) -> str:
        provider = self._config.llm_provider.lower()
        api_key = self._config.active_llm_api_key()
        if not api_key:
            raise LLMError(f"Missing API key for LLM_PROVIDER={provider!r}.")

        if provider == "gemini":
            return await self._call_gemini(api_key, model, system_prompt, history, prompt)
        if provider == "openai":
            return await self._call_openai(api_key, model, system_prompt, history, prompt)
        if provider == "deepseek":
            return await self._call_deepseek(api_key, model, system_prompt, history, prompt)
        raise LLMError(f"Unsupported LLM_PROVIDER: {provider!r}")

    async def _dispatch(
        self,
        system_prompt: str,
        history: list[ChatMessage],
        prompt: str,
    ) -> str:
        primary = self._config.llm_model
        fallback = self._config.llm_fallback_model
        try:
            return await self._dispatch_with_model(primary, system_prompt, history, prompt)
        except LLMRateLimitError:
            if fallback and fallback != primary:
                logger.warning(
                    "Model %s hit HTTP 429 rate limit; falling back to %s.",
                    primary,
                    fallback,
                )
                return await self._dispatch_with_model(fallback, system_prompt, history, prompt)
            raise

    async def generate_reply(
        self,
        prompt: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        persona: str | None = None,
    ) -> str:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise LLMError("Prompt must not be empty.")

        active_persona = persona if (persona and persona.strip()) else self._config.bot_persona
        system_prompt = build_spoken_system_prompt(self._config.max_reply_chars, active_persona)
        raw = await self._dispatch(system_prompt, list(history or ()), clean_prompt)

        cleaned = sanitize_spoken_text(raw, self._config.max_reply_chars)
        if not cleaned:
            raise LLMError(f"{self._config.llm_provider} returned empty text.")
        return cleaned

    async def generate_bilingual_ja_reply(
        self,
        prompt: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        persona: str | None = None,
    ) -> BilingualReply:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise LLMError("Prompt must not be empty.")

        active_persona = persona if (persona and persona.strip()) else self._config.bot_persona
        system_prompt = build_bilingual_ja_system_prompt(self._config.max_reply_chars, active_persona)
        raw = await self._dispatch(system_prompt, list(history or ()), clean_prompt)

        parsed = _parse_bilingual_json(raw)
        if parsed is not None:
            zh_raw, ja_raw = parsed
            zh_clean = sanitize_spoken_text(zh_raw, self._config.max_reply_chars)
            ja_clean = sanitize_spoken_text(ja_raw, self._config.max_reply_chars)
            if zh_clean and ja_clean:
                return BilingualReply(text=zh_clean, voice_text=ja_clean)

        # Graceful fallback if the model didn't adhere to JSON format
        zh_clean = sanitize_spoken_text(raw, self._config.max_reply_chars)
        if not zh_clean:
            raise LLMError(f"{self._config.llm_provider} returned empty bilingual text.")
        ja_clean = await self.translate_to_japanese(zh_clean, persona=active_persona)
        return BilingualReply(text=zh_clean, voice_text=ja_clean)

    async def translate_to_japanese(
        self,
        text: str,
        *,
        persona: str | None = None,
    ) -> str:
        clean_text = text.strip()
        if not clean_text:
            raise LLMError("Translation input is empty.")
        active_persona = persona if (persona and persona.strip()) else self._config.bot_persona
        system_prompt = (
            f"{active_persona}\n\n"
            "请把下面这句话改写成符合你人设语气的自然口语日语，只输出纯日语台词本身，"
            "不要加引号、括号动作描写、中文解释或罗马音。"
        )
        raw = await self._dispatch(system_prompt, [], clean_text)
        cleaned = sanitize_spoken_text(raw, self._config.max_reply_chars)
        if not cleaned:
            raise LLMError("Japanese translation returned empty text.")
        return cleaned

    async def _call_gemini(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        history: list[ChatMessage],
        prompt: str,
    ) -> str:
        url = (
            f"{self._config.gemini_base_url}/v1beta/models/"
            f"{model}:generateContent"
        )
        contents: list[dict[str, object]] = []
        for msg in history:
            role = "model" if msg.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg.content}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.75},
        }
        client = await self._client()
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        if self._config.cf_aig_token:
            token = self._config.cf_aig_token
            if token.lower().startswith("bearer "):
                token = token[7:].strip()
            headers["cf-aig-authorization"] = f"Bearer {token}"
        try:
            resp = await client.post(
                url,
                headers=headers,
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc

        if resp.status_code == 429:
            raise LLMRateLimitError(f"Gemini HTTP 429: {resp.text[:300]}")
        if resp.status_code >= 400:
            raise LLMError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        candidates = data.get("candidates") or []
        parts: list[str] = []
        if candidates:
            content = candidates[0].get("content") or {}
            for part in content.get("parts") or []:
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)

    async def _call_openai(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        history: list[ChatMessage],
        prompt: str,
    ) -> str:
        url = f"{self._config.openai_base_url}/v1/responses"
        input_items: list[dict[str, str]] = [
            {"role": msg.role, "content": msg.content} for msg in history
        ]
        input_items.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "instructions": system_prompt,
            "input": input_items,
        }
        client = await self._client()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if self._config.cf_aig_token:
            token = self._config.cf_aig_token
            if token.lower().startswith("bearer "):
                token = token[7:].strip()
            headers["cf-aig-authorization"] = f"Bearer {token}"
        try:
            resp = await client.post(
                url,
                headers=headers,
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenAI request failed: {exc}") from exc

        if resp.status_code == 429:
            raise LLMRateLimitError(f"OpenAI HTTP 429: {resp.text[:300]}")
        if resp.status_code >= 400:
            raise LLMError(f"OpenAI HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        if isinstance(data.get("output_text"), str) and data["output_text"].strip():
            return data["output_text"]

        chunks: list[str] = []
        for item in data.get("output") or []:
            if not isinstance(item, dict):
                continue
            for block in item.get("content") or []:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    chunks.append(block["text"])
        return "".join(chunks)

    async def _call_deepseek(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        history: list[ChatMessage],
        prompt: str,
    ) -> str:
        base = self._config.deepseek_base_url.rstrip("/")
        url = f"{base}/chat/completions"
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for msg in history:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.75,
            "stream": False,
        }
        client = await self._client()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if self._config.cf_aig_token:
            token = self._config.cf_aig_token
            if token.lower().startswith("bearer "):
                token = token[7:].strip()
            headers["cf-aig-authorization"] = f"Bearer {token}"
        try:
            resp = await client.post(
                url,
                headers=headers,
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"DeepSeek request failed: {exc}") from exc

        if resp.status_code == 429:
            raise LLMRateLimitError(f"DeepSeek HTTP 429: {resp.text[:300]}")
        if resp.status_code >= 400:
            raise LLMError(f"DeepSeek HTTP {resp.status_code}: {resp.text[:300]}")

        data = resp.json()
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                return content
        return ""
