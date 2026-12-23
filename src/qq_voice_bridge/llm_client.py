from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import logging
import re
import socket
from contextvars import ContextVar
from typing import Any, Collection, Protocol, Sequence
from urllib.parse import urljoin, urlsplit

import aiohttp
import httpx
from yarl import URL

# Keep the existing llm_client import surface for callers.
from ._health_stats import HealthStats
from ._llm_budget import UsageReport, estimate_tokens, parse_usage
from ._llm_resilience import ErrorCategory, mark_llm_submitted
from ._llm_prompts import (
    _ANSI_ESCAPE_RE,
    _AUTH_SCHEME_RE,
    _AUTH_VALUE_RE,
    _KANA_RE,
    _STICKER_TAG_RE,
    _build_summary_prompts,
    _build_translation_prompts,
    _contains_japanese_kana,
    _parse_bilingual_json,
    build_bilingual_ja_system_prompt,
    build_spoken_system_prompt,
    extract_sticker_tag,
    sanitize_error_detail,
    sanitize_spoken_text,
    sanitize_summary_text,
)
from ._vision_media import (
    _EXT_TO_MIME,
    _IMAGE_REDIRECT_STATUSES,
    _MAX_IMAGE_REDIRECTS,
    _PinnedImageResolver,
    _VisionImageError,
    _download_vision_image,
    _require_public_image_ip,
    _validate_image_target,
    download_images_for_vision,
)
from .config import BridgeConfig, DEFAULT_PERSONA
from .models import BilingualReply, ChatMessage, ImageAttachment
from .stickers import detect_image_extension
from .tts_client import EMOTION_LABELS_ZH, normalize_voice_emotion, remaining_generation_time

logger = logging.getLogger(__name__)
_usage_sink: ContextVar[list[UsageReport] | None] = ContextVar("cloud_usage_sink", default=None)
MAX_LLM_RESPONSE_BYTES = 2 * 1024 * 1024


class LLMError(RuntimeError):
    """Raised when cloud LLM text generation fails."""

    def __init__(
        self, message: str, *, secrets: Sequence[str] = (),
        error_kind: ErrorCategory | None = None, committed: bool | None = None,
        submitted: bool = False,
    ) -> None:
        super().__init__(sanitize_error_detail(message, secrets=secrets))
        self.error_kind = error_kind
        self.committed = committed
        self.submitted = submitted


class LLMRetryableError(LLMError):
    """Raised when the cloud LLM provider hits a transient error (429 / 5xx / timeout)."""


class LLMRateLimitError(LLMRetryableError):
    """Raised when the cloud LLM provider responds with HTTP 429."""


def _check_http_response(
    status: int,
    detail: str,
    provider: str,
    *,
    secrets: Sequence[str],
    retry_server_errors: bool = False,
) -> None:
    if status < 400:
        return
    error_type: type[LLMError] = LLMError
    kind = ErrorCategory.INVALID_REQUEST if status < 500 else ErrorCategory.UNKNOWN_OUTCOME
    lowered = detail.casefold()
    if status == 429 or (status in {402, 403} and "quota" in lowered):
        exhausted = (
            any(code in lowered for code in ("insufficient_quota", "billing_hard_limit", "quota_exhausted"))
            or (
                any(marker in lowered for marker in ("quota exceeded", "billing", "quota_limit"))
                and not any(marker in lowered for marker in (
                    "per minute", "per second", "ratelimit", "rate_limit", "rate limit",
                    "requestsperminute", "tokensperminute",
                ))
            )
        )
        kind = ErrorCategory.QUOTA_EXHAUSTED if exhausted or status == 402 else ErrorCategory.RATE_LIMITED
        error_type = LLMRateLimitError if status == 429 else LLMError
    elif status == 404 or "model_not_found" in lowered:
        kind = ErrorCategory.MODEL_UNAVAILABLE
    elif status >= 500 and retry_server_errors:
        error_type = LLMRetryableError
        # Preserve legacy fallback for an explicit service-unavailable rejection.
        # A bare status or an ambiguous upstream error still has unknown outcome.
        if status == 503 and re.fullmatch(
            r"(?:service|upstream|server|model) (?:unavailable|busy|overloaded)", lowered.strip(),
        ):
            kind = ErrorCategory.MODEL_UNAVAILABLE
    raise error_type(f"{provider} HTTP {status}: {detail}", secrets=secrets,
                     error_kind=kind, committed=kind == ErrorCategory.UNKNOWN_OUTCOME, submitted=True)


async def _post_llm_json(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    provider: str,
    api_key: str,
    *,
    retry_server_errors: bool = False,
) -> dict[str, Any]:
    headers = {**headers, "Accept-Encoding": "identity"}
    secrets = (api_key, headers.get("cf-aig-authorization", "").removeprefix("Bearer "))
    try:
        mark_llm_submitted()
        async with client.stream("POST", url, headers=headers, json=payload) as response:
            def reject(detail: str) -> None:
                _check_http_response(
                    response.status_code, detail, provider,
                    secrets=secrets, retry_server_errors=retry_server_errors,
                )
                raise LLMError(f"{provider}: {detail}", error_kind=ErrorCategory.UNKNOWN_OUTCOME, committed=True)

            # Avoid decompression before applying the byte budget.
            if response.headers.get("Content-Encoding", "identity").strip().lower() != "identity":
                reject("unsupported response encoding")
            declared = response.headers.get("Content-Length", "")
            if len(declared) <= 20 and declared.isascii() and declared.isdecimal():
                if int(declared) > MAX_LLM_RESPONSE_BYTES:
                    reject("response exceeds byte limit")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > MAX_LLM_RESPONSE_BYTES:
                    reject("response exceeds byte limit")
                body.extend(chunk)
            _check_http_response(
                response.status_code, body.decode(response.encoding or "utf-8", errors="replace")
                if response.is_error else "", provider,
                secrets=secrets, retry_server_errors=retry_server_errors,
            )
    except httpx.HTTPError as exc:
        error_type = LLMRetryableError if retry_server_errors else LLMError
        pre_submit = isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
        raise error_type(
            f"{provider} request failed: {type(exc).__name__}",
            error_kind=ErrorCategory.NETWORK if pre_submit else ErrorCategory.UNKNOWN_OUTCOME,
            committed=not pre_submit,
        ) from None

    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise LLMError(f"{provider} returned invalid JSON.") from None
    if not isinstance(data, dict):
        raise LLMError(f"{provider} returned an invalid response.")
    sink = _usage_sink.get()
    if sink is not None:
        usage = parse_usage(data, provider.lower())
        if usage is not None:
            sink.append(usage)
    return data


class LLMProviderProtocol(Protocol):
    async def generate_reply(
        self,
        prompt: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        persona: str | None = None,
    ) -> str: ...


class CloudLLMClient:
    """Async REST client for Gemini, OpenAI Responses API, and DeepSeek Chat Completions."""

    def __init__(
        self, config: BridgeConfig, http_client: httpx.AsyncClient | None = None,
        *, health_stats: HealthStats | None = None,
    ) -> None:
        self._health_stats = health_stats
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

    @staticmethod
    def _trim_context_budget(
        system_prompt: str,
        history: list[ChatMessage],
        prompt: str,
        max_context_chars: int,
    ) -> tuple[list[ChatMessage], str]:
        """Bound per-turn input context characters, preserving current prompt and newest complete turns."""
        budget = max(1000, int(max_context_chars))
        sys_len = len(system_prompt)
        remaining = max(512, budget - min(sys_len, budget // 2))
        trimmed_prompt = prompt
        if len(trimmed_prompt) > remaining:
            trimmed_prompt = trimmed_prompt[: remaining - 1].rstrip() + "…"
        hist_budget = remaining - len(trimmed_prompt)
        if not history or hist_budget <= 0:
            return [], trimmed_prompt
        kept_rev: list[ChatMessage] = []
        used = 0
        for msg in reversed(history):
            msg_len = len(msg.content)
            if used + msg_len > hist_budget:
                break
            kept_rev.append(msg)
            used += msg_len
        kept = list(reversed(kept_rev))
        # Avoid starting trimmed history with an orphan assistant turn if we dropped its user message.
        while kept and kept[0].role == "assistant" and len(kept) < len(history):
            kept.pop(0)
        return kept, trimmed_prompt

    async def _dispatch_with_model(
        self,
        model: str,
        system_prompt: str,
        history: list[ChatMessage],
        prompt: str,
        images: Sequence[ImageAttachment] | None = None,
        temperature: float = 0.75,
        max_output_tokens: int | None = None,
    ) -> str:
        provider = self._config.llm_provider.lower()
        api_key = self._config.active_llm_api_key()
        if not api_key:
            raise LLMError(f"Missing API key for LLM_PROVIDER={provider!r}.",
                           error_kind=ErrorCategory.INVALID_REQUEST, committed=False)

        eff_max_tokens = (
            max(64, int(max_output_tokens))
            if max_output_tokens is not None
            else self._config.llm_max_output_tokens
        )
        if provider == "gemini":
            return await self._call_gemini(
                api_key,
                model,
                system_prompt,
                history,
                prompt,
                images=images,
                temperature=temperature,
                max_output_tokens=eff_max_tokens,
            )
        if provider == "openai":
            return await self._call_openai(
                api_key,
                model,
                system_prompt,
                history,
                prompt,
                max_output_tokens=eff_max_tokens,
            )
        if provider == "deepseek":
            return await self._call_deepseek(
                api_key,
                model,
                system_prompt,
                history,
                prompt,
                temperature=temperature,
                max_output_tokens=eff_max_tokens,
            )
        raise LLMError(f"Unsupported LLM_PROVIDER: {provider!r}")

    async def complete_with_meta(
        self, system_prompt: str, prompt: str, *, history: Sequence[ChatMessage] = (),
        images: Sequence[ImageAttachment] = (), temperature: float = 0.75,
        max_output_tokens: int | None = None,
    ) -> tuple[str, UsageReport]:
        """Run exactly one model attempt with task-local response usage."""
        reports: list[UsageReport] = []
        token = _usage_sink.set(reports)
        try:
            text = await self._dispatch_with_model(
                self._config.llm_model, system_prompt, list(history), prompt, images=images,
                temperature=temperature, max_output_tokens=max_output_tokens,
            )
        except Exception as exc:
            if self._health_stats:
                self._health_stats.record("llm_failure", type(exc).__name__)
            raise
        finally:
            _usage_sink.reset(token)
        if self._health_stats:
            self._health_stats.record("llm_success" if text.strip() else "llm_failure")
        if reports:
            return text, reports[0]
        return text, UsageReport(
            estimate_tokens(system_prompt) + estimate_tokens(prompt)
            + sum(estimate_tokens(message.content) for message in history) + 1024 * len(images),
            estimate_tokens(text), source="estimated", cache_source="estimated",
        )

    async def _dispatch(
        self,
        system_prompt: str,
        history: list[ChatMessage],
        prompt: str,
        images: Sequence[ImageAttachment] | None = None,
        temperature: float = 0.75,
        max_output_tokens: int | None = None,
    ) -> str:
        primary = self._config.llm_model
        fallback = self._config.llm_fallback_model
        bounded_history, bounded_prompt = self._trim_context_budget(
            system_prompt, history, prompt, self._config.llm_max_context_chars,
        )

        async def attempt(model: str) -> str:
            try:
                async with asyncio.timeout(remaining_generation_time(self._config.llm_timeout_sec)):
                    result = await self._dispatch_with_model(
                        model,
                        system_prompt,
                        bounded_history,
                        bounded_prompt,
                        images=images,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                    )
            except TimeoutError as exc:
                if self._health_stats:
                    self._health_stats.record("llm_failure", "model request timed out")
                raise LLMRetryableError("model request timed out",
                                        error_kind=ErrorCategory.UNKNOWN_OUTCOME, committed=True) from exc
            except Exception as exc:
                if self._health_stats:
                    self._health_stats.record("llm_failure", str(exc))
                raise
            if self._health_stats:
                self._health_stats.record("llm_success")
            return result

        try:
            return await attempt(primary)
        except LLMRetryableError as exc:
            if exc.committed or not fallback or fallback == primary:
                raise
            remaining_generation_time(self._config.llm_timeout_sec)
            logger.warning("Model %s failed (%s); falling back to %s.", primary, exc, fallback)
            if self._health_stats:
                self._health_stats.record("fallback")
            return await attempt(fallback)

    async def generate_reply(
        self,
        prompt: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        persona: str | None = None,
    ) -> str:
        text, _ = await self.generate_reply_with_sticker(
            prompt, history=history, persona=persona, sticker_categories=None
        )
        return text

    async def generate_reply_with_sticker(
        self,
        prompt: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        persona: str | None = None,
        sticker_categories: Sequence[str] | None = None,
        images: Sequence[ImageAttachment] | None = None,
    ) -> tuple[str, str | None]:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise LLMError("Prompt must not be empty.")

        active_persona = persona if (persona and persona.strip()) else self._config.bot_persona
        system_prompt = build_spoken_system_prompt(
            self._config.max_reply_chars,
            active_persona,
            sticker_categories=sticker_categories,
        )
        raw = await self._dispatch(system_prompt, list(history or ()), clean_prompt, images=images)

        without_tag, sticker = extract_sticker_tag(raw, sticker_categories)
        cleaned = sanitize_spoken_text(without_tag, self._config.max_reply_chars)
        if not cleaned:
            if sticker and sticker_categories:
                return "", sticker
            raise LLMError(f"{self._config.llm_provider} returned empty text.")
        return cleaned, sticker

    async def generate_bilingual_ja_reply(
        self,
        prompt: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        persona: str | None = None,
        images: Sequence[ImageAttachment] | None = None,
        voice_emotions: Sequence[str] | None = None,
    ) -> BilingualReply:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise LLMError("Prompt must not be empty.")

        active_persona = persona if (persona and persona.strip()) else self._config.bot_persona
        system_prompt = build_bilingual_ja_system_prompt(
            self._config.max_reply_chars,
            active_persona,
            voice_emotions=voice_emotions,
        )
        raw = await self._dispatch(system_prompt, list(history or ()), clean_prompt, images=images)

        parsed = _parse_bilingual_json(raw)
        if parsed is not None:
            zh_raw, ja_raw, raw_emo = parsed
            zh_clean = sanitize_spoken_text(zh_raw, self._config.max_reply_chars)
            ja_clean = sanitize_spoken_text(ja_raw, self._config.max_reply_chars)
            allowed = {e.strip().lower() for e in (voice_emotions or ()) if e.strip()}
            emo = raw_emo if (raw_emo and (not allowed or raw_emo in allowed)) else None
            if zh_clean and ja_clean:
                return BilingualReply(text=zh_clean, voice_text=ja_clean, emotion=emo)

        # Graceful fallback if the model didn't adhere to JSON format
        zh_clean = sanitize_spoken_text(raw, self._config.max_reply_chars)
        if not zh_clean:
            raise LLMError(f"{self._config.llm_provider} returned empty bilingual text.")
        ja_clean = await self.translate_to_japanese(zh_clean, persona=active_persona)
        return BilingualReply(text=zh_clean, voice_text=ja_clean, emotion=None)

    async def translate_to_japanese(
        self,
        text: str,
        *,
        persona: str | None = None,
    ) -> str:
        clean_text = text.strip()
        if not clean_text:
            raise LLMError("Translation input is empty.")
        if _contains_japanese_kana(clean_text):
            return sanitize_spoken_text(clean_text, max(self._config.max_reply_chars, len(clean_text)))
        system_prompt, wrapped_prompt = _build_translation_prompts(clean_text)
        raw = await self._dispatch(system_prompt, [], wrapped_prompt, temperature=0.2)
        cleaned = sanitize_spoken_text(raw, max(self._config.max_reply_chars, len(clean_text) * 2))
        if not cleaned:
            raise LLMError("Japanese translation returned empty text.")
        return cleaned

    async def summarize_group_chat(
        self,
        transcript: str,
        *,
        scope_label: str = "",
    ) -> str:
        clean_transcript = transcript.strip()
        if not clean_transcript:
            raise LLMError("Summary transcript is empty.")
        system_prompt, wrapped_prompt = _build_summary_prompts(clean_transcript, scope_label)
        raw = await self._dispatch(system_prompt, [], wrapped_prompt, temperature=0.3)
        cleaned = sanitize_summary_text(raw, max_chars=750)
        if not cleaned:
            raise LLMError("Group summary returned empty text.")
        return cleaned

    async def extract_long_term_facts(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Run a lightweight non-conversational completion for background fact extraction."""
        if not system_prompt.strip() or not user_prompt.strip():
            return "[]"
        return await self._dispatch(
            system_prompt,
            [],
            user_prompt,
            temperature=0.2,
        )

    async def _call_gemini(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        history: list[ChatMessage],
        prompt: str,
        images: Sequence[ImageAttachment] | None = None,
        temperature: float = 0.75,
        max_output_tokens: int | None = None,
    ) -> str:
        url = (
            f"{self._config.gemini_base_url}/v1beta/models/"
            f"{model}:generateContent"
        )
        contents: list[dict[str, object]] = []
        for msg in history:
            role = "model" if msg.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg.content}]})
        user_parts: list[dict[str, object]] = [{"text": prompt}]
        if images:
            for img in images:
                user_parts.append(
                    {
                        "inlineData": {
                            "mimeType": img.mime_type,
                            "data": img.data_b64,
                        }
                    }
                )
        contents.append({"role": "user", "parts": user_parts})

        gen_cfg: dict[str, object] = {"temperature": temperature}
        if max_output_tokens is not None:
            gen_cfg["maxOutputTokens"] = max_output_tokens
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        client = await self._client()
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        if self._config.cf_aig_token:
            token = self._config.cf_aig_token
            if token.lower().startswith("bearer "):
                token = token[7:].strip()
            headers["cf-aig-authorization"] = f"Bearer {token}"
        data = await _post_llm_json(
            client, url, headers, payload, "Gemini", api_key, retry_server_errors=True,
        )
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
        max_output_tokens: int | None = None,
    ) -> str:
        url = f"{self._config.openai_base_url}/v1/responses"
        input_items: list[dict[str, str]] = [
            {"role": msg.role, "content": msg.content} for msg in history
        ]
        input_items.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "instructions": system_prompt,
            "input": input_items,
        }
        if max_output_tokens is not None:
            payload["max_output_tokens"] = max_output_tokens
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
        data = await _post_llm_json(
            client, url, headers, payload, "OpenAI", api_key, retry_server_errors=True,
        )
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
        temperature: float = 0.75,
        max_output_tokens: int | None = None,
    ) -> str:
        base = self._config.deepseek_base_url.rstrip("/")
        url = f"{base}/chat/completions"
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for msg in history:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if max_output_tokens is not None:
            payload["max_tokens"] = max_output_tokens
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
        data = await _post_llm_json(
            client, url, headers, payload, "DeepSeek", api_key, retry_server_errors=True,
        )
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                return content
        return ""
