from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from ._media_temp import TempMediaManager
from .stickers import detect_image_extension

logger = logging.getLogger(__name__)

VALID_IMAGE_GEN_PROVIDERS: frozenset[str] = frozenset({"openai", "gemini"})
VALID_IMAGE_GEN_SCOPES: frozenset[str] = frozenset({"owner_only", "group_opt_in"})
MAX_IMAGE_GEN_BYTES = 8 * 1024 * 1024
MAX_IMAGE_GEN_PROMPT_CHARS = 500
ALLOWED_GENERATED_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".webp"})
LOOPBACK_IMAGE_GEN_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_URL_PORTS: dict[str, int] = {"http": 80, "https": 443}


def validate_image_gen_base_url(url: str) -> str:
    """Validate a custom image generation base URL and return it stripped.

    Only https:// is accepted, except for explicit loopback hosts which may use
    http://. Raises ValueError for malformed or unsafe URLs.
    """
    raw = str(url or "").strip()
    if not raw:
        return ""
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ValueError(
            "IMAGE_GEN_BASE_URL must not contain whitespace or control characters."
        )
    try:
        parts = urlsplit(raw)
    except ValueError:
        raise ValueError("IMAGE_GEN_BASE_URL is not a valid URL.") from None
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_URL_PORTS:
        raise ValueError("IMAGE_GEN_BASE_URL must use https:// (http:// only for loopback).")
    if parts.username is not None or parts.password is not None:
        raise ValueError("IMAGE_GEN_BASE_URL must not include credentials.")
    try:
        host = (parts.hostname or "").lower()
        _ = parts.port
    except ValueError:
        raise ValueError("IMAGE_GEN_BASE_URL has an invalid host or port.") from None
    if not host:
        raise ValueError("IMAGE_GEN_BASE_URL must include a host.")
    if scheme == "http" and host not in LOOPBACK_IMAGE_GEN_HOSTS:
        raise ValueError("IMAGE_GEN_BASE_URL must use https:// (http:// only for loopback).")
    return raw


def image_gen_base_url_origin(url: str) -> tuple[str, str, int] | None:
    """Return (scheme, host, effective_port) for a valid base URL, else None."""
    raw = str(url or "").strip()
    if not raw:
        return None
    try:
        validate_image_gen_base_url(raw)
    except ValueError:
        return None
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port or _DEFAULT_URL_PORTS[scheme]
    return scheme, host, port


def _has_control_chars(value: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" for ch in value)


# httpx/httpcore log the full request URL (including query tokens) and may log
# headers or exceptions even on error responses. Suppress those logs only while
# an image generation request is in flight.
_image_gen_request = ContextVar("image_gen_request", default=False)


class _ImageGenRequestLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not _image_gen_request.get():
            return True
        name = record.name
        return not (
            name == "httpx"
            or name.startswith("httpx.")
            or name == "httpcore"
            or name.startswith("httpcore.")
        )


_IMAGE_GEN_LOG_FILTER = _ImageGenRequestLogFilter()


def _install_image_gen_log_filters() -> None:
    bases = ("httpx", "httpcore")
    targets: list[logging.Logger] = []
    for name, obj in list(logging.root.manager.loggerDict.items()):
        if isinstance(obj, logging.Logger) and any(
            name == base or name.startswith(base + ".") for base in bases
        ):
            targets.append(obj)
    for base in bases:
        targets.append(logging.getLogger(base))
    for target in targets:
        if _IMAGE_GEN_LOG_FILTER not in target.filters:
            target.addFilter(_IMAGE_GEN_LOG_FILTER)
    # Handlers receive records from child loggers created after this scan, so
    # also guard root handlers (records from other loggers pass through).
    for handler in list(logging.root.handlers):
        if _IMAGE_GEN_LOG_FILTER not in handler.filters:
            handler.addFilter(_IMAGE_GEN_LOG_FILTER)


_install_image_gen_log_filters()


class ImageGenError(RuntimeError):
    """Raised when controlled image generation fails.

    All messages are sanitized: they never include API keys, request URLs,
    local filesystem paths or raw upstream tracebacks.
    """


class ImageGenRefundableError(ImageGenError):
    """The request was never sent or was rejected before generation."""


def _local_today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _today_fn_for_timezone(timezone_name: str | None) -> Callable[[], str]:
    if not timezone_name:
        return _local_today
    tz: Any
    if timezone_name.strip().upper() in {"UTC", "ETC/UTC", "GMT", "Z"}:
        tz = timezone.utc
    else:
        try:
            tz = ZoneInfo(timezone_name)
        except (ZoneInfoNotFoundError, ValueError, KeyError):
            return _local_today

    def _today() -> str:
        return datetime.now(tz).strftime("%Y-%m-%d")

    return _today


@dataclass
class ImageGenLease:
    """Token returned by :meth:`ImageGenQuotaGuard.acquire`."""

    chat_type: str
    target_id: str
    sender_id: str
    is_owner: bool
    day: str
    prev_cooldown_ts: float | None
    acquired_ts: float
    group_reserved: bool
    released: bool = False
    cooldown_recorded: bool = False


class ImageGenQuotaGuard:
    """Independent daily quota, per-user cooldown and single-flight guard."""

    def __init__(
        self,
        *,
        global_daily_limit: int = 20,
        group_daily_limit: int = 5,
        user_cooldown_sec: float = 60.0,
        max_concurrent: int = 1,
        clock: Callable[[], float] | None = None,
        today_fn: Callable[[], str] | None = None,
        state_path: Path | None = None,
        timezone_name: str | None = None,
    ) -> None:
        self._global_daily_limit = int(global_daily_limit)
        self._group_daily_limit = int(group_daily_limit)
        self._user_cooldown_sec = float(user_cooldown_sec)
        self._max_concurrent = int(max_concurrent)
        self._clock = clock or time.monotonic
        self._today_fn = today_fn or _today_fn_for_timezone(timezone_name)
        self._state_path = Path(state_path) if state_path is not None else None
        self._lock = threading.RLock()
        self._day = self._today_fn()
        self._global_used = 0
        self._group_used: dict[str, int] = {}
        self._in_flight = 0
        self._cooldowns: dict[str, float] = {}
        self._active_senders: dict[str, int] = {}
        self._load_state_locked()

    def _load_state_locked(self) -> None:
        if self._state_path is None:
            return
        try:
            raw = self._state_path.read_text(encoding="utf-8")
        except OSError:
            return
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return
        if not isinstance(data, dict):
            return
        if data.get("day") != self._day:
            return
        global_used = data.get("global_used")
        if (
            isinstance(global_used, bool)
            or not isinstance(global_used, int)
            or global_used < 0
        ):
            return
        group_raw = data.get("group_used", {})
        if not isinstance(group_raw, dict):
            return
        group_used: dict[str, int] = {}
        for key, value in group_raw.items():
            if (
                not isinstance(key, str)
                or not key
                or isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                return
            if value:
                group_used[key] = value
        self._global_used = global_used
        self._group_used = group_used

    def _persist_state_locked(self) -> bool:
        if self._state_path is None:
            return True
        payload = {
            "day": self._day,
            "global_used": self._global_used,
            "group_used": dict(self._group_used),
        }
        tmp_path: Path | None = None
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = (
                self._state_path.parent
                / f".{self._state_path.name}.{uuid.uuid4().hex}.tmp"
            )
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(tmp_path, self._state_path)
            return True
        except OSError as exc:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            logger.warning(
                "Failed to persist image generation quota (%s).", type(exc).__name__
            )
            return False

    def _ensure_day_locked(self) -> bool:
        today = self._today_fn()
        if today > self._day:
            self._day = today
            self._global_used = 0
            self._group_used.clear()
            return True
        # Ignore backwards clock jumps so quota cannot be reset by rollback.
        return False

    def _prune_cooldowns_locked(self, now: float, cooldown: float) -> None:
        ttl = max(float(cooldown), 86400.0)
        stale = [
            sender
            for sender, ts in self._cooldowns.items()
            if now - ts > ttl and self._active_senders.get(sender, 0) <= 0
        ]
        for sender in stale:
            self._cooldowns.pop(sender, None)

    def acquire(
        self,
        *,
        chat_type: str,
        target_id: str,
        sender_id: str,
        is_owner: bool = False,
        global_daily_limit: int | None = None,
        group_daily_limit: int | None = None,
        user_cooldown_sec: float | None = None,
    ) -> tuple[ImageGenLease | None, str]:
        with self._lock:
            day_changed = self._ensure_day_locked()
            cooldown = (
                self._user_cooldown_sec
                if user_cooldown_sec is None
                else float(user_cooldown_sec)
            )
            now = float(self._clock())
            self._prune_cooldowns_locked(now, cooldown)

            if self._in_flight >= self._max_concurrent:
                if day_changed:
                    self._persist_state_locked()
                return None, "当前已有生图任务正在绘制中，请稍后再试。"

            global_limit = (
                self._global_daily_limit
                if global_daily_limit is None
                else int(global_daily_limit)
            )
            if global_limit <= 0 or self._global_used >= global_limit:
                if day_changed:
                    self._persist_state_locked()
                return None, "今日全局生图配额已用完，明天再来试试吧。"

            chat = str(chat_type or "").strip().lower()
            target = str(target_id or "").strip()
            sender = str(sender_id or "").strip()
            is_group = chat == "group"

            group_limit = (
                self._group_daily_limit
                if group_daily_limit is None
                else int(group_daily_limit)
            )
            if is_group and (
                group_limit <= 0 or self._group_used.get(target, 0) >= group_limit
            ):
                if day_changed:
                    self._persist_state_locked()
                return None, "本群今日生图配额已用完，明天再来试试吧。"

            if not is_owner and cooldown > 0 and sender:
                last = self._cooldowns.get(sender)
                if last is not None:
                    remaining = cooldown - (now - last)
                    if remaining > 0:
                        seconds = max(1, int(math.ceil(remaining)))
                        if day_changed:
                            self._persist_state_locked()
                        return None, f"生图冷却中，请 {seconds} 秒后再试。"

            self._in_flight += 1
            self._global_used += 1
            if is_group:
                self._group_used[target] = self._group_used.get(target, 0) + 1
            if sender:
                self._active_senders[sender] = self._active_senders.get(sender, 0) + 1
            prev_cooldown = self._cooldowns.get(sender)
            record_cooldown = (not is_owner) and cooldown > 0 and bool(sender)
            if record_cooldown:
                self._cooldowns[sender] = now
            lease = ImageGenLease(
                chat_type=chat,
                target_id=target,
                sender_id=sender,
                is_owner=bool(is_owner),
                day=self._day,
                prev_cooldown_ts=prev_cooldown,
                acquired_ts=now,
                group_reserved=is_group,
                cooldown_recorded=record_cooldown,
            )
            if not self._persist_state_locked():
                self._in_flight = max(0, self._in_flight - 1)
                self._global_used = max(0, self._global_used - 1)
                if is_group:
                    cur = self._group_used.get(target, 0)
                    if cur <= 1:
                        self._group_used.pop(target, None)
                    else:
                        self._group_used[target] = cur - 1
                if sender:
                    rem = self._active_senders.get(sender, 0) - 1
                    if rem > 0:
                        self._active_senders[sender] = rem
                    else:
                        self._active_senders.pop(sender, None)
                if record_cooldown:
                    if prev_cooldown is None:
                        self._cooldowns.pop(sender, None)
                    else:
                        self._cooldowns[sender] = prev_cooldown
                return None, "生图配额状态保存失败，请稍后再试。"
            return lease, ""

    def release(self, lease: ImageGenLease | None, *, success: bool = True) -> None:
        if lease is None:
            return
        with self._lock:
            if lease.released:
                return
            lease.released = True
            day_changed = self._ensure_day_locked()
            self._in_flight = max(0, self._in_flight - 1)
            if lease.sender_id:
                remaining = self._active_senders.get(lease.sender_id, 0) - 1
                if remaining > 0:
                    self._active_senders[lease.sender_id] = remaining
                else:
                    self._active_senders.pop(lease.sender_id, None)
            counts_changed = False
            if not success:
                if lease.day == self._day:
                    self._global_used = max(0, self._global_used - 1)
                    if lease.group_reserved:
                        current = self._group_used.get(lease.target_id, 0)
                        if current <= 1:
                            self._group_used.pop(lease.target_id, None)
                        else:
                            self._group_used[lease.target_id] = current - 1
                    counts_changed = True
                if (
                    lease.cooldown_recorded
                    and self._cooldowns.get(lease.sender_id) == lease.acquired_ts
                ):
                    if lease.prev_cooldown_ts is None:
                        self._cooldowns.pop(lease.sender_id, None)
                    else:
                        self._cooldowns[lease.sender_id] = lease.prev_cooldown_ts
            self._prune_cooldowns_locked(float(self._clock()), self._user_cooldown_sec)
            if counts_changed or day_changed:
                self._persist_state_locked()

    def snapshot(
        self,
        *,
        global_daily_limit: int | None = None,
        group_daily_limit: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._ensure_day_locked()
            global_limit = (
                self._global_daily_limit
                if global_daily_limit is None
                else int(global_daily_limit)
            )
            # Kept in the signature for admin console callers; the snapshot shape is fixed.
            del group_daily_limit
            return {
                "day": self._day,
                "global_used": self._global_used,
                "global_limit": global_limit,
                "in_flight": self._in_flight,
                "group_used": dict(self._group_used),
            }


class ImageGenClient:
    """Dual-protocol (OpenAI Images / Gemini generateContent) image generation client."""

    def __init__(
        self,
        *,
        provider: str = "openai",
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        size: str = "1024x1024",
        timeout_sec: float = 45.0,
        max_bytes: int = MAX_IMAGE_GEN_BYTES,
        max_prompt_chars: int = MAX_IMAGE_GEN_PROMPT_CHARS,
        outbox_dir: Path = Path("./data/outbox"),
        cf_aig_token: str = "",
        http_client: httpx.AsyncClient | None = None,
        temp_manager: TempMediaManager | None = None,
    ) -> None:
        self._provider = str(provider or "").strip().lower()
        self._api_key = str(api_key or "").strip()
        self._base_url = str(base_url or "").strip()
        self._model = str(model or "").strip()
        self._size = str(size or "1024x1024").strip() or "1024x1024"
        self._timeout_sec = float(timeout_sec)
        self._max_bytes = int(max_bytes)
        self._max_prompt_chars = int(max_prompt_chars)
        self._outbox_dir = Path(outbox_dir)
        self._cf_aig_token = str(cf_aig_token or "").strip()
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None
        self._temp_manager = (
            temp_manager
            if temp_manager is not None
            else TempMediaManager(self._outbox_dir)
        )

    @property
    def temp_manager(self) -> TempMediaManager:
        return self._temp_manager

    def clean_prompt(self, raw: str) -> str:
        text = str(raw or "")
        filtered = "".join(
            " " if unicodedata.category(ch) == "Cc" else ch for ch in text
        )
        cleaned = re.sub(r"\s+", " ", filtered).strip()
        if not cleaned:
            raise ImageGenRefundableError("Image prompt is empty.") from None
        if len(cleaned) > self._max_prompt_chars:
            raise ImageGenRefundableError(
                f"Image prompt is too long (max {self._max_prompt_chars} characters)."
            ) from None
        return cleaned

    async def _client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            self._owned_client = httpx.AsyncClient(timeout=self._timeout_sec)
        return self._owned_client

    async def close(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    def _openai_url(self) -> str:
        base = (self._base_url or "https://api.openai.com").rstrip("/")
        if base.endswith("/v1"):
            return f"{base}/images/generations"
        return f"{base}/v1/images/generations"

    def _gemini_url(self) -> str:
        base = (self._base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        return f"{base}/v1beta/models/{self._model}:generateContent"

    def _request_headers(self, *, provider: str) -> dict[str, str]:
        if _has_control_chars(self._api_key):
            raise ImageGenRefundableError("Image generation API key contains invalid characters.") from None
        if _has_control_chars(self._cf_aig_token):
            raise ImageGenRefundableError("Image generation token contains invalid characters.") from None
        if provider == "openai":
            headers = {"Authorization": f"Bearer {self._api_key}"}
        else:
            headers = {"x-goog-api-key": self._api_key}
        headers["Content-Type"] = "application/json"
        headers["Accept-Encoding"] = "identity"
        if self._cf_aig_token:
            headers["cf-aig-authorization"] = f"Bearer {self._cf_aig_token}"
        return headers

    async def _post_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
    ) -> Any:
        # Base64 inflates payloads by ~4/3; cap the raw HTTP body accordingly.
        response_limit = int(self._max_bytes * 1.4) + 65536
        try:
            request = client.build_request(
                "POST", url, headers=headers, json=payload, timeout=self._timeout_sec,
            )
        except (httpx.InvalidURL, ValueError):
            raise ImageGenRefundableError("Invalid image generation request.") from None
        try:
            resp = await client.send(request, stream=True, follow_redirects=False)
        except (httpx.ConnectTimeout, httpx.PoolTimeout):
            raise ImageGenRefundableError("Image generation request timed out.") from None
        except httpx.ConnectError:
            raise ImageGenRefundableError("Image generation request failed.") from None
        try:
            if resp.status_code == 401:
                raise ImageGenRefundableError("Image generation backend rejected authentication.")
            if resp.status_code != 200:
                raise ImageGenError(
                    f"Image generation backend returned HTTP {resp.status_code}."
                ) from None
            if resp.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise ImageGenError("Unsupported image response encoding.") from None
            declared = resp.headers.get("Content-Length")
            if declared is not None:
                try:
                    if int(declared) > response_limit:
                        raise ImageGenError(
                            "Image generation response too large."
                        ) from None
                except ValueError:
                    pass
            body = bytearray()
            async for chunk in resp.aiter_bytes():
                if len(body) + len(chunk) > response_limit:
                    raise ImageGenError("Image generation response too large.") from None
                body.extend(chunk)
        finally:
            await resp.aclose()
        try:
            return json.loads(bytes(body))
        except (ValueError, UnicodeDecodeError):
            raise ImageGenError("Image generation backend returned invalid JSON.") from None

    async def _request_openai(self, client: httpx.AsyncClient, prompt: str) -> str:
        payload: dict[str, object] = {
            "model": self._model,
            "prompt": prompt,
            "n": 1,
            "size": self._size,
            "response_format": "b64_json",
        }
        data = await self._post_json(
            client,
            self._openai_url(),
            self._request_headers(provider="openai"),
            payload,
        )
        items = data.get("data") if isinstance(data, dict) else None
        first = items[0] if isinstance(items, list) and items else None
        b64 = first.get("b64_json") if isinstance(first, dict) else None
        if not isinstance(b64, str) or not b64.strip():
            raise ImageGenError(
                "Image generation backend did not return inline image data."
            ) from None
        return b64

    async def _request_gemini(self, client: httpx.AsyncClient, prompt: str) -> str:
        payload: dict[str, object] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["IMAGE"]},
        }
        data = await self._post_json(
            client,
            self._gemini_url(),
            self._request_headers(provider="gemini"),
            payload,
        )
        candidates = data.get("candidates") if isinstance(data, dict) else None
        first = candidates[0] if isinstance(candidates, list) and candidates else None
        content = first.get("content") if isinstance(first, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if isinstance(parts, list):
            for part in parts:
                if not isinstance(part, dict):
                    continue
                inline = part.get("inlineData")
                if not isinstance(inline, dict):
                    inline = part.get("inline_data")
                if not isinstance(inline, dict):
                    continue
                b64 = inline.get("data")
                if isinstance(b64, str) and b64.strip():
                    return b64
        raise ImageGenError(
            "Image generation backend did not return inline image data."
        ) from None

    async def generate_bytes(self, prompt: str) -> tuple[bytes, str]:
        clean = self.clean_prompt(prompt)
        provider = self._provider
        if provider not in VALID_IMAGE_GEN_PROVIDERS:
            raise ImageGenRefundableError("Unsupported image generation provider.") from None
        if not self._api_key or not self._model:
            raise ImageGenRefundableError("Image generation backend is not configured.") from None
        if self._base_url:
            try:
                validate_image_gen_base_url(self._base_url)
            except ValueError:
                raise ImageGenRefundableError("Image generation base URL is invalid.") from None

        _install_image_gen_log_filters()
        token = _image_gen_request.set(True)
        try:
            client = await self._client()
            async with asyncio.timeout(self._timeout_sec):
                if provider == "openai":
                    raw_b64 = await self._request_openai(client, clean)
                else:
                    raw_b64 = await self._request_gemini(client, clean)
        except ImageGenError:
            raise
        except (TimeoutError, httpx.TimeoutException):
            raise ImageGenError("Image generation request timed out.") from None
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, OSError):
            raise ImageGenError("Image generation request failed.") from None
        finally:
            _image_gen_request.reset(token)

        compact = re.sub(r"\s+", "", raw_b64)
        try:
            img_bytes = base64.b64decode(compact, validate=True)
        except (binascii.Error, ValueError):
            raise ImageGenError(
                "Image generation backend returned invalid image data."
            ) from None
        if len(img_bytes) > self._max_bytes:
            raise ImageGenError("Generated image exceeds size limit.") from None
        ext = detect_image_extension(img_bytes)
        if ext is None or ext not in ALLOWED_GENERATED_EXTENSIONS:
            raise ImageGenError("Generated image format is not supported.") from None
        return img_bytes, ext

    async def generate_to_file(self, prompt: str) -> Path:
        img_bytes, ext = await self.generate_bytes(prompt)
        return await asyncio.to_thread(self._persist_image_atomic, img_bytes, ext)

    def _persist_image_atomic(self, img_bytes: bytes, ext: str) -> Path:
        tmp_path: Path | None = None
        final_path: Path | None = None
        manager = self._temp_manager
        tmp_leased = False
        final_leased = False
        try:
            outbox = self._outbox_dir.resolve()
            outbox.mkdir(parents=True, exist_ok=True)
            final_path = outbox / f"draw-{uuid.uuid4().hex}{ext}"
            tmp_path = outbox / f".{final_path.name}.tmp"
            manager.acquire(tmp_path)
            tmp_leased = True
            tmp_path.write_bytes(img_bytes)
            manager.acquire(final_path)
            final_leased = True
            os.replace(tmp_path, final_path)
        except OSError:
            if tmp_leased and tmp_path is not None:
                manager.release(tmp_path)
                tmp_leased = False
            if final_leased and final_path is not None:
                manager.release(final_path)
                final_leased = False
            if tmp_path is not None:
                self.cleanup_file(tmp_path)
            raise ImageGenError("Failed to write generated image.") from None
        finally:
            if tmp_leased and tmp_path is not None:
                manager.release(tmp_path)
            if final_leased and final_path is not None:
                manager.release(final_path)
        assert final_path is not None
        return final_path

    def cleanup_file(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to remove generated image (%s).", type(exc).__name__)
