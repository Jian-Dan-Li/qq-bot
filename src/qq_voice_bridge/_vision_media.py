"""Validate, download, and encode images for vision requests."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import logging
import socket
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Collection, Mapping, Sequence
from urllib.parse import urljoin, urlsplit

import aiohttp
from yarl import URL

from .models import ImageAttachment
from .stickers import validate_image_payload

# Keep the established logger name for vision download warnings.
logger = logging.getLogger(f"{__package__}.llm_client")


_EXT_TO_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_IMAGE_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_MAX_IMAGE_REDIRECTS = 3
_VISION_CACHE_TTL_SECONDS = 30.0
_VISION_CACHE_MAX_ENTRIES = 128
_VISION_CACHE_MAX_TOTAL_BYTES = 32 * 1024 * 1024
_VISION_DOWNLOAD_CONCURRENCY = 4


class _VisionImageError(Exception):
    pass


def _require_public_image_ip(address: str) -> None:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        "%" in address
        or not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or (isinstance(ip, ipaddress.IPv6Address) and ip.is_site_local)
    ):
        raise _VisionImageError("non-public image address")


class _PinnedImageResolver(aiohttp.abc.AbstractResolver):
    """Give the connector only the numeric addresses vetted for this URL."""

    def __init__(self, hostname: str, port: int, addresses: list[tuple[int, str]]) -> None:
        self._hostname = hostname
        self._port = port
        self._addresses = addresses

    async def resolve(
        self, host: str, port: int = 0, family: int = socket.AF_INET
    ) -> list[aiohttp.abc.ResolveResult]:
        if host != self._hostname or port != self._port:
            raise OSError("unexpected image connection destination")
        return [
            {
                "hostname": host,
                "host": address,
                "port": port,
                "family": address_family,
                "proto": socket.IPPROTO_TCP,
                "flags": socket.AI_NUMERICHOST,
            }
            for address_family, address in self._addresses
        ]

    async def close(self) -> None:
        pass


async def _validate_image_target(
    raw_url: str, allowed_hosts: Collection[str] | None
) -> tuple[URL, _PinnedImageResolver]:
    url = URL(raw_url)
    hostname = url.raw_host
    port = url.port
    if (
        url.scheme not in {"http", "https"}
        or not hostname
        or "@" in urlsplit(raw_url).netloc
        or url.raw_user is not None
        or url.raw_password is not None
        or not port
    ):
        raise _VisionImageError("invalid image URL")
    if allowed_hosts is not None and hostname.rstrip(".").lower() not in allowed_hosts:
        raise _VisionImageError("image hostname is outside the allowlist")
    # aiohttp bypasses its resolver for IP literals.
    if aiohttp.helpers.is_ip_address(hostname):
        _require_public_image_ip(hostname)
        return url, _PinnedImageResolver(hostname, port, [])

    records = await asyncio.get_running_loop().getaddrinfo(
        hostname, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
    )
    addresses: list[tuple[int, str]] = []
    for family, _, _, _, sockaddr in records:
        address = sockaddr[0]
        _require_public_image_ip(address)
        addresses.append((family, address))
    if not addresses:
        raise _VisionImageError("image hostname has no addresses")
    return url, _PinnedImageResolver(hostname, port, addresses)


@dataclass(frozen=True)
class _DownloadedImage:
    attachment: ImageAttachment
    final_url: str
    visited: tuple[str, ...]
    size: int


@dataclass(frozen=True)
class _CachedVisionImage:
    scope_key: str
    url: str
    result: _DownloadedImage
    expires_at: float


class _VisionDownloadCache:
    """Bounded TTL + single-flight cache keyed strictly by (scope_key, url)."""

    def __init__(
        self,
        *,
        ttl_sec: float = _VISION_CACHE_TTL_SECONDS,
        max_entries: int = _VISION_CACHE_MAX_ENTRIES,
        max_total_bytes: int = _VISION_CACHE_MAX_TOTAL_BYTES,
        concurrency: int = _VISION_DOWNLOAD_CONCURRENCY,
    ) -> None:
        self._ttl = ttl_sec
        self._max_entries = max(0, max_entries)
        self._max_total_bytes = max(0, int(max_total_bytes))
        self._concurrency = max(1, concurrency)
        self._entries: OrderedDict[tuple[str, str], _CachedVisionImage] = OrderedDict()
        self._inflight: dict[tuple[str, str], asyncio.Task] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None

    @property
    def ttl_sec(self) -> float:
        return self._ttl

    def reset(self) -> None:
        self._entries.clear()
        self._inflight.clear()
        self._loop = None
        self._semaphore = None

    def semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._loop is not loop:
            self._semaphore = asyncio.Semaphore(self._concurrency)
            self._loop = loop
        return self._semaphore

    def get(self, key: tuple[str, str], now: float) -> _CachedVisionImage | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expires_at <= now:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return entry

    def put(self, key: tuple[str, str], entry: _CachedVisionImage) -> None:
        if self._max_entries <= 0:
            return
        now = time.monotonic()
        for cached_key, cached in list(self._entries.items()):
            # Compare against the incoming expiry as well so synthetic entries
            # with an arbitrary clock cannot purge one another.
            if cached.expires_at <= now and cached.expires_at < entry.expires_at:
                self._entries.pop(cached_key, None)
        self._entries[key] = entry
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
        total_bytes = sum(cached.result.size for cached in self._entries.values())
        while self._entries and total_bytes > self._max_total_bytes:
            _, evicted = self._entries.popitem(last=False)
            total_bytes -= evicted.result.size

    def inflight(self, key: tuple[str, str]) -> asyncio.Task | None:
        task = self._inflight.get(key)
        if task is None:
            return None
        if task.done() or task.get_loop() is not asyncio.get_running_loop():
            if self._inflight.get(key) is task:
                self._inflight.pop(key, None)
            return None
        return task

    def track(self, key: tuple[str, str], task: asyncio.Task) -> None:
        self._inflight[key] = task

        def _cleanup(done: asyncio.Task) -> None:
            if self._inflight.get(key) is done:
                self._inflight.pop(key, None)

        task.add_done_callback(_cleanup)


_MEDIA_CACHE = _VisionDownloadCache()


def _host_in_allowed(raw_url: str, allowed_hosts: Collection[str]) -> bool:
    try:
        url = URL(raw_url)
    except Exception:
        return False
    hostname = (url.raw_host or "").rstrip(".").lower()
    if not hostname:
        return False
    try:
        hostname = hostname.encode("idna").decode("ascii")
    except UnicodeError:
        return False
    return hostname in allowed_hosts


def _cached_constraint_error(
    result: _DownloadedImage,
    *,
    max_bytes: int,
    allowed_hosts: Collection[str] | None,
    url_validator: Callable[[str], bool] | None,
) -> str | None:
    if result.size > max_bytes:
        return "image exceeds byte limit"
    visited = result.visited or (result.final_url,)
    if allowed_hosts is not None:
        for candidate in visited:
            if not _host_in_allowed(candidate, allowed_hosts):
                return "image hostname is outside the allowlist"
    if url_validator is not None:
        for candidate in visited:
            try:
                allowed = bool(url_validator(candidate))
            except Exception:
                allowed = False
            if not allowed:
                return "image URL rejected by validator"
    return None


async def _download_vision_image_result(
    raw_url: str,
    *,
    max_bytes: int,
    allowed_hosts: Collection[str] | None,
    url_validator: Callable[[str], bool] | None = None,
) -> _DownloadedImage:
    redirects = 0
    visited: list[str] = []
    while True:
        if url_validator is not None:
            try:
                allowed = bool(url_validator(raw_url))
            except Exception:
                allowed = False
            if not allowed:
                raise _VisionImageError("image URL rejected by validator")
        url, resolver = await _validate_image_target(raw_url, allowed_hosts)
        visited.append(raw_url)
        connector = aiohttp.TCPConnector(resolver=resolver, use_dns_cache=False)
        async with aiohttp.ClientSession(
            connector=connector,
            trust_env=False,
            auto_decompress=False,
            headers={"Accept-Encoding": "identity"},
        ) as client:
            async with client.get(url, allow_redirects=False) as resp:
                if resp.status in _IMAGE_REDIRECT_STATUSES:
                    location = resp.headers.get("Location")
                    if redirects >= _MAX_IMAGE_REDIRECTS or not location:
                        raise _VisionImageError("image redirect limit reached or Location missing")
                    destination = urlsplit(location)
                    if "@" in destination.netloc or (destination.scheme and not destination.netloc):
                        raise _VisionImageError("invalid image redirect URL")
                    raw_url = urljoin(str(url), location)
                    redirects += 1
                    continue
                if not 200 <= resp.status < 300:
                    raise _VisionImageError(f"image response HTTP {resp.status}")
                media_type = resp.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                if not media_type.startswith("image/"):
                    raise _VisionImageError("response Content-Type is not an image")
                length = resp.headers.get("Content-Length")
                if length and length.isdecimal() and int(length) > max_bytes:
                    raise _VisionImageError("image exceeds byte limit")
                buf = bytearray()
                async for chunk in resp.content.iter_chunked(65536):
                    if len(buf) + len(chunk) > max_bytes:
                        raise _VisionImageError("image exceeds byte limit")
                    buf.extend(chunk)
                mime = _EXT_TO_MIME.get(validate_image_payload(bytes(buf)) or "")
                if not mime:
                    raise _VisionImageError("unsupported image header")
                attachment = ImageAttachment(
                    mime_type=mime, data_b64=base64.b64encode(buf).decode("ascii")
                )
                return _DownloadedImage(
                    attachment=attachment,
                    final_url=raw_url,
                    visited=tuple(visited),
                    size=len(buf),
                )


async def _download_vision_image(
    raw_url: str,
    *,
    max_bytes: int,
    allowed_hosts: Collection[str] | None,
    url_validator: Callable[[str], bool] | None = None,
) -> ImageAttachment:
    result = await _download_vision_image_result(
        raw_url,
        max_bytes=max_bytes,
        allowed_hosts=allowed_hosts,
        url_validator=url_validator,
    )
    return result.attachment


async def _safe_download_vision_image(
    raw_url: str,
    *,
    max_bytes: int,
    timeout_sec: float,
    allowed_hosts: Collection[str] | None,
    url_validator: Callable[[str], bool] | None,
    semaphore: asyncio.Semaphore,
) -> _DownloadedImage | None:
    try:
        async with asyncio.timeout(timeout_sec):
            async with semaphore:
                return await _download_vision_image_result(
                    raw_url,
                    max_bytes=max_bytes,
                    allowed_hosts=allowed_hosts,
                    url_validator=url_validator,
                )
    except _VisionImageError as exc:
        logger.warning("Vision image skipped: %s", exc)
    except ValueError:
        logger.warning("Vision image skipped: invalid URL or IP address")
    except (aiohttp.ClientError, OSError):
        logger.warning("Vision image download failed")
    return None


async def _deduped_vision_download(
    cache: _VisionDownloadCache,
    key: tuple[str, str],
    raw_url: str,
    *,
    max_bytes: int,
    timeout_sec: float,
    allowed_hosts: Collection[str] | None,
    url_validator: Callable[[str], bool] | None,
) -> _DownloadedImage | None:
    result = await _safe_download_vision_image(
        raw_url,
        max_bytes=max_bytes,
        timeout_sec=timeout_sec,
        allowed_hosts=allowed_hosts,
        url_validator=url_validator,
        semaphore=cache.semaphore(),
    )
    if result is not None:
        cache.put(
            key,
            _CachedVisionImage(
                scope_key=key[0],
                url=raw_url,
                result=result,
                expires_at=time.monotonic() + cache.ttl_sec,
            ),
        )
    return result


async def _acquire_vision_image(
    raw_url: str,
    *,
    max_bytes: int,
    timeout_sec: float,
    allowed_hosts: Collection[str] | None,
    url_validator: Callable[[str], bool] | None,
    scope_key: str,
) -> ImageAttachment | None:
    if not scope_key:
        # Without a session scope, keep the legacy non-deduplicated behavior.
        result = await _safe_download_vision_image(
            raw_url,
            max_bytes=max_bytes,
            timeout_sec=timeout_sec,
            allowed_hosts=allowed_hosts,
            url_validator=url_validator,
            semaphore=_MEDIA_CACHE.semaphore(),
        )
        return result.attachment if result is not None else None

    cache = _MEDIA_CACHE
    key = (scope_key, raw_url)
    entry = cache.get(key, time.monotonic())
    if entry is not None and entry.scope_key == scope_key and entry.url == raw_url:
        error = _cached_constraint_error(
            entry.result,
            max_bytes=max_bytes,
            allowed_hosts=allowed_hosts,
            url_validator=url_validator,
        )
        if error is not None:
            logger.warning("Vision image skipped: %s", error)
            return None
        return entry.result.attachment

    task = cache.inflight(key)
    if task is None:
        task = asyncio.create_task(
            _deduped_vision_download(
                cache,
                key,
                raw_url,
                max_bytes=max_bytes,
                timeout_sec=timeout_sec,
                allowed_hosts=allowed_hosts,
                url_validator=url_validator,
            )
        )
        cache.track(key, task)

    try:
        async with asyncio.timeout(timeout_sec):
            result = await asyncio.shield(task)
    except TimeoutError:
        logger.warning("Vision image skipped: download timed out")
        return None
    except _VisionImageError as exc:
        logger.warning("Vision image skipped: %s", exc)
        return None
    except ValueError:
        logger.warning("Vision image skipped: invalid URL or IP address")
        return None
    except (aiohttp.ClientError, OSError):
        logger.warning("Vision image download failed")
        return None
    if result is None:
        return None
    error = _cached_constraint_error(
        result,
        max_bytes=max_bytes,
        allowed_hosts=allowed_hosts,
        url_validator=url_validator,
    )
    if error is not None:
        logger.warning("Vision image skipped: %s", error)
        return None
    return result.attachment


async def download_images_for_vision(
    urls: Sequence[str],
    *,
    max_images: int = 2,
    max_bytes: int = 3 * 1024 * 1024,
    timeout_sec: float = 10.0,
    allowed_hosts: Collection[str] | None = None,
    url_validator: Callable[[str], bool] | None = None,
    per_url_validators: Mapping[str, Callable[[str], bool]] | None = None,
    scope_key: str = "",
) -> list[ImageAttachment]:
    """Download images from validated public addresses, optionally restricted to exact hostnames.

    When ``scope_key`` is provided, identical URLs within the same session scope
    coalesce concurrent downloads and reuse a short-TTL cached result. Different
    scopes never share cache entries or in-flight downloads.
    """
    results: list[ImageAttachment] = []
    if not urls or max_images <= 0:
        return results

    hosts = (
        {host.strip().rstrip(".").lower().encode("idna").decode("ascii") for host in allowed_hosts}
        if allowed_hosts is not None else None
    )
    scope = str(scope_key or "")
    pending: list[tuple[str, Callable[[str], bool] | None]] = []
    for url in urls:
        raw_url = str(url or "").strip()
        validator = url_validator
        if per_url_validators is not None:
            mapped = per_url_validators.get(raw_url)
            if mapped is None:
                mapped = per_url_validators.get(str(url or ""))
            if mapped is not None:
                validator = mapped
        pending.append((raw_url, validator))

    index = 0
    while index < len(pending) and len(results) < max_images:
        remaining = max_images - len(results)
        batch = pending[index : index + remaining]
        index += len(batch)
        attachments = await asyncio.gather(*(
            _acquire_vision_image(
                raw_url,
                max_bytes=max_bytes,
                timeout_sec=timeout_sec,
                allowed_hosts=hosts,
                url_validator=validator,
                scope_key=scope,
            )
            for raw_url, validator in batch
        ))
        for attachment in attachments:
            if attachment is None:
                continue
            results.append(attachment)
            if len(results) >= max_images:
                break
    return results


async def download_image_for_vision(
    url: str,
    *,
    max_bytes: int = 3 * 1024 * 1024,
    timeout_sec: float = 10.0,
    allowed_hosts: Collection[str] | None = None,
    url_validator: Callable[[str], bool] | None = None,
    scope_key: str = "",
) -> ImageAttachment | None:
    """Download a single image through the same validation pipeline."""
    results = await download_images_for_vision(
        [url],
        max_images=1,
        max_bytes=max_bytes,
        timeout_sec=timeout_sec,
        allowed_hosts=allowed_hosts,
        url_validator=url_validator,
        scope_key=scope_key,
    )
    return results[0] if results else None
