"""Validate, download, and encode images for vision requests."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import logging
import socket
from typing import Callable, Collection, Mapping, Sequence
from urllib.parse import urljoin, urlsplit

import aiohttp
from yarl import URL

from .models import ImageAttachment
from .stickers import detect_image_extension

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


async def _download_vision_image(
    raw_url: str,
    *,
    max_bytes: int,
    allowed_hosts: Collection[str] | None,
    url_validator: Callable[[str], bool] | None = None,
) -> ImageAttachment:
    redirects = 0
    while True:
        if url_validator is not None:
            try:
                allowed = bool(url_validator(raw_url))
            except Exception:
                allowed = False
            if not allowed:
                raise _VisionImageError("image URL rejected by validator")
        url, resolver = await _validate_image_target(raw_url, allowed_hosts)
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
                mime = _EXT_TO_MIME.get(detect_image_extension(bytes(buf)) or "")
                if not mime:
                    raise _VisionImageError("unsupported image header")
                return ImageAttachment(
                    mime_type=mime, data_b64=base64.b64encode(buf).decode("ascii")
                )


async def download_images_for_vision(
    urls: Sequence[str],
    *,
    max_images: int = 2,
    max_bytes: int = 3 * 1024 * 1024,
    timeout_sec: float = 10.0,
    allowed_hosts: Collection[str] | None = None,
    url_validator: Callable[[str], bool] | None = None,
    per_url_validators: Mapping[str, Callable[[str], bool]] | None = None,
) -> list[ImageAttachment]:
    """Download images from validated public addresses, optionally restricted to exact hostnames."""
    results: list[ImageAttachment] = []
    if not urls or max_images <= 0:
        return results

    hosts = (
        {host.strip().rstrip(".").lower().encode("idna").decode("ascii") for host in allowed_hosts}
        if allowed_hosts is not None else None
    )
    for url in urls:
        if len(results) >= max_images:
            break
        raw_url = str(url or "").strip()
        validator = url_validator
        if per_url_validators is not None:
            mapped = per_url_validators.get(raw_url)
            if mapped is None:
                mapped = per_url_validators.get(str(url or ""))
            if mapped is not None:
                validator = mapped
        try:
            async with asyncio.timeout(timeout_sec):
                attachment = await _download_vision_image(
                    raw_url,
                    max_bytes=max_bytes,
                    allowed_hosts=hosts,
                    url_validator=validator,
                )
        except _VisionImageError as exc:
            logger.warning("Vision image skipped: %s", exc)
        except ValueError:
            logger.warning("Vision image skipped: invalid URL or IP address")
        except (aiohttp.ClientError, OSError):
            logger.warning("Vision image download failed")
        else:
            results.append(attachment)
    return results


async def download_image_for_vision(
    url: str,
    *,
    max_bytes: int = 3 * 1024 * 1024,
    timeout_sec: float = 10.0,
    allowed_hosts: Collection[str] | None = None,
    url_validator: Callable[[str], bool] | None = None,
) -> ImageAttachment | None:
    """Download a single image through the same validation pipeline."""
    results = await download_images_for_vision(
        [url],
        max_images=1,
        max_bytes=max_bytes,
        timeout_sec=timeout_sec,
        allowed_hosts=allowed_hosts,
        url_validator=url_validator,
    )
    return results[0] if results else None
