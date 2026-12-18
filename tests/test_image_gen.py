from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from qq_voice_bridge import _image_gen
from qq_voice_bridge._image_gen import (
    ALLOWED_GENERATED_EXTENSIONS,
    MAX_IMAGE_GEN_BYTES,
    MAX_IMAGE_GEN_PROMPT_CHARS,
    VALID_IMAGE_GEN_PROVIDERS,
    VALID_IMAGE_GEN_SCOPES,
    ImageGenClient,
    ImageGenError,
    ImageGenQuotaGuard,
)

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 32
WEBP_BYTES = b"RIFF" + (32).to_bytes(4, "little") + b"WEBP" + b"\x00" * 32
GIF_BYTES = b"GIF89a" + b"\x00" * 32
NOT_IMAGE_BYTES = b"this is definitely not an image file"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _openai_ok(data: bytes) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"b64_json": _b64(data)}]})

    return handler


class _Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class _Today:
    def __init__(self, value: str = "2025-01-01") -> None:
        self.value = value

    def __call__(self) -> str:
        return self.value


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


def test_module_constants() -> None:
    assert VALID_IMAGE_GEN_PROVIDERS == frozenset({"openai", "gemini"})
    assert VALID_IMAGE_GEN_SCOPES == frozenset({"owner_only", "group_opt_in"})
    assert MAX_IMAGE_GEN_BYTES == 8 * 1024 * 1024
    assert MAX_IMAGE_GEN_PROMPT_CHARS == 500
    assert ALLOWED_GENERATED_EXTENSIONS == frozenset({".png", ".jpg", ".webp"})


def test_clean_prompt_strips_controls_collapses_whitespace_and_validates() -> None:
    client = ImageGenClient(provider="openai", api_key="k", model="m", max_prompt_chars=20)

    assert client.clean_prompt("  a\t\n  cat\x00\x07  on a mat  ") == "a cat on a mat"
    assert client.clean_prompt("一只猫") == "一只猫"

    with pytest.raises(ImageGenError):
        client.clean_prompt("   \x00\n\t  ")
    with pytest.raises(ImageGenError):
        client.clean_prompt("x" * 21)
    assert client.clean_prompt("x" * 20) == "x" * 20


def test_provider_urls_handle_defaults_and_v1_suffix() -> None:
    openai = ImageGenClient(provider="openai", api_key="k", model="m")
    assert openai._openai_url() == "https://api.openai.com/v1/images/generations"

    proxy = ImageGenClient(
        provider="openai",
        api_key="k",
        model="m",
        base_url="https://proxy.example.invalid/v1/",
    )
    assert proxy._openai_url() == "https://proxy.example.invalid/v1/images/generations"

    gemini = ImageGenClient(
        provider="gemini", api_key="k", model="gemini-2.5-flash-image"
    )
    assert gemini._gemini_url() == (
        "https://generativelanguage.googleapis.com"
        "/v1beta/models/gemini-2.5-flash-image:generateContent"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("img_bytes", "expected_ext"),
    [(PNG_BYTES, ".png"), (JPEG_BYTES, ".jpg"), (WEBP_BYTES, ".webp")],
)
async def test_openai_generate_bytes_success_and_request_shape(
    img_bytes: bytes, expected_ext: str
) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"data": [{"b64_json": _b64(img_bytes)}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ImageGenClient(
            provider="openai",
            api_key="sk-secret-key",
            base_url="https://api.example.invalid",
            model="gpt-image-1",
            size="512x512",
            cf_aig_token="cf-token-123",
            http_client=http_client,
        )
        data, ext = await client.generate_bytes("  a\tcat\npainting  ")

    assert data == img_bytes
    assert ext == expected_ext
    assert captured["url"] == "https://api.example.invalid/v1/images/generations"
    headers = captured["headers"]
    assert headers["authorization"] == "Bearer sk-secret-key"
    assert headers["content-type"].startswith("application/json")
    assert headers["cf-aig-authorization"] == "Bearer cf-token-123"
    assert captured["payload"] == {
        "model": "gpt-image-1",
        "prompt": "a cat painting",
        "n": 1,
        "size": "512x512",
        "response_format": "b64_json",
    }


@pytest.mark.asyncio
async def test_openai_v1_suffix_and_no_cf_aig_header() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        return httpx.Response(200, json={"data": [{"b64_json": _b64(PNG_BYTES)}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ImageGenClient(
            provider="openai",
            api_key="sk-key",
            base_url="https://proxy.example.invalid/v1/",
            model="gpt-image-1",
            http_client=http_client,
        )
        data, ext = await client.generate_bytes("a cat")

    assert (data, ext) == (PNG_BYTES, ".png")
    assert captured["url"] == "https://proxy.example.invalid/v1/images/generations"
    assert "cf-aig-authorization" not in captured["headers"]


@pytest.mark.asyncio
@pytest.mark.parametrize("inline_key", ["inlineData", "inline_data"])
async def test_gemini_generate_bytes_success(inline_key: str) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["payload"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Here you go"},
                                {
                                    inline_key: {
                                        "mimeType": "image/png",
                                        "data": _b64(PNG_BYTES),
                                    }
                                },
                            ]
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ImageGenClient(
            provider="gemini",
            api_key="gem-secret-key",
            base_url="https://gemini.example.invalid",
            model="gemini-2.5-flash-image",
            cf_aig_token="cf-token-123",
            http_client=http_client,
        )
        data, ext = await client.generate_bytes("  a\ncat  ")

    assert (data, ext) == (PNG_BYTES, ".png")
    assert captured["url"] == (
        "https://gemini.example.invalid"
        "/v1beta/models/gemini-2.5-flash-image:generateContent"
    )
    headers = captured["headers"]
    assert headers["x-goog-api-key"] == "gem-secret-key"
    assert headers["content-type"].startswith("application/json")
    assert headers["cf-aig-authorization"] == "Bearer cf-token-123"
    assert captured["payload"] == {
        "contents": [{"parts": [{"text": "a cat"}]}],
        "generationConfig": {"responseModalities": ["IMAGE"]},
    }


@pytest.mark.asyncio
async def test_gemini_traverses_parts_and_returns_first_inline_image() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "ignored"},
                                {"inline_data": {"mimeType": "image/webp", "data": _b64(WEBP_BYTES)}},
                                {"inlineData": {"data": _b64(PNG_BYTES)}},
                            ]
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ImageGenClient(
            provider="gemini",
            api_key="gem-key",
            model="gemini-2.5-flash-image",
            http_client=http_client,
        )
        data, ext = await client.generate_bytes("a cat")

    assert (data, ext) == (WEBP_BYTES, ".webp")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response_json",
    [
        {},
        {"data": []},
        {"data": [{"revised_prompt": "no image"}]},
        {"data": [{"b64_json": ""}]},
    ],
)
async def test_openai_missing_inline_image_data_message(
    response_json: dict[str, Any],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=response_json)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ImageGenClient(
            provider="openai",
            api_key="k",
            model="m",
            http_client=http_client,
        )
        with pytest.raises(ImageGenError) as excinfo:
            await client.generate_bytes("a cat")

    assert str(excinfo.value) == (
        "Image generation backend did not return inline image data."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response_json",
    [
        {},
        {"candidates": []},
        {"candidates": [{"content": {"parts": [{"text": "no image"}]}}]},
        {"candidates": [{"content": {"parts": [{"inlineData": {"data": ""}}]}}]},
    ],
)
async def test_gemini_empty_or_missing_inline_data_rejected(
    response_json: dict[str, Any],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=response_json)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ImageGenClient(
            provider="gemini",
            api_key="k",
            model="m",
            http_client=http_client,
        )
        with pytest.raises(ImageGenError) as excinfo:
            await client.generate_bytes("a cat")

    assert str(excinfo.value) == (
        "Image generation backend did not return inline image data."
    )


@pytest.mark.asyncio
async def test_invalid_base64_and_invalid_json_rejected() -> None:
    def bad_b64(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"b64_json": "!!!not-base64!!!"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_b64)) as http_client:
        client = ImageGenClient(
            provider="openai", api_key="k", model="m", http_client=http_client
        )
        with pytest.raises(ImageGenError) as excinfo:
            await client.generate_bytes("a cat")
    assert "invalid image data" in str(excinfo.value)

    def bad_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json-at-all")

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_json)) as http_client:
        client = ImageGenClient(
            provider="openai", api_key="k", model="m", http_client=http_client
        )
        with pytest.raises(ImageGenError) as excinfo:
            await client.generate_bytes("a cat")
    assert "invalid JSON" in str(excinfo.value)


@pytest.mark.asyncio
async def test_http_error_is_sanitized_and_httpx_url_log_suppressed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    secret_key = "sk-super-secret-key-123"
    secret_host = "secret-host.example.invalid"
    upstream_body = "UPSTREAM_SECRET_BODY_XYZ"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=upstream_body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ImageGenClient(
            provider="openai",
            api_key=secret_key,
            base_url=f"https://{secret_host}",
            model="gpt-image-1",
            http_client=http_client,
        )
        with pytest.raises(ImageGenError) as excinfo:
            await client.generate_bytes("a cat")

    message = str(excinfo.value)
    assert "HTTP 500" in message
    for leaked in (secret_key, secret_host, upstream_body, "https://"):
        assert leaked not in message
        assert leaked not in caplog.text
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True
    assert _image_gen._image_gen_request.get() is False


@pytest.mark.asyncio
async def test_timeout_and_transport_errors_are_sanitized(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    secret_key = "sk-timeout-secret"
    secret_host = "timeout-host.example.invalid"

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(
            f"timed out calling https://{secret_host} with {secret_key}", request=request
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(timeout_handler)
    ) as http_client:
        client = ImageGenClient(
            provider="openai",
            api_key=secret_key,
            base_url=f"https://{secret_host}",
            model="m",
            http_client=http_client,
        )
        with pytest.raises(ImageGenError) as excinfo:
            await client.generate_bytes("a cat")
    assert str(excinfo.value) == "Image generation request timed out."
    assert excinfo.value.__cause__ is None
    for leaked in (secret_key, secret_host):
        assert leaked not in str(excinfo.value)
        assert leaked not in caplog.text

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            f"failed connecting to https://{secret_host} with {secret_key}",
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(connect_handler)
    ) as http_client:
        client = ImageGenClient(
            provider="gemini",
            api_key=secret_key,
            base_url=f"https://{secret_host}",
            model="m",
            http_client=http_client,
        )
        with pytest.raises(ImageGenError) as excinfo:
            await client.generate_bytes("a cat")
    assert str(excinfo.value) == "Image generation request failed."
    assert excinfo.value.__cause__ is None
    for leaked in (secret_key, secret_host):
        assert leaked not in str(excinfo.value)
        assert leaked not in caplog.text


@pytest.mark.asyncio
async def test_oversized_decoded_image_rejected() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_openai_ok(PNG_BYTES))
    ) as http_client:
        client = ImageGenClient(
            provider="openai",
            api_key="k",
            model="m",
            max_bytes=16,
            http_client=http_client,
        )
        with pytest.raises(ImageGenError) as excinfo:
            await client.generate_bytes("a cat")
    assert "exceeds size limit" in str(excinfo.value)


@pytest.mark.asyncio
async def test_oversized_http_body_rejected_by_content_length() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 70_000)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ImageGenClient(
            provider="openai",
            api_key="k",
            model="m",
            max_bytes=100,
            http_client=http_client,
        )
        with pytest.raises(ImageGenError) as excinfo:
            await client.generate_bytes("a cat")
    assert "response too large" in str(excinfo.value)


@pytest.mark.asyncio
async def test_oversized_streamed_http_body_rejected_without_content_length() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, stream=_ChunkStream([b"a" * 40_000, b"b" * 40_000])
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ImageGenClient(
            provider="openai",
            api_key="k",
            model="m",
            max_bytes=100,
            http_client=http_client,
        )
        with pytest.raises(ImageGenError) as excinfo:
            await client.generate_bytes("a cat")
    assert "response too large" in str(excinfo.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [NOT_IMAGE_BYTES, GIF_BYTES])
async def test_invalid_magic_or_disallowed_extension_rejected(payload: bytes) -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_openai_ok(payload))
    ) as http_client:
        client = ImageGenClient(
            provider="openai", api_key="k", model="m", http_client=http_client
        )
        with pytest.raises(ImageGenError):
            await client.generate_bytes("a cat")


@pytest.mark.asyncio
async def test_provider_and_configuration_validation() -> None:
    with pytest.raises(ImageGenError):
        await ImageGenClient(provider="replicate", api_key="k", model="m").generate_bytes(
            "a cat"
        )
    with pytest.raises(ImageGenError):
        await ImageGenClient(provider="openai", api_key="", model="m").generate_bytes(
            "a cat"
        )
    with pytest.raises(ImageGenError):
        await ImageGenClient(provider="gemini", api_key="k", model="").generate_bytes(
            "a cat"
        )


@pytest.mark.asyncio
async def test_generate_to_file_persists_atomically_via_to_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outbox = tmp_path / "outbox"
    thread_calls: list[Any] = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        thread_calls.append(func)
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(_image_gen.asyncio, "to_thread", spy_to_thread)

    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src: Any, dst: Any) -> None:
        src_path = Path(src)
        dst_path = Path(dst)
        replace_calls.append((src_path, dst_path))
        assert src_path.exists()
        assert not dst_path.exists()
        real_replace(src, dst)

    monkeypatch.setattr(_image_gen.os, "replace", spy_replace)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_openai_ok(PNG_BYTES))
    ) as http_client:
        client = ImageGenClient(
            provider="openai",
            api_key="k",
            model="m",
            outbox_dir=outbox,
            http_client=http_client,
        )
        path = await client.generate_to_file("a cat")

    assert len(thread_calls) == 1
    assert thread_calls[0].__self__ is client
    assert thread_calls[0].__func__ is ImageGenClient._persist_image_atomic

    assert len(replace_calls) == 1
    tmp_path_used, final_path_used = replace_calls[0]
    assert tmp_path_used.name.startswith(".draw-")
    assert tmp_path_used.name.endswith(".tmp")
    assert final_path_used == path

    assert path.exists()
    assert path.parent == outbox.resolve()
    assert path.name.startswith("draw-")
    assert path.suffix == ".png"
    assert path.read_bytes() == PNG_BYTES
    assert list(outbox.iterdir()) == [path]


def test_persist_write_oserror_cleans_tmp_and_sanitizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outbox = tmp_path / "outbox"
    client = ImageGenClient(
        provider="openai", api_key="k", model="m", outbox_dir=outbox
    )

    def failing_write(self: Path, data: bytes) -> int:
        raise OSError("disk full at C:/secret/local/path")

    monkeypatch.setattr(Path, "write_bytes", failing_write)

    with pytest.raises(ImageGenError) as excinfo:
        client._persist_image_atomic(PNG_BYTES, ".png")

    assert str(excinfo.value) == "Failed to write generated image."
    assert "secret" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert outbox.exists()
    assert list(outbox.iterdir()) == []


def test_persist_replace_oserror_cleans_tmp_and_sanitizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outbox = tmp_path / "outbox"
    client = ImageGenClient(
        provider="openai", api_key="k", model="m", outbox_dir=outbox
    )

    def failing_replace(src: Any, dst: Any) -> None:
        raise OSError("replace failed at C:/secret/local/path")

    monkeypatch.setattr(_image_gen.os, "replace", failing_replace)

    with pytest.raises(ImageGenError) as excinfo:
        client._persist_image_atomic(PNG_BYTES, ".png")

    assert str(excinfo.value) == "Failed to write generated image."
    assert "secret" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert list(outbox.iterdir()) == []


def test_persist_cleanup_failure_logs_sanitized_warning_without_masking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    outbox = tmp_path / "outbox"
    client = ImageGenClient(
        provider="openai", api_key="k", model="m", outbox_dir=outbox
    )

    def failing_replace(src: Any, dst: Any) -> None:
        raise OSError("replace failed")

    def failing_unlink(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(f"denied {self}")

    monkeypatch.setattr(_image_gen.os, "replace", failing_replace)
    monkeypatch.setattr(Path, "unlink", failing_unlink)

    with pytest.raises(ImageGenError) as excinfo:
        client._persist_image_atomic(PNG_BYTES, ".png")

    assert str(excinfo.value) == "Failed to write generated image."
    assert excinfo.value.__cause__ is None
    assert "Failed to remove generated image (PermissionError)" in caplog.text
    assert "secret" not in caplog.text
    assert str(outbox) not in caplog.text


def test_cleanup_file_removes_file_and_tolerates_missing(tmp_path: Path) -> None:
    client = ImageGenClient(provider="openai", api_key="k", model="m")
    target = tmp_path / "draw-test.png"
    target.write_bytes(PNG_BYTES)

    client.cleanup_file(target)
    assert not target.exists()
    # Missing files must not raise.
    client.cleanup_file(target)


def test_cleanup_file_failure_logs_sanitized_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    client = ImageGenClient(provider="openai", api_key="k", model="m")
    target = tmp_path / "secret-name.png"

    def failing_unlink(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(f"denied {self}")

    monkeypatch.setattr(Path, "unlink", failing_unlink)
    client.cleanup_file(target)

    assert "Failed to remove generated image (PermissionError)" in caplog.text
    assert "secret-name" not in caplog.text
    assert str(tmp_path) not in caplog.text


@pytest.mark.asyncio
async def test_close_closes_only_owned_client() -> None:
    async with httpx.AsyncClient() as external:
        client = ImageGenClient(
            provider="openai", api_key="k", model="m", http_client=external
        )
        await client.close()
        assert not external.is_closed

    owned = ImageGenClient(provider="openai", api_key="k", model="m")
    inner = await owned._client()
    assert not inner.is_closed
    await owned.close()
    assert inner.is_closed
    # Idempotent second close.
    await owned.close()


# ---------------------------------------------------------------------------
# ImageGenQuotaGuard
# ---------------------------------------------------------------------------


def test_guard_single_flight_rejects_concurrent_requests() -> None:
    guard = ImageGenQuotaGuard(max_concurrent=1, user_cooldown_sec=0)

    lease1, msg1 = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
    assert lease1 is not None
    assert msg1 == ""

    lease2, msg2 = guard.acquire(chat_type="private", target_id="u2", sender_id="u2")
    assert lease2 is None
    assert msg2 == "当前已有生图任务正在绘制中，请稍后再试。"
    assert guard.snapshot()["in_flight"] == 1

    guard.release(lease1, success=True)
    lease3, msg3 = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
    assert lease3 is not None
    assert msg3 == ""


def test_guard_max_concurrent_two_allows_two_in_flight() -> None:
    guard = ImageGenQuotaGuard(max_concurrent=2, user_cooldown_sec=0)
    lease1, msg1 = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
    lease2, msg2 = guard.acquire(chat_type="private", target_id="u2", sender_id="u2")
    assert lease1 is not None and msg1 == ""
    assert lease2 is not None and msg2 == ""

    lease3, msg3 = guard.acquire(chat_type="private", target_id="u3", sender_id="u3")
    assert lease3 is None
    assert msg3 == "当前已有生图任务正在绘制中，请稍后再试。"
    assert guard.snapshot()["in_flight"] == 2

    guard.release(lease1, success=True)
    guard.release(lease2, success=True)
    assert guard.snapshot()["in_flight"] == 0


def test_guard_global_daily_limit_and_zero_override() -> None:
    guard = ImageGenQuotaGuard(
        global_daily_limit=2, group_daily_limit=5, user_cooldown_sec=0
    )
    for _ in range(2):
        lease, msg = guard.acquire(chat_type="private", target_id="u", sender_id="u")
        assert lease is not None and msg == ""
        guard.release(lease, success=True)

    lease, msg = guard.acquire(chat_type="private", target_id="u", sender_id="u")
    assert lease is None
    assert msg == "今日全局生图配额已用完，明天再来试试吧。"
    assert guard.snapshot()["global_used"] == 2

    # Per-call override lower than the instance default.
    guard2 = ImageGenQuotaGuard(global_daily_limit=20, user_cooldown_sec=0)
    lease_a, msg_a = guard2.acquire(
        chat_type="private", target_id="u", sender_id="u", global_daily_limit=1
    )
    assert lease_a is not None and msg_a == ""
    guard2.release(lease_a, success=True)
    lease_b, msg_b = guard2.acquire(
        chat_type="private", target_id="u", sender_id="u", global_daily_limit=1
    )
    assert lease_b is None
    assert msg_b == "今日全局生图配额已用完，明天再来试试吧。"

    # Zero (or negative) override disables image generation for the day.
    lease_c, msg_c = guard2.acquire(
        chat_type="private", target_id="u", sender_id="u", global_daily_limit=0
    )
    assert lease_c is None
    assert msg_c == "今日全局生图配额已用完，明天再来试试吧。"


def test_guard_group_daily_limit_is_isolated_per_group() -> None:
    guard = ImageGenQuotaGuard(
        global_daily_limit=20, group_daily_limit=1, user_cooldown_sec=0
    )
    lease1, msg1 = guard.acquire(chat_type="group", target_id="g1", sender_id="u1")
    assert lease1 is not None and msg1 == ""
    guard.release(lease1, success=True)

    lease2, msg2 = guard.acquire(chat_type="group", target_id="g1", sender_id="u2")
    assert lease2 is None
    assert msg2 == "本群今日生图配额已用完，明天再来试试吧。"

    lease3, msg3 = guard.acquire(chat_type="group", target_id="g2", sender_id="u2")
    assert lease3 is not None and msg3 == ""
    guard.release(lease3, success=True)

    # Private chats never consume group quota, even with matching target_id.
    lease4, msg4 = guard.acquire(chat_type="private", target_id="g1", sender_id="u3")
    assert lease4 is not None and msg4 == ""
    guard.release(lease4, success=True)

    snap = guard.snapshot()
    assert snap["group_used"] == {"g1": 1, "g2": 1}
    assert snap["global_used"] == 3

    # Per-call override to zero blocks new groups.
    lease5, msg5 = guard.acquire(
        chat_type="group",
        target_id="g3",
        sender_id="u4",
        group_daily_limit=0,
    )
    assert lease5 is None
    assert msg5 == "本群今日生图配额已用完，明天再来试试吧。"


def test_guard_user_cooldown_and_owner_bypass() -> None:
    clock = _Clock(1000.0)
    guard = ImageGenQuotaGuard(
        global_daily_limit=20, user_cooldown_sec=60.0, clock=clock
    )
    lease1, msg1 = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
    assert lease1 is not None and msg1 == ""
    guard.release(lease1, success=True)

    lease2, msg2 = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
    assert lease2 is None
    assert msg2 == "生图冷却中，请 60 秒后再试。"

    clock.now += 20.0
    lease3, msg3 = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
    assert lease3 is None
    assert msg3 == "生图冷却中，请 40 秒后再试。"

    # Owner bypasses the per-user cooldown.
    lease4, msg4 = guard.acquire(
        chat_type="private", target_id="u1", sender_id="u1", is_owner=True
    )
    assert lease4 is not None and msg4 == ""
    guard.release(lease4, success=True)

    # Other users are unaffected by u1's cooldown.
    lease5, msg5 = guard.acquire(chat_type="private", target_id="u2", sender_id="u2")
    assert lease5 is not None and msg5 == ""
    guard.release(lease5, success=True)

    clock.now = 1080.0
    lease6, msg6 = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
    assert lease6 is not None and msg6 == ""


def test_guard_per_call_cooldown_override() -> None:
    clock = _Clock(100.0)
    guard = ImageGenQuotaGuard(user_cooldown_sec=60.0, clock=clock)
    lease1, _ = guard.acquire(chat_type="private", target_id="u", sender_id="u")
    assert lease1 is not None
    guard.release(lease1, success=True)

    # Default cooldown still applies.
    lease2, msg2 = guard.acquire(chat_type="private", target_id="u", sender_id="u")
    assert lease2 is None and msg2 == "生图冷却中，请 60 秒后再试。"

    # Explicit zero cooldown bypasses the cooldown for this call.
    lease3, msg3 = guard.acquire(
        chat_type="private", target_id="u", sender_id="u", user_cooldown_sec=0
    )
    assert lease3 is not None and msg3 == ""


def test_guard_resets_daily_counts_on_new_day() -> None:
    today = _Today("2025-01-01")
    guard = ImageGenQuotaGuard(
        global_daily_limit=1,
        group_daily_limit=1,
        user_cooldown_sec=0,
        today_fn=today,
    )
    lease1, _ = guard.acquire(chat_type="group", target_id="g1", sender_id="u1")
    assert lease1 is not None
    guard.release(lease1, success=True)

    snap = guard.snapshot()
    assert snap["day"] == "2025-01-01"
    assert snap["global_used"] == 1
    assert snap["group_used"] == {"g1": 1}

    lease2, msg2 = guard.acquire(chat_type="group", target_id="g1", sender_id="u2")
    assert lease2 is None
    assert msg2 == "今日全局生图配额已用完，明天再来试试吧。"

    today.value = "2025-01-02"
    snap = guard.snapshot()
    assert snap["day"] == "2025-01-02"
    assert snap["global_used"] == 0
    assert snap["group_used"] == {}

    lease3, msg3 = guard.acquire(chat_type="group", target_id="g1", sender_id="u1")
    assert lease3 is not None and msg3 == ""


def test_guard_failed_release_rolls_back_quota_and_cooldown() -> None:
    clock = _Clock(500.0)
    guard = ImageGenQuotaGuard(
        global_daily_limit=20,
        group_daily_limit=5,
        user_cooldown_sec=60.0,
        clock=clock,
    )
    lease, msg = guard.acquire(chat_type="group", target_id="g1", sender_id="u1")
    assert lease is not None and msg == ""
    snap = guard.snapshot()
    assert snap["global_used"] == 1
    assert snap["group_used"] == {"g1": 1}
    assert snap["in_flight"] == 1

    guard.release(lease, success=False)
    snap = guard.snapshot()
    assert snap["global_used"] == 0
    assert snap["group_used"] == {}
    assert snap["in_flight"] == 0

    # Cooldown was rolled back, so an immediate retry is allowed.
    lease2, msg2 = guard.acquire(chat_type="group", target_id="g1", sender_id="u1")
    assert lease2 is not None and msg2 == ""

    # Duplicate release calls are idempotent and never double-decrement.
    guard.release(lease, success=False)
    guard.release(lease, success=True)
    snap = guard.snapshot()
    assert snap["global_used"] == 1
    assert snap["group_used"] == {"g1": 1}
    assert snap["in_flight"] == 1


def test_guard_success_release_keeps_quota_and_is_idempotent() -> None:
    guard = ImageGenQuotaGuard(user_cooldown_sec=0)
    lease, _ = guard.acquire(chat_type="private", target_id="u", sender_id="u")
    assert lease is not None
    guard.release(lease, success=True)
    guard.release(lease, success=True)
    guard.release(lease, success=False)
    snap = guard.snapshot()
    assert snap["global_used"] == 1
    assert snap["in_flight"] == 0
    # Releasing None is a safe no-op.
    guard.release(None, success=False)
    assert guard.snapshot()["global_used"] == 1


def test_guard_failed_release_restores_previous_cooldown_timestamp() -> None:
    clock = _Clock(0.0)
    guard = ImageGenQuotaGuard(user_cooldown_sec=60.0, clock=clock)

    lease1, _ = guard.acquire(chat_type="private", target_id="u", sender_id="u")
    assert lease1 is not None
    guard.release(lease1, success=True)  # cooldown timestamp = 0

    clock.now = 50.0
    lease2, msg2 = guard.acquire(
        chat_type="private", target_id="u", sender_id="u", is_owner=True
    )
    assert lease2 is not None and msg2 == ""
    guard.release(lease2, success=False)  # restores cooldown timestamp = 0

    lease3, msg3 = guard.acquire(chat_type="private", target_id="u", sender_id="u")
    assert lease3 is None
    assert msg3 == "生图冷却中，请 10 秒后再试。"


def test_guard_failed_release_after_day_rollover_does_not_underflow() -> None:
    today = _Today("2025-01-01")
    guard = ImageGenQuotaGuard(
        global_daily_limit=5,
        group_daily_limit=5,
        user_cooldown_sec=0,
        max_concurrent=2,
        today_fn=today,
    )
    lease, _ = guard.acquire(chat_type="group", target_id="g1", sender_id="u1")
    assert lease is not None
    today.value = "2025-01-02"
    # A new-day lease is reserved before the stale lease is released.
    lease_new, _ = guard.acquire(chat_type="group", target_id="g1", sender_id="u2")
    assert lease_new is not None
    guard.release(lease, success=False)
    snap = guard.snapshot()
    assert snap["global_used"] == 1
    assert snap["group_used"] == {"g1": 1}
    assert snap["in_flight"] == 1


def test_guard_snapshot_returns_copy_and_applies_limit_override() -> None:
    guard = ImageGenQuotaGuard(
        global_daily_limit=20, group_daily_limit=5, user_cooldown_sec=0
    )
    lease, _ = guard.acquire(chat_type="group", target_id="g1", sender_id="u")
    assert lease is not None
    guard.release(lease, success=True)

    snap = guard.snapshot(global_daily_limit=7, group_daily_limit=2)
    assert snap == {
        "day": snap["day"],
        "global_used": 1,
        "global_limit": 7,
        "in_flight": 0,
        "group_used": {"g1": 1},
    }

    # Mutating the snapshot must not affect internal state.
    snap["group_used"]["g1"] = 999
    snap["global_used"] = 999
    fresh = guard.snapshot()
    assert fresh["global_used"] == 1
    assert fresh["global_limit"] == 20
    assert fresh["group_used"] == {"g1": 1}


# ---------------------------------------------------------------------------
# Image generation URL policy, request sanitization and quota persistence
# ---------------------------------------------------------------------------


def test_validate_image_gen_base_url_policy() -> None:
    assert _image_gen.validate_image_gen_base_url("") == ""
    assert _image_gen.validate_image_gen_base_url(" https://api.openai.com/v1 ") == (
        "https://api.openai.com/v1"
    )
    for url in (
        "http://127.0.0.1:8080/v1",
        "http://localhost:9000",
        "http://[::1]:1234/v1",
        "https://api.openai.com",
    ):
        assert _image_gen.validate_image_gen_base_url(url) == url
    for bad in (
        "http://example.com",
        "http://127.0.0.2:8080",
        "ftp://example.com",
        "api.openai.com/v1",
        "https://",
        "https://api.openai.com:bad",
        "https://user:pass@api.openai.com",
        "https://api.openai.com/\r\nX-Injected: 1",
        "https://api.openai.com/a b",
    ):
        with pytest.raises(ValueError):
            _image_gen.validate_image_gen_base_url(bad)


def test_image_gen_base_url_origin_normalizes_default_ports() -> None:
    origin = _image_gen.image_gen_base_url_origin
    assert origin("https://api.openai.com/v1") == ("https", "api.openai.com", 443)
    assert origin("https://API.OPENAI.COM:443/v1") == ("https", "api.openai.com", 443)
    assert origin("https://api.openai.com:8443") == ("https", "api.openai.com", 8443)
    assert origin("http://localhost:8080") == ("http", "localhost", 8080)
    assert origin("http://localhost") == ("http", "localhost", 80)
    assert origin("http://example.com") is None
    assert origin("") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "gemini"])
async def test_client_rejects_unsafe_base_url_and_control_char_api_key(
    provider: str,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": [{"b64_json": _b64(PNG_BYTES)}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        bad_url = ImageGenClient(
            provider=provider,
            api_key="sk-key",
            base_url="http://example.com",
            model="m",
            http_client=http_client,
        )
        with pytest.raises(ImageGenError) as excinfo:
            await bad_url.generate_bytes("a cat")
        assert "base URL" in str(excinfo.value)

        bad_key = ImageGenClient(
            provider=provider,
            api_key="sk-bad\r\nX-Injected: 1",
            base_url="https://api.example.invalid",
            model="m",
            http_client=http_client,
        )
        with pytest.raises(ImageGenError) as excinfo:
            await bad_key.generate_bytes("a cat")
        assert "API key" in str(excinfo.value)
        assert "sk-bad" not in str(excinfo.value)
        assert "Injected" not in str(excinfo.value)
        with pytest.raises(ImageGenError):
            bad_key._request_headers(provider=provider)

    assert requests == []


@pytest.mark.asyncio
async def test_httpcore_logs_suppressed_during_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    root_httpcore = logging.getLogger("httpcore")
    child_httpcore = logging.getLogger("httpcore.connection.child_test")

    def handler(request: httpx.Request) -> httpx.Response:
        root_httpcore.debug("SECRET httpcore log")
        child_httpcore.warning("SECRET child httpcore log")
        # Newly created child loggers during a request must be filtered too.
        logging.getLogger("httpcore.connection.late_child").warning(
            "SECRET late child httpcore log"
        )
        return httpx.Response(200, json={"data": [{"b64_json": _b64(PNG_BYTES)}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = ImageGenClient(
            provider="openai",
            api_key="k",
            base_url="https://api.example.invalid",
            model="m",
            http_client=http_client,
        )
        data, ext = await client.generate_bytes("a cat")
    assert (data, ext) == (PNG_BYTES, ".png")
    assert "SECRET" not in caplog.text

    # Outside an in-flight request httpcore logs are not filtered.
    child_httpcore.warning("visible httpcore log")
    assert "visible httpcore log" in caplog.text


def test_guard_persists_counts_across_restart(tmp_path: Path) -> None:
    state = tmp_path / "image_gen_quota.json"
    today = _Today("2025-02-01")
    guard = ImageGenQuotaGuard(
        global_daily_limit=5,
        group_daily_limit=2,
        user_cooldown_sec=0,
        today_fn=today,
        state_path=state,
    )
    lease, msg = guard.acquire(chat_type="group", target_id="g1", sender_id="u1")
    assert lease is not None and msg == ""
    guard.release(lease, success=True)
    assert json.loads(state.read_text(encoding="utf-8")) == {
        "day": "2025-02-01",
        "global_used": 1,
        "group_used": {"g1": 1},
    }

    restarted = ImageGenQuotaGuard(
        global_daily_limit=5,
        group_daily_limit=2,
        user_cooldown_sec=0,
        today_fn=today,
        state_path=state,
    )
    snap = restarted.snapshot()
    assert snap["day"] == "2025-02-01"
    assert snap["global_used"] == 1
    assert snap["group_used"] == {"g1": 1}

    # Failed release rolls back and persists the decremented counts.
    lease2, _ = restarted.acquire(chat_type="group", target_id="g1", sender_id="u2")
    assert lease2 is not None
    assert json.loads(state.read_text(encoding="utf-8"))["global_used"] == 2
    restarted.release(lease2, success=False)
    reloaded = ImageGenQuotaGuard(today_fn=today, state_path=state)
    assert reloaded.snapshot()["global_used"] == 1
    assert reloaded.snapshot()["group_used"] == {"g1": 1}


def test_guard_ignores_stale_or_future_state_day(tmp_path: Path) -> None:
    state = tmp_path / "image_gen_quota.json"
    for stale_day in ("2025-01-01", "2025-01-03"):
        state.write_text(
            json.dumps({"day": stale_day, "global_used": 4, "group_used": {"g1": 2}}),
            encoding="utf-8",
        )
        guard = ImageGenQuotaGuard(today_fn=_Today("2025-01-02"), state_path=state)
        snap = guard.snapshot()
        assert snap["day"] == "2025-01-02"
        assert snap["global_used"] == 0 and snap["group_used"] == {}


@pytest.mark.parametrize(
    "payload",
    [
        "{",
        "not json",
        "[]",
        '{"day":"2025-01-01","global_used":"x"}',
        '{"day":"2025-01-01","global_used":-1}',
        '{"day":"2025-01-01","global_used":1,"group_used":[]}',
        '{"day":"2025-01-01","global_used":1,"group_used":{"g1":true}}',
    ],
)
def test_guard_handles_corrupt_state_without_overwriting(
    tmp_path: Path, payload: str
) -> None:
    state = tmp_path / "image_gen_quota.json"
    state.write_text(payload, encoding="utf-8")
    guard = ImageGenQuotaGuard(today_fn=_Today("2025-01-01"), state_path=state)
    snap = guard.snapshot()
    assert snap["global_used"] == 0 and snap["group_used"] == {}
    assert state.read_text(encoding="utf-8") == payload


def test_guard_persists_atomically_with_unique_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "nested" / "image_gen_quota.json"
    guard = ImageGenQuotaGuard(
        user_cooldown_sec=0, today_fn=_Today("2025-01-01"), state_path=state
    )
    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src: Any, dst: Any) -> None:
        src_path = Path(src)
        dst_path = Path(dst)
        replace_calls.append((src_path, dst_path))
        assert src_path.parent == dst_path.parent == state.parent
        assert src_path.name.startswith(".image_gen_quota.json.")
        assert src_path.name.endswith(".tmp")
        assert src_path.exists() and not dst_path.exists()
        real_replace(src, dst)

    monkeypatch.setattr(_image_gen.os, "replace", spy_replace)
    lease, _ = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
    assert lease is not None
    assert len(replace_calls) == 1
    guard.release(lease, success=True)
    # Success release does not change persisted daily counts.
    assert len(replace_calls) == 1
    assert json.loads(state.read_text(encoding="utf-8"))["global_used"] == 1
    assert [p for p in state.parent.iterdir() if p.name.endswith(".tmp")] == []


def test_guard_ignores_clock_rollback_and_advances_forward() -> None:
    today = _Today("2025-03-10")
    guard = ImageGenQuotaGuard(
        global_daily_limit=1,
        group_daily_limit=1,
        user_cooldown_sec=0,
        today_fn=today,
    )
    lease, _ = guard.acquire(chat_type="group", target_id="g1", sender_id="u1")
    assert lease is not None
    guard.release(lease, success=True)

    today.value = "2025-03-09"
    snap = guard.snapshot()
    assert snap["day"] == "2025-03-10"
    assert snap["global_used"] == 1 and snap["group_used"] == {"g1": 1}
    lease2, msg = guard.acquire(chat_type="group", target_id="g1", sender_id="u2")
    assert lease2 is None and "今日全局" in msg

    today.value = "2025-03-11"
    snap = guard.snapshot()
    assert snap["day"] == "2025-03-11"
    assert snap["global_used"] == 0 and snap["group_used"] == {}


def test_guard_prunes_expired_cooldowns_on_acquire_and_release() -> None:
    clock = _Clock(1000.0)
    guard = ImageGenQuotaGuard(
        user_cooldown_sec=60.0, max_concurrent=2, clock=clock
    )
    lease1, _ = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
    assert lease1 is not None
    guard.release(lease1, success=True)
    clock.now = 1000.0 + 86400.0 + 1.0
    lease2, _ = guard.acquire(chat_type="private", target_id="u2", sender_id="u2")
    assert lease2 is not None
    assert "u1" not in guard._cooldowns
    assert "u2" in guard._cooldowns
    guard.release(lease2, success=True)

    clock.now += 86401.0
    lease3, _ = guard.acquire(chat_type="private", target_id="u3", sender_id="u3")
    assert lease3 is not None
    guard.release(lease3, success=False)
    assert "u2" not in guard._cooldowns
    assert "u3" not in guard._cooldowns


def test_guard_keeps_cooldown_while_sender_is_active() -> None:
    clock = _Clock(1000.0)
    guard = ImageGenQuotaGuard(
        user_cooldown_sec=60.0, max_concurrent=2, clock=clock
    )
    lease1, _ = guard.acquire(chat_type="private", target_id="u1", sender_id="u1")
    assert lease1 is not None
    clock.now = 1000.0 + 90000.0
    lease2, _ = guard.acquire(chat_type="private", target_id="u2", sender_id="u2")
    assert lease2 is not None
    assert guard._cooldowns.get("u1") == 1000.0
    guard.release(lease1, success=True)
    assert "u1" not in guard._cooldowns
    guard.release(lease2, success=True)


def test_guard_owner_and_zero_cooldown_do_not_grow_cooldown_dict() -> None:
    clock = _Clock(100.0)
    guard = ImageGenQuotaGuard(user_cooldown_sec=60.0, clock=clock)
    for index in range(5):
        lease, msg = guard.acquire(
            chat_type="private",
            target_id=f"o{index}",
            sender_id=f"owner{index}",
            is_owner=True,
        )
        assert lease is not None and msg == ""
        guard.release(lease, success=True)
    assert guard._cooldowns == {}

    zero = ImageGenQuotaGuard(user_cooldown_sec=0.0, clock=clock)
    for index in range(5):
        lease, _ = zero.acquire(
            chat_type="private", target_id=f"u{index}", sender_id=f"u{index}"
        )
        assert lease is not None
        zero.release(lease, success=True)
    assert zero._cooldowns == {}


def test_guard_timezone_name_controls_day(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import datetime as real_datetime
    from datetime import timedelta, timezone

    fixed_utc = real_datetime(2025, 5, 1, 23, 30, tzinfo=timezone.utc)

    class _FixedDateTime:
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return fixed_utc.astimezone(tz) if tz is not None else fixed_utc

    class _FakeZoneInfo:
        def __new__(cls, key: str) -> Any:
            if key == "Asia/Tokyo":
                return timezone(timedelta(hours=9))
            raise _image_gen.ZoneInfoNotFoundError(key)

    monkeypatch.setattr(_image_gen, "datetime", _FixedDateTime)
    monkeypatch.setattr(_image_gen, "ZoneInfo", _FakeZoneInfo)
    assert ImageGenQuotaGuard(timezone_name="UTC").snapshot()["day"] == "2025-05-01"
    assert ImageGenQuotaGuard(timezone_name="Asia/Tokyo").snapshot()["day"] == "2025-05-02"
    # Invalid timezone falls back to local time without crashing.
    assert isinstance(ImageGenQuotaGuard(timezone_name="Not/AZone").snapshot()["day"], str)
