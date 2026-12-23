from __future__ import annotations

import asyncio
import logging

from aiohttp import BodyPartReader, MultipartReader, StreamReader, web
from aiohttp.http_exceptions import BadHttpMessage

from ._admin_ops import _expected
from .stickers import MAX_STICKER_BYTES, STICKER_CATEGORIES

logger = logging.getLogger(__name__)

_MAX_REQUEST_BYTES = 20 * 1024 * 1024
_MAX_JSON_BYTES = 64 * 1024
_UPLOAD_CHUNK_BYTES = 64 * 1024
_MAX_UPLOAD_FILES = 10
_MAX_CATEGORY_BYTES = 128
# Combined read+save upload concurrency cap. Kept above the two read slots so
# in-flight disk saves can never stall admission of a new upload request.
_MAX_CONCURRENT_UPLOADS = 4


class _UploadStream:
    """Count raw multipart bytes, including fields, framing and trailing bytes."""

    def __init__(self, stream: StreamReader) -> None:
        self._stream = stream
        self._size = 0
        self._unread = b""

    def _count(self, data: bytes) -> bytes:
        self._size += len(data)
        if self._size > _MAX_REQUEST_BYTES:
            raise web.HTTPRequestEntityTooLarge(max_size=_MAX_REQUEST_BYTES, actual_size=self._size)
        return data

    async def read(self, size: int) -> bytes:
        prefix, self._unread = self._unread[:size], self._unread[size:]
        remaining = min(size - len(prefix), _MAX_REQUEST_BYTES - self._size + 1)
        if not remaining:
            return prefix
        return prefix + self._count(await self._stream.read(remaining))

    async def readline(self, *, max_line_length: int | None = None) -> bytes:
        prefix, end, self._unread = self._unread.partition(b"\n")
        if max_line_length is not None and len(prefix) >= max_line_length:
            raise ValueError("Multipart line is too long")
        if end:
            return prefix + end
        if max_line_length is None:
            suffix = await self._stream.readline()
        else:
            suffix = await self._stream.readline(max_line_length=max_line_length - len(prefix))
        line = prefix + self._count(suffix)
        if max_line_length is not None and len(line) > max_line_length:
            raise ValueError("Multipart line is too long")
        return line

    def at_eof(self) -> bool:
        return not self._unread and self._stream.at_eof()

    def unread_data(self, data: bytes) -> None:
        # Keep aiohttp's boundary lookahead local so the raw bytes are counted once.
        self._unread = data + self._unread


class StickerHandlers:
    async def _handle_set_sticker_settings(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        body = await self._read_json_object(request, max_bytes=_MAX_JSON_BYTES)
        enabled = body.get("enabled")
        if "enabled" in body and not isinstance(enabled, bool):
            return web.json_response({"error": "enabled 必须是 JSON 布尔值。"}, status=400)
        raw_prob = body.get("prob")
        prob: float | None = None
        if raw_prob is not None:
            if isinstance(raw_prob, bool):
                return web.json_response({"error": "prob 必须是 0~1 的数字。"}, status=400)
            try:
                prob = float(raw_prob)
                if not 0.0 <= prob <= 1.0:
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                return web.json_response({"error": "prob 必须是 0~1 的数字。"}, status=400)
        saved_enabled, saved_prob = await self._save_config(
            "stickers", _expected(body), self._settings.set_sticker_settings, enabled=enabled, prob=prob
        )
        return web.json_response(
            {"sticker_enabled": saved_enabled, "sticker_prob": saved_prob}
        )

    def _upload_gate(self) -> asyncio.Semaphore:
        """Semaphore spanning both multipart reading and off-loop disk saves."""
        loop = asyncio.get_running_loop()
        gate = getattr(self, "_sticker_upload_gate", None)
        if gate is None or getattr(self, "_sticker_upload_gate_loop", None) is not loop:
            gate = asyncio.Semaphore(_MAX_CONCURRENT_UPLOADS)
            self._sticker_upload_gate = gate
            self._sticker_upload_gate_loop = loop
        return gate

    async def _handle_upload_stickers(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        if request.content_type != "multipart/form-data":
            return web.json_response({"error": "请使用 multipart/form-data 上传图片。"}, status=400)
        if request.content_length is not None and request.content_length > _MAX_REQUEST_BYTES:
            return self._reject_upload("上传请求不能超过 20 MiB。", 413)
        if self._upload_slots.locked():
            return self._reject_upload("同时上传的请求过多，请稍后重试。", 429)
        gate = self._upload_gate()
        if gate.locked():
            return self._reject_upload("同时上传的请求过多，请稍后重试。", 429)
        await gate.acquire()
        try:
            category: str = ""
            pending_files: list[tuple[str, bytearray]] = []
            timed_out = False
            # Read slots bound concurrent multipart readers and reject bursts early.
            async with self._upload_slots:
                try:
                    category, pending_files = await asyncio.wait_for(
                        self._read_sticker_upload(request), timeout=self._upload_timeout(),
                    )
                except asyncio.TimeoutError:
                    timed_out = True  # Release the slot before writing the timeout response.
                except web.HTTPRequestEntityTooLarge as exc:
                    return self._reject_upload(exc.text, 413)
                except (AssertionError, BadHttpMessage, KeyError, RuntimeError, ValueError):
                    return self._reject_upload("无效的 multipart 上传请求。", 400)

            if timed_out:
                # Send the 408 before closing, without lingering to drain the unfinished body.
                response = self._reject_upload("上传超时，请重试。", 408)
                transport = request.transport
                try:
                    await response.prepare(request)
                    await response.write_eof()
                finally:
                    if transport is not None:
                        transport.close()
                return response

            if category not in STICKER_CATEGORIES:
                return web.json_response(
                    {"error": f"无效的表情包分类：{category!r}"}, status=400
                )
            if not pending_files:
                return web.json_response({"error": "未收到任何图片文件。"}, status=400)
            # The combined gate stays held across the thread-pool disk save so
            # concurrent uploads stay bounded without blocking the event loop.
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self._save_sticker_upload, category, pending_files),
                    timeout=self._save_timeout(),
                )
            except asyncio.TimeoutError:
                logger.warning("Sticker upload save timed out.")
                return web.json_response({"error": "保存表情包超时，请重试。"}, status=504)
        finally:
            gate.release()

    @staticmethod
    def _reject_upload(message: str, status: int) -> web.Response:
        response = web.json_response({"error": message}, status=status)
        response.force_close()
        return response

    @staticmethod
    async def _read_sticker_upload(request: web.Request) -> tuple[str, list[tuple[str, bytearray]]]:
        stream = _UploadStream(request.content)
        reader = MultipartReader(request.headers, stream)
        category = ""
        seen_category = False
        pending_files: list[tuple[str, bytearray]] = []
        async for part in reader:
            if not isinstance(part, BodyPartReader):
                raise ValueError("Nested multipart upload")
            is_file = part.name == "file" and part.filename is not None
            if is_file:
                if len(pending_files) >= _MAX_UPLOAD_FILES:
                    raise web.HTTPRequestEntityTooLarge(
                        max_size=_MAX_UPLOAD_FILES, actual_size=len(pending_files) + 1,
                        text=f"单次最多上传 {_MAX_UPLOAD_FILES} 张图片。",
                    )
            elif part.name != "category" or part.filename is not None or seen_category:
                raise ValueError("Unexpected upload field")

            limit = MAX_STICKER_BYTES if is_file else _MAX_CATEGORY_BYTES
            data = bytearray()
            while chunk := await part.read_chunk(_UPLOAD_CHUNK_BYTES):
                size = len(data) + len(chunk)
                if size > limit:
                    raise web.HTTPRequestEntityTooLarge(max_size=limit, actual_size=size)
                data.extend(chunk)
            if is_file:
                pending_files.append((part.filename, data))
            else:
                category = data.decode("utf-8").strip().lower()
                seen_category = True

        while await stream.read(_UPLOAD_CHUNK_BYTES):
            pass
        return category, pending_files

    def _save_sticker_upload(self, category: str, pending_files: list[tuple[str, bytearray]]) -> web.Response:
        uploaded: list[dict[str, object]] = []
        errors: list[str] = []
        for fname, data in pending_files:
            try:
                uploaded.append(self._stickers.save_upload(category, fname, data))
            except ValueError:
                errors.append("无法接受此表情包，请检查图片格式、大小和图库容量。")

        status = 200 if uploaded else 400
        return web.json_response(
            {
                "uploaded": uploaded,
                "errors": errors,
                "stickers": self._stickers.summary(),
            },
            status=status,
        )

    async def _handle_get_sticker_file(self, request: web.Request) -> web.StreamResponse:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        category = request.match_info.get("category", "")
        filename = request.match_info.get("filename", "")
        path = await asyncio.to_thread(self._stickers.resolve_file, category, filename)
        if path is None:
            return web.json_response({"error": "图片不存在。"}, status=404)
        return web.FileResponse(path)

    async def _handle_delete_sticker(self, request: web.Request) -> web.Response:
        auth_err = self._check_auth(request)
        if auth_err is not None:
            return auth_err
        category = request.match_info.get("category", "")
        filename = request.match_info.get("filename", "")
        deleted = await asyncio.to_thread(self._stickers.delete, category, filename)
        if not deleted:
            return web.json_response({"error": "图片不存在或已删除。"}, status=404)
        summary = await asyncio.to_thread(self._stickers.summary)
        return web.json_response({"deleted": True, "stickers": summary})
