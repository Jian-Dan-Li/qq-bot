from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

import httpx

from .config import BridgeConfig


class TTSError(RuntimeError):
    """Raised when local GPT-SoVITS synthesis or WAV validation fails."""


class TTSClientProtocol(Protocol):
    async def synthesize(self, text: str, *, text_lang: str | None = None) -> Path: ...
    def cleanup_file(self, path: Path) -> None: ...


def is_valid_wav_bytes(data: bytes) -> bool:
    return len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


class GPTSoVITSClient:
    """Client for local GPT-SoVITS api_v2.py /tts endpoint (V5 Turbo defaults)."""

    def __init__(self, config: BridgeConfig, http_client: httpx.AsyncClient | None = None) -> None:
        self._config = config
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None

    async def _client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            host = (urlparse(self._config.tts_url).hostname or "").lower()
            is_local = host in {"127.0.0.1", "localhost", "::1"}
            self._owned_client = httpx.AsyncClient(
                timeout=self._config.tts_timeout_sec,
                trust_env=not is_local,
            )
        return self._owned_client

    async def close(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    async def synthesize(self, text: str, *, text_lang: str | None = None) -> Path:
        clean_text = text.strip()
        if not clean_text:
            raise TTSError("TTS input text is empty.")
        if not self._config.tts_ref_audio or not self._config.tts_ref_text:
            raise TTSError("TTS_REF_AUDIO and TTS_REF_TEXT must be configured for voice mode.")

        effective_lang = (text_lang or self._config.tts_text_lang).strip() or "zh"
        payload = {
            "text": clean_text,
            "text_lang": effective_lang,
            "ref_audio_path": self._config.tts_ref_audio,
            "prompt_text": self._config.tts_ref_text,
            "prompt_lang": self._config.tts_ref_lang,
            "text_split_method": "cut5",
            "batch_size": 1,
            "sample_steps": self._config.tts_sample_steps,
            "media_type": "wav",
            "streaming_mode": False,
        }

        client = await self._client()
        try:
            resp = await client.post(
                self._config.tts_url,
                headers={"Content-Type": "application/json; charset=utf-8"},
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise TTSError(f"GPT-SoVITS request failed: {exc}") from exc

        if resp.status_code != 200:
            raise TTSError(f"GPT-SoVITS HTTP {resp.status_code}: {resp.text[:300]}")

        audio_bytes = resp.content
        if not is_valid_wav_bytes(audio_bytes):
            raise TTSError(
                f"GPT-SoVITS returned invalid WAV payload ({len(audio_bytes)} bytes)."
            )

        outbox = self._config.outbox_dir.resolve()
        outbox.mkdir(parents=True, exist_ok=True)
        final_path = outbox / f"tts-{uuid.uuid4().hex}.wav"
        tmp_path = outbox / f".{final_path.name}.tmp"
        try:
            tmp_path.write_bytes(audio_bytes)
            os.replace(tmp_path, final_path)
        except Exception as exc:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise TTSError(f"Failed to write synthesized WAV: {exc}") from exc

        return final_path

    def cleanup_file(self, path: Path) -> None:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass

    def cleanup_expired_files(self, retention_sec: int | None = None) -> int:
        ttl = retention_sec if retention_sec is not None else self._config.uncertain_file_retention_sec
        outbox = self._config.outbox_dir
        if not outbox.exists():
            return 0
        now = time.time()
        removed = 0
        for item in outbox.glob("tts-*.wav"):
            try:
                if now - item.stat().st_mtime >= ttl:
                    item.unlink()
                    removed += 1
            except OSError:
                continue
        return removed
