"""On-demand checks for the authenticated admin dashboard."""

import asyncio
import os
from dataclasses import replace
from time import monotonic
from urllib.parse import urlsplit

import httpx

from ._health_stats import safe_error_message
from .config import BridgeConfig
from .llm_client import CloudLLMClient
from .tts_client import GPTSoVITSClient


async def _timed(check, timeout):
    start = monotonic()
    try:
        async with asyncio.timeout(timeout):
            details = await check()
        result = {"status": "ok", **details}
    except (TimeoutError, httpx.TimeoutException):
        result = {"status": "error", "error": safe_error_message("timeout")}
    except Exception as exc:
        result = {"status": "error", "error": safe_error_message(str(exc))}
    result["latency_ms"] = round((monotonic() - start) * 1000)
    return result


async def _model(config, model, enabled):
    if not enabled:
        return {"status": "skipped"}
    if not model or not (config.active_llm_api_key() or "").strip():
        return {"status": "unconfigured"}

    timeout = min(config.llm_timeout_sec, 10)
    async def check():
        probe_config = replace(config, llm_model=model, llm_fallback_model="", llm_timeout_sec=timeout)
        client = CloudLLMClient(probe_config)
        try:
            reply = await client._dispatch_with_model(model, "Reply OK.", [], "OK")
            if not reply.strip():
                raise ValueError("empty model reply")
            return {}
        finally:
            await client.close()
    return await _timed(check, timeout)


async def _tts(config, enabled):
    if not enabled:
        return {"status": "skipped"}
    if not config.tts_url:
        return {"status": "unconfigured"}
    timeout = min(config.tts_timeout_sec, 10)
    async def check():
        url = urlsplit(config.tts_url)
        origin = url._replace(path="/", query="", fragment="").geturl()
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.head(origin)
        return {"status_code": response.status_code}

    async def emotion_count():
        emotions = await asyncio.to_thread(GPTSoVITSClient(config).available_emotions)
        return {"available_emotions": len(emotions)}

    result, counts = await asyncio.gather(_timed(check, timeout), _timed(emotion_count, timeout))
    result["available_emotions"] = counts.get("available_emotions")
    return result


def _storage(config):
    paths = {
        "settings": config.settings_file.parent, "memory": config.memory_file.parent,
        "outbox": config.outbox_dir, "stickers": config.stickers_dir,
    }
    directories = {}
    for name, path in paths.items():
        exists = path.is_dir()
        readable = exists and os.access(path, os.R_OK)
        writable = exists and os.access(path, os.W_OK)
        directories[name] = {
            "status": "ok" if readable and writable else "error",
            "readable": readable, "writable": writable,
        }
    healthy = all(item["status"] == "ok" for item in directories.values())
    return {"status": "ok" if healthy else "error", "directories": directories}


async def run_diagnostics(
    config: BridgeConfig, onebot: dict, *, include_llm: bool, include_tts: bool, demo_mode: bool = False,
) -> dict:
    primary, fallback, tts, storage = await asyncio.gather(
        _model(config, config.llm_model, include_llm and not demo_mode),
        _model(config, config.llm_fallback_model, include_llm and not demo_mode),
        _tts(config, include_tts and not demo_mode),
        _timed(lambda: asyncio.to_thread(_storage, config), 10),
    )
    if demo_mode:
        for probe in (primary, fallback, tts):
            probe["reason"] = "demo_mode"
    return dict(onebot=onebot, primary=primary, fallback=fallback, tts=tts, storage=storage)
