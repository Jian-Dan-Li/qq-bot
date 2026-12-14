"""On-demand checks for the authenticated admin dashboard."""

import asyncio
import os
from dataclasses import replace
from time import monotonic
from urllib.parse import urlsplit

import httpx

from ._health_stats import safe_error_message
from .agy_client import probe_agy_health
from .config import BridgeConfig
from .llm_client import CloudLLMClient
from .tts_client import GPTSoVITSClient

_STORAGE_TIMEOUT_SECONDS = 10
_local_checks: dict[tuple, asyncio.Task] = {}


async def _local_check(check, *args):
    key = (asyncio.get_running_loop(), check)
    if key in _local_checks:
        return {"status": "skipped", "reason": "check_in_progress"}
    task = asyncio.create_task(asyncio.to_thread(check, *args))
    _local_checks[key] = task

    def release(done):
        _local_checks.pop(key, None)
        if not done.cancelled():
            done.exception()

    task.add_done_callback(release)
    # The request deadline must not release the slot while the thread still runs.
    return await asyncio.shield(task)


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
    tts = GPTSoVITSClient(config)

    async def check():
        url = urlsplit(config.tts_url)
        origin = url._replace(path="/", query="", fragment="").geturl()
        client = await tts._client()
        try:
            response = await client.head(origin)
        finally:
            await tts.close()
        status = response.status_code
        # The probe targets the service root. A method rejection still confirms reachability.
        healthy = response.is_success or status == 405
        return {"status": "ok" if healthy else "error", "http_status": status, "status_code": status}

    result, counts = await asyncio.gather(
        _timed(check, timeout), _timed(lambda: _local_check(_emotion_count, tts), timeout),
    )
    result["available_emotions"] = counts.get("available_emotions")
    return result


def _emotion_count(tts):
    return {"available_emotions": len(tts.available_emotions())}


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


async def _agy(config, enabled):
    if not enabled:
        return {"status": "skipped"}
    return await probe_agy_health(config)


async def run_diagnostics(
    config: BridgeConfig, onebot: dict, *, include_llm: bool, include_tts: bool, demo_mode: bool = False,
) -> dict:
    primary, fallback, agy, tts, storage = await asyncio.gather(
        _model(config, config.llm_model, include_llm and not demo_mode),
        _model(config, config.llm_fallback_model, include_llm and not demo_mode),
        _agy(config, include_llm and not demo_mode),
        _tts(config, include_tts and not demo_mode),
        _timed(lambda: _local_check(_storage, config), _STORAGE_TIMEOUT_SECONDS),
    )
    if demo_mode:
        for probe in (primary, fallback, agy, tts):
            probe["reason"] = "demo_mode"
    return dict(onebot=onebot, primary=primary, fallback=fallback, agy=agy, tts=tts, storage=storage)
