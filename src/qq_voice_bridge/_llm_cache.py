from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass


class PromptCacheHelper:
    @staticmethod
    def digest(value) -> str:
        # Preserve meaningful whitespace, including indentation in code and transcripts.
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @classmethod
    def split_hashes(cls, stable_prefix: str, dynamic_input) -> tuple[str, str]:
        return cls.digest(stable_prefix), cls.digest(dynamic_input)


@dataclass(frozen=True)
class RequestKey:
    account_id: str
    chat_type: str
    chat_target: str
    sender_id: str
    persona_hash: str
    purpose: str
    profile_id: str
    prompt_version: str
    input_digest: str
    media_digest: str
    memory_gen: tuple


class ScopedRequestCoalescer:
    def __init__(self, *, ttl_sec=15, max_entries=128, max_inflight=128, clock=time.monotonic):
        self._ttl = ttl_sec
        self._max_entries = max_entries
        self._max_inflight = max_inflight
        self._clock = clock
        self._cache = OrderedDict()
        self._inflight: dict[RequestKey, asyncio.Task] = {}
        self._closed = False

    async def run(self, key: RequestKey, producer, *, stateless=False):
        if self._closed:
            raise RuntimeError("LLM request cache is closed")
        safe = key.purpose in {"summary", "translate", "digest"} or (stateless and key.purpose == "ask")
        if not safe or not all((key.account_id, key.chat_type, key.chat_target)) or (
            not key.sender_id and key.purpose != "digest"
        ):
            return await producer(), False, False
        cached = self._cache.get(key)
        if cached is not None:
            expires, result = cached
            if expires > self._clock():
                self._cache.move_to_end(key)
                return result, True, False
            del self._cache[key]
        task = self._inflight.get(key)
        joined = task is not None
        if task is None:
            if len(self._inflight) >= self._max_inflight:
                return await producer(), False, False
            task = asyncio.create_task(self._produce(key, producer))
            self._inflight[key] = task
            task.add_done_callback(self._consume_exception)
        return await asyncio.shield(task), False, joined

    @staticmethod
    def _consume_exception(task):
        if not task.cancelled():
            task.exception()

    async def _produce(self, key, producer):
        try:
            value = await producer()
            self._cache[key] = (self._clock() + self._ttl, value)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
            return value
        finally:
            self._inflight.pop(key, None)

    async def close(self):
        self._closed = True
        tasks = list(self._inflight.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._cache.clear()
