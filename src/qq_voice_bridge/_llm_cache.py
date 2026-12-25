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
    memory_fingerprint: str = ""
    soma_fingerprint: str = ""


@dataclass
class _Flight:
    task: asyncio.Task
    waiters: int = 0


class ScopedRequestCoalescer:
    def __init__(self, *, ttl_sec=15, max_entries=128, max_inflight=128, clock=time.monotonic):
        self._ttl = ttl_sec
        self._max_entries = max_entries
        self._max_inflight = max_inflight
        self._clock = clock
        self._cache = OrderedDict()
        self._inflight: dict[RequestKey, _Flight] = {}
        self._retiring: set[asyncio.Task] = set()
        self._closed = False

    @staticmethod
    def can_share(key: RequestKey, *, stateless=False) -> bool:
        safe = key.purpose in {"summary", "translate", "digest"} or (stateless and key.purpose == "ask")
        return (safe and bool(key.account_id and key.chat_type and key.chat_target)
                and bool(key.sender_id or key.purpose == "digest"))

    async def run(self, key: RequestKey, producer, *, stateless=False):
        if self._closed:
            raise RuntimeError("LLM request cache is closed")
        if not self.can_share(key, stateless=stateless):
            return await producer(), False, False
        cached = self._cache.get(key)
        if cached is not None:
            expires, result = cached
            if expires > self._clock():
                self._cache.move_to_end(key)
                return result, True, False
            del self._cache[key]
        flight = self._inflight.get(key)
        joined = flight is not None
        if flight is None:
            if len(self._inflight) + len(self._retiring) >= self._max_inflight:
                return await producer(), False, False
            task = asyncio.create_task(self._produce(key, producer))
            flight = self._inflight[key] = _Flight(task)
            task.add_done_callback(lambda completed: self._finish(key, completed))
        flight.waiters += 1
        try:
            return await asyncio.shield(flight.task), False, joined
        finally:
            flight.waiters -= 1
            if not flight.waiters and not flight.task.done() and self._inflight.get(key) is flight:
                del self._inflight[key]
                self._retiring.add(flight.task)
                flight.task.cancel()
                # Let the producer settle its reservation before the last waiter exits.
                await asyncio.shield(asyncio.gather(flight.task, return_exceptions=True))

    def _finish(self, key, task):
        flight = self._inflight.get(key)
        if flight is not None and flight.task is task:
            del self._inflight[key]
        self._retiring.discard(task)
        if not task.cancelled():
            task.exception()

    async def _produce(self, key, producer):
        value = await producer()
        flight = self._inflight.get(key)
        if not self._closed and flight is not None and flight.task is asyncio.current_task():
            self._cache[key] = (self._clock() + self._ttl, value)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        return value

    async def close(self):
        self._closed = True
        tasks = {flight.task for flight in self._inflight.values()} | self._retiring
        for task in tasks - self._retiring:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._cache.clear()
