from __future__ import annotations

import asyncio
import random
import threading
import time
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import Callable

import httpx


submission_callback: ContextVar[Callable[[], None] | None] = ContextVar(
    "llm_submission_callback", default=None,
)


def mark_llm_submitted() -> None:
    callback = submission_callback.get()
    if callback is not None:
        callback()


class ErrorCategory(StrEnum):
    NETWORK = "network"
    RATE_LIMITED = "rate_limited"
    QUOTA_EXHAUSTED = "quota_exhausted"
    MODEL_UNAVAILABLE = "model_unavailable"
    UNKNOWN_OUTCOME = "unknown_outcome"
    INVALID_REQUEST = "invalid_request"
    OTHER = "other"


@dataclass(frozen=True)
class CallAttemptOutcome:
    committed: bool
    retryable: bool
    error_kind: ErrorCategory


def classify_llm_error(exc: BaseException) -> CallAttemptOutcome:
    kind = getattr(exc, "error_kind", None)
    committed = getattr(exc, "committed", None)
    if kind in ErrorCategory:
        category = ErrorCategory(kind)
    elif isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)):
        category, committed = ErrorCategory.NETWORK, False
    elif isinstance(exc, (TimeoutError, httpx.TransportError, asyncio.CancelledError)):
        category = ErrorCategory.UNKNOWN_OUTCOME
    else:
        category = ErrorCategory.OTHER
    committed = committed is not False
    return CallAttemptOutcome(
        committed, not committed and category in {ErrorCategory.NETWORK, ErrorCategory.RATE_LIMITED},
        category,
    )


@dataclass
class _Circuit:
    failures: int = 0
    until: float = 0
    probe_owner: object | None = None
    reason: str = ""


class ResilienceController:
    def __init__(self, *, clock=time.monotonic, background_concurrency=2, background_queue=16):
        self._clock = clock
        self._circuits: dict[tuple[str, str], _Circuit] = {}
        self._circuit_lock = threading.RLock()
        self._slots = asyncio.Semaphore(background_concurrency)
        self._queue_limit = background_concurrency + background_queue
        self._queued = 0

    @staticmethod
    def _owner():
        try:
            return asyncio.current_task() or threading.current_thread()
        except RuntimeError:
            return threading.current_thread()

    def check_available(self, provider: str, model: str) -> bool:
        with self._circuit_lock:
            now = self._clock()
            circuits = [self._circuits.get(key) for key in ((provider, ""), (provider, model))]
            states = [state for state in circuits if state and state.until]
            if any(state.probe_owner is not None or state.until > now for state in states):
                return False
            for state in states:
                state.probe_owner = self._owner()
            return True

    def record_success(self, provider: str, model: str) -> None:
        with self._circuit_lock:
            owner = self._owner()
            model_state = self._circuits.get((provider, model))
            if model_state and (not model_state.until or model_state.probe_owner is owner):
                self._circuits.pop((provider, model), None)
            state = self._circuits.get((provider, ""))
            if state and state.probe_owner is owner:
                self._circuits.pop((provider, ""), None)

    def abandon_probe(self, provider: str, model: str) -> None:
        with self._circuit_lock:
            owner = self._owner()
            for key in ((provider, ""), (provider, model)):
                state = self._circuits.get(key)
                if state and state.probe_owner is owner:
                    state.probe_owner = None

    def record_failure(self, provider: str, model: str, outcome: CallAttemptOutcome) -> bool:
        with self._circuit_lock:
            self.abandon_probe(provider, model)
            kind = outcome.error_kind
            if kind == ErrorCategory.INVALID_REQUEST:
                return False
            key = (provider, "" if kind == ErrorCategory.QUOTA_EXHAUSTED else model)
            state = self._circuits.setdefault(key, _Circuit())
            state.failures += 1
            state.reason = kind.value
            delay = {
                ErrorCategory.QUOTA_EXHAUSTED: 300,
                ErrorCategory.MODEL_UNAVAILABLE: 120,
                ErrorCategory.RATE_LIMITED: 10,
            }.get(kind, min(60, 2 ** min(state.failures, 6)) if state.failures >= 3 else 0)
            now = self._clock()
            newly_open = bool(delay and state.until <= now)
            if delay:
                state.until = max(state.until, now + delay)
            return newly_open

    async def wait_to_retry(self, attempt: int, deadline: float) -> bool:
        delay = random.uniform(0.1, 0.25) * 2 ** attempt
        if self._clock() + delay >= deadline:
            return False
        await asyncio.sleep(delay)
        return True

    @asynccontextmanager
    async def acquire_background_slot(self, deadline: float):
        if self._queued >= self._queue_limit or deadline <= self._clock():
            raise TimeoutError("Background queue deadline exceeded")
        self._queued += 1
        acquired = False
        try:
            async with asyncio.timeout(deadline - self._clock()):
                await self._slots.acquire()
                acquired = True
            yield
        finally:
            if acquired:
                self._slots.release()
            self._queued -= 1

    def reset(self) -> None:
        with self._circuit_lock:
            self._circuits.clear()

    def snapshot(self) -> list[dict]:
        with self._circuit_lock:
            now = self._clock()
            return [
                dict(provider=provider, model=model, reason=state.reason, failures=state.failures,
                     retry_after_sec=max(0, state.until - now), probing=state.probe_owner is not None)
                for (provider, model), state in self._circuits.items()
            ]
