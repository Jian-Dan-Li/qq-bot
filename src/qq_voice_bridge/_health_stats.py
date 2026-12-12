"""Process-local, bounded activity window for the admin dashboard."""

from collections import Counter, deque
from collections.abc import Callable
from datetime import datetime, timezone
from threading import Lock
from time import monotonic

from ._llm_prompts import sanitize_error_detail


_SOURCES = ("private", "group", "summary", "repeat", "poke")
_FAILURES = {
    "llm_failure": "LLM",
    "tts_failure": "TTS",
    "worker_failure": "Worker",
    "send_failure": "OneBot",
}
_EVENTS = frozenset((
    *_SOURCES, *_FAILURES, "llm_success", "tts_success", "fallback", "sticker",
    "digest_success", "digest_skipped", "digest_failure",
))


def safe_error_message(detail: str) -> str:
    """Classify sanitized input; never copy upstream text or chat into telemetry."""
    detail = sanitize_error_detail(detail[:2048]).casefold()
    if any(word in detail for word in ("timeout", "timed out", "超时")):
        return "请求超时"
    return "操作失败"


class HealthStats:
    def __init__(
        self, *, window_sec: float = 86400, max_records: int = 50000,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if window_sec <= 0 or max_records <= 0:
            raise ValueError("window_sec and max_records must be positive")
        self._window = window_sec
        self._clock = clock
        self._lock = Lock()
        self._events: deque[tuple[float, str]] = deque(maxlen=max_records)
        self._counts: Counter[str] = Counter()
        self._errors: deque[tuple[float, dict[str, str]]] = deque(maxlen=10)

    def _discard_oldest(self) -> None:
        _, event = self._events.popleft()
        self._counts[event] -= 1

    def _expire(self, now: float) -> None:
        cutoff = now - self._window
        while self._events and self._events[0][0] <= cutoff:
            self._discard_oldest()
        while self._errors and self._errors[0][0] <= cutoff:
            self._errors.popleft()

    def record(self, event: str, error: str | None = None) -> None:
        if event not in _EVENTS:
            raise ValueError("unknown health event")
        with self._lock:
            now = self._clock()
            self._expire(now)
            if len(self._events) == self._events.maxlen:
                self._discard_oldest()
            self._events.append((now, event))
            self._counts[event] += 1
            if event in _FAILURES:
                self._errors.append((now, {
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "stage": _FAILURES[event],
                    "message": safe_error_message(error or ""),
                }))

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            self._expire(self._clock())
            sources = {source: self._counts[source] for source in _SOURCES}
            return {
                **{key: self._counts[key] for key in sorted(_EVENTS.difference(_SOURCES))},
                "sources": sources,
                "replies": sum(sources.values()),
                "errors": sum(self._counts[key] for key in _FAILURES),
                "recent_errors": [item.copy() for _, item in reversed(self._errors)],
            }
