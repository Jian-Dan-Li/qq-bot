"""Bounded request telemetry. Only completed requests enter the hourly aggregates."""
from __future__ import annotations

import asyncio
import hashlib
import math
import re
import threading
import time
from collections import Counter, deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field

import httpx

from ._runtime_ops import COMPONENTS

STAGES = ("route", "memory", "llm", "tts", "media", "send")
ERROR_TYPES = ("timeout", "rate_limited", "auth_failed", "budget_denied",
               "service_error", "user_cancelled", "unknown")
_RANGES = {"24h": 24, "7d": 168, "30d": 720}
_STAGE_SERVICES = {"memory": "sqlite", "llm": "llm", "tts": "tts",
                   "media": "storage", "send": "onebot"}


def classify_error(error) -> str:
    """Classify without retaining or rendering exceptions."""
    if isinstance(error, asyncio.CancelledError):
        return "user_cancelled"
    if isinstance(error, (TimeoutError, httpx.TimeoutException)):
        return "timeout"
    code = getattr(getattr(error, "response", None), "status_code", None)
    kind = error if isinstance(error, str) else getattr(error, "error_kind", "")
    label = str(kind)[:128].strip().lower()
    if label in ERROR_TYPES:
        return label
    if code == 429 or label in ("429", "rate_limit"):
        return "rate_limited"
    if code in (401, 403) or label in ("401", "403", "unauthorized", "forbidden"):
        return "auth_failed"
    if label in ("quota_exhausted", "budget_exceeded"):
        return "budget_denied"
    if label in ("network", "model_unavailable") or isinstance(error, Exception):
        return "service_error"
    return "unknown"


def _positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive integer")
    return n


def _ms(value):
    if type(value) not in (int, float) or not 0 <= value <= 86_400_000:
        raise ValueError("invalid request duration")
    return float(value)


def _identifier(value):
    if re.fullmatch(r"(?:[0-9a-fA-F]{8,10}|[0-9a-fA-F]{32})", value):
        return value
    return hashlib.blake2s(value.encode("utf-8", "replace"), digest_size=12).hexdigest()


@dataclass
class _Hour:
    total: int = 0
    elapsed: float = 0
    durations: Counter = field(default_factory=Counter)
    stage_sum: Counter = field(default_factory=Counter)
    stage_count: Counter = field(default_factory=Counter)
    outcomes: Counter = field(default_factory=Counter)
    unavailable: Counter = field(default_factory=Counter)
    compact: bool = False

    def observe(self, elapsed, stages, error, service):
        self.total += 1
        self.elapsed += elapsed
        # Preserve exact nearest ranks for sparse hours. For busy hours round
        # to three significant digits (<=0.5% error) after rounding to 0.01 ms.
        if not self.compact and len(self.durations) >= 512 and elapsed not in self.durations:
            compact = Counter()
            for value, count in self.durations.items():
                compact[self._bin(value)] += count
            self.durations = compact
            self.compact = True
        self.durations[self._bin(elapsed) if self.compact else elapsed] += 1
        self.stage_sum.update(stages)
        self.stage_count.update(stages.keys())
        self.outcomes[None, error] += 1
        services = {_STAGE_SERVICES[s] for s in stages if s in _STAGE_SERVICES}
        if service:
            services.add(service)
        for name in services:
            self.outcomes[name, error] += 1
        if service and error and error not in ("user_cancelled", "budget_denied"):
            self.unavailable[service] += 1

    @staticmethod
    def _bin(value):
        return float(format(round(value, 2), ".3g"))


class _Trace:
    """Caller-owned timing handle. The tracer keeps no in-flight map."""

    def __init__(self, tracer, request_id, chat_type):
        self.tracer = tracer
        self.trace_id = _identifier(request_id)
        self.chat_type = chat_type if chat_type in ("private", "group") else "unknown"
        self.started = tracer._timer()
        self.stages = {}
        self.finished = False

    @contextmanager
    def stage(self, name):
        if name not in STAGES or self.finished:
            raise ValueError("invalid stage")
        start = self.tracer._timer()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0) + (self.tracer._timer() - start) * 1000

    def finish(self, *, error=None, service=None):
        if self.finished:
            raise RuntimeError("already finished")
        elapsed = (self.tracer._timer() - self.started) * 1000
        self.tracer._record(self.trace_id, self.chat_type, self.stages, elapsed, error, service)
        self.finished = True


class RequestTracer:
    """UTC hour windows include the current hour. Rates are fractions in [0, 1].

    Pass the failed service for attribution. A service filter selects requests
    touching that service, while availability counts only attributed failures.
    """

    def __init__(self, *, max_traces=500, max_hours=720, clock=time.time, timer=time.monotonic):
        self._recent = deque(maxlen=_positive(max_traces))
        self._max_hours = min(720, _positive(max_hours))
        self._clock = clock
        self._timer = timer
        self._lock = threading.RLock()
        self._hours: dict[int, _Hour] = {}
        self._latest = None
        self._cache = {}

    def start(self, request_id: str, chat_type="unknown"):
        return _Trace(self, request_id, chat_type)

    def record(self, request_id: str, *, chat_type="unknown", stages_ms=None,
               duration_ms=None, error_type=None, service=None):
        """Ingest completed timings without accepting message/prompt/reply fields."""
        stages = {s: _ms(stages_ms[s]) for s in STAGES if stages_ms and s in stages_ms}
        elapsed = sum(stages.values()) if duration_ms is None else duration_ms
        self._record(_identifier(request_id), chat_type, stages, elapsed, error_type, service)

    def _advance(self, now):
        hour = math.floor(now / 3600)
        if hour != self._latest:
            self._latest = hour
            self._cache.clear()
            self._hours = {k: v for k, v in self._hours.items() if hour - self._max_hours < k <= hour}
        return hour

    def _record(self, trace_id, chat_type, stages, elapsed, error, service):
        elapsed = _ms(elapsed)
        kind = classify_error(error) if error is not None else None
        service = service if service in COMPONENTS else None
        if chat_type not in ("group", "private"):
            chat_type = "unknown"
        with self._lock:
            now = self._clock()
            hour = self._advance(now)
            if hour not in self._hours:
                self._hours[hour] = _Hour()
            self._hours[hour].observe(elapsed, stages, kind, service)
            self._cache.clear()
            self._recent.append(dict(trace_id=trace_id, timestamp=now, chat_type=chat_type,
                                     stages_ms=stages.copy(), status="error" if kind else "success",
                                     error_type=kind))

    def recent_traces(self, limit=30, *, status=None, error_type=None):
        limit = _positive(limit)
        with self._lock:
            result = []
            for row in reversed(self._recent):
                if status is not None and row["status"] != status:
                    continue
                if error_type is not None and row["error_type"] != error_type:
                    continue
                result.append(deepcopy(row))
                if len(result) >= limit:
                    break
            return result

    def today_snapshot(self):
        # The ledger and dashboard share the Shanghai calendar day.
        with self._lock:
            return self.summary_snapshot((int(self._clock() // 3600) + 8) % 24 + 1)

    def summary_snapshot(self, window_hours=24):
        window = min(_positive(window_hours), self._max_hours)
        with self._lock:
            hour = self._advance(self._clock())
            if window in self._cache:
                return deepcopy(self._cache[window])
            total = elapsed = 0
            durations, sums, counts = Counter(), Counter(), Counter()
            outcomes, unavailable = Counter(), Counter()
            approximate = False
            for key, bucket in self._hours.items():
                if key <= hour - window:
                    continue
                total += bucket.total
                elapsed += bucket.elapsed
                durations.update(bucket.durations)
                sums.update(bucket.stage_sum)
                counts.update(bucket.stage_count)
                outcomes.update(bucket.outcomes)
                unavailable.update(bucket.unavailable)
                approximate |= bucket.compact
            ranks = sorted(durations.items())

            def percentile(p):
                rank = (total * p + 99) // 100
                for value, count in ranks:
                    rank -= count
                    if rank <= 0:
                        return value
                return 0

            availability = {}
            for service in COMPONENTS:
                calls = sum(outcomes[service, k] for k in (None, *ERROR_TYPES))
                availability[service] = (calls - unavailable[service]) / calls if calls else None
            result = dict(
                total=total, success_rate=outcomes[None, None] / total if total else 0,
                avg_ms=elapsed / total if total else 0, p50_ms=percentile(50), p95_ms=percentile(95),
                percentiles_approximate=approximate,
                stage_avg_ms={s: sums[s] / counts[s] if counts[s] else 0 for s in STAGES},
                errors={k: outcomes[None, k] for k in ERROR_TYPES}, service_availability=availability,
            )
            if len(self._cache) >= 8:
                self._cache.clear()
            self._cache[window] = result
            return deepcopy(result)

    def trend_snapshot(self, range_key="24h", *, service=None, error_type=None, page=1, page_size=24):
        """Newest first, zero-filled hourly buckets. Only build the requested page."""
        if range_key not in _RANGES or service not in (None, *COMPONENTS) or error_type not in (None, *ERROR_TYPES):
            raise ValueError("invalid trend filter")
        total = min(_RANGES[range_key], self._max_hours)
        size = min(_positive(page_size), 720)
        start = (_positive(page) - 1) * size
        kinds = (error_type,) if error_type else ERROR_TYPES
        items = []
        with self._lock:
            hour = self._advance(self._clock())
            for offset in range(start, min(start + size, total)):
                key = hour - offset
                bucket = self._hours.get(key)
                successes = failures = 0
                if bucket:
                    if not error_type:
                        successes = bucket.outcomes[service, None]
                    failures = sum(bucket.outcomes[service, k] for k in kinds)
                items.append(dict(timestamp=key * 3600, total=successes + failures,
                                  successes=successes, failures=failures))
        return dict(range_key=range_key, page=page, page_size=size, total=total, items=items)
