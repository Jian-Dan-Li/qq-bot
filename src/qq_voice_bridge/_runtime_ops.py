"""Process-local runtime health. Task controls run on the owning event loop."""
from __future__ import annotations

import asyncio
import hashlib
import math
import random
import re
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass

STATUS_HEALTHY = "healthy"
STATUS_WARNING = "warning"
STATUS_DEGRADED = "degraded"
STATUS_FAULT = "fault"
STATUS_RECOVERING = "recovering"
_SEVERITY = (STATUS_HEALTHY, STATUS_RECOVERING, STATUS_WARNING, STATUS_DEGRADED, STATUS_FAULT)
COMPONENTS = ("onebot", "llm", "tts", "sqlite", "scheduler", "queue", "budget", "storage")
_SUGGESTIONS = {
    "onebot": "检查网关连接和登录状态，等待冷却后再连接。",
    "llm": "检查模型服务可用性、调用额度和超时设置。",
    "tts": "检查语音服务和参考音配置，必要时启用文字降级。",
    "sqlite": "检查数据库锁和磁盘空间，修复前先备份。",
    "scheduler": "检查调度任务积压和最近执行状态。",
    "queue": "检查工作队列积压并降低并发请求量。",
    "budget": "检查用量上限和预算重置时间。",
    "storage": "检查磁盘剩余空间和目录读写权限。",
}
_ERROR_HINTS = {
    "timeout": "检查网络连通性和服务超时设置。",
    "rate_limited": "降低调用频率，等待限流窗口结束。",
    "auth_failed": "核对服务凭据和访问权限。",
    "budget_denied": _SUGGESTIONS["budget"],
}
_ERROR_TYPES = (*_ERROR_HINTS, "service_error", "user_cancelled", "unknown",
                "network", "task_exit", "database_error", "io_error")


def _service(name):
    if name not in COMPONENTS:
        raise ValueError("unknown service")
    return name


def _duration(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("expected a finite non-negative duration")
    return value


@dataclass(frozen=True)
class RecoveryPolicy:
    base_delay: float = 1
    max_delay: float = 60
    jitter: float = 0.5
    max_retries: int = 5
    cooldown_sec: float = 30
    failure_threshold: int = 3

    def __post_init__(self):
        for value in (self.base_delay, self.max_delay, self.jitter, self.cooldown_sec):
            _duration(value)
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("invalid retry limit")
        if type(self.failure_threshold) is not int or self.failure_threshold < 1:
            raise ValueError("invalid failure threshold")

    def delay_for(self, attempt: int) -> float | None:
        """Zero-based retry number. None means stop, including for a zero budget."""
        if type(attempt) is not int or attempt < 0:
            raise ValueError("invalid attempt")
        if attempt >= self.max_retries:
            return None
        try:
            delay = math.ldexp(self.base_delay, attempt)
        except OverflowError:
            return self.max_delay
        return min(self.max_delay, delay + random.uniform(0, self.jitter))


def _owner():
    try:
        return asyncio.current_task() or threading.current_thread()
    except RuntimeError:
        return threading.current_thread()


class ServiceCircuitBreaker:
    """One instance per service. Only the admitted probe may end half-open."""

    def __init__(self, policy=RecoveryPolicy(), *, clock=time.monotonic):
        self.policy = policy
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "closed"
        self._until = 0
        self._failures = 0
        self._probe = None

    def allow_request(self) -> bool:
        with self._lock:
            if self._state == "closed":
                return True
            if self._state == "half_open":
                owner = self._probe()
                if owner and (not owner.done() if isinstance(owner, asyncio.Task) else owner.is_alive()):
                    return False
            elif self._clock() < self._until:
                return False
            self._state = "half_open"
            self._probe = weakref.ref(_owner())
            return True

    def _accept_result(self):
        return self._state == "closed" or (
            self._state == "half_open" and self._probe() is _owner()
        )

    def record_failure(self):
        with self._lock:
            if not self._accept_result():
                return
            self._failures += 1
            if self._state == "half_open" or self._failures >= self.policy.failure_threshold:
                self._state = "open"
                self._probe = None
                self._until = self._clock() + self.policy.cooldown_sec

    def record_success(self) -> bool:
        with self._lock:
            if not self._accept_result():
                return False
            self._state, self._failures, self._probe = "closed", 0, None
            return True

    def snapshot(self):
        with self._lock:
            return dict(state=self._state, failures=self._failures,
                        retry_after_sec=max(0, self._until - self._clock()) if self._state == "open" else 0)


class ErrorDiagnosticsCenter:
    """No exception objects, free-form labels or upstream messages are retained."""

    def __init__(self, *, capacity=128, archive_after_sec=86400, clock=time.time):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("invalid capacity")
        self._capacity = capacity
        self._archive_after = _duration(archive_after_sec)
        self._clock = clock
        self._lock = threading.Lock()
        self._rows = OrderedDict()

    def _archive(self, now):
        for row in self._rows.values():
            if (row["recovery_status"] == "resolved"
                    and now - row["resolved_at"] >= self._archive_after):
                row["recovery_status"] = "archived"

    def record_error(self, service, error_type, signature="", *, affected_scope=None):
        _service(service)
        kind = error_type if error_type in _ERROR_TYPES else "unknown"
        scope = affected_scope if affected_scope in (*COMPONENTS, "group", "private", "global") else service
        digest = hashlib.blake2s(digest_size=12)
        for value in (error_type, signature):
            digest.update(str(value).encode("utf-8", "replace"))
            digest.update(b"\0")
        key = (service, kind, digest.hexdigest())
        with self._lock:
            now = self._clock()
            self._archive(now)
            row = self._rows.pop(key, None)
            if not row or row["recovery_status"] == "archived":
                row = dict(service=service, error_type=kind, signature=key[2], first_seen=now,
                           count=0, suggestion=_ERROR_HINTS.get(kind, _SUGGESTIONS[service]))
            row.update(last_seen=now, count=row["count"] + 1, affected_scope=scope,
                       recovery_status="active", resolved_at=None)
            if len(self._rows) >= self._capacity:
                victim = next((k for k, v in self._rows.items()
                               if v["recovery_status"] in ("archived", "resolved")), next(iter(self._rows)))
                del self._rows[victim]
            self._rows[key] = row
            return row.copy()

    def _transition(self, service, status):
        _service(service)
        with self._lock:
            now = self._clock()
            for row in self._rows.values():
                if row["service"] == service and row["recovery_status"] in ("active", "recovering"):
                    row["recovery_status"] = status
                    if status == "resolved":
                        row["resolved_at"] = now

    def mark_service_recovered(self, service):
        self._transition(service, "resolved")

    def mark_recovering(self, service):
        self._transition(service, "recovering")

    def snapshot(self):
        with self._lock:
            self._archive(self._clock())
            return [row.copy() for row in reversed(self._rows.values())]


@dataclass
class _Job:
    factory: Callable[[], Awaitable[None]]
    controllable: bool
    task: asyncio.Task | None = None
    status: str = STATUS_HEALTHY
    retries: int = 0


class ManagedTaskRegistry:
    """Supervise long-running factories. A normal early return is also a failure."""

    def __init__(self, policy=RecoveryPolicy(), *, sleep=asyncio.sleep):
        self.policy = policy
        self._sleep = sleep
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._closed = False

    def start(self, name: str, factory, *, controllable=False) -> bool:
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", name) or not callable(factory):
            raise ValueError("invalid job")
        with self._lock:
            if self._closed or name in self._jobs:
                return False
            job = _Job(factory, controllable)
            self._jobs[name] = job
            job.task = asyncio.create_task(self._supervise(job), name=name)
            return True

    def task_for(self, name: str) -> asyncio.Task | None:
        with self._lock:
            job = self._jobs.get(name)
            return job.task if job else None

    async def _supervise(self, job):
        while job.status == STATUS_HEALTHY:
            try:
                await job.factory()
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise
            except Exception:
                pass  # Discard exception and traceback before sleeping.
            if job.status != STATUS_HEALTHY:
                return
            delay = self.policy.delay_for(job.retries)
            if delay is None:
                job.status = STATUS_FAULT
                return
            job.status = STATUS_RECOVERING
            job.retries += 1
            await self._sleep(delay)
            if job.status == STATUS_RECOVERING:
                job.status = STATUS_HEALTHY

    async def pause(self, name):
        job = self._jobs[name]
        if (self._closed or not job.controllable or job.status not in (STATUS_HEALTHY, STATUS_RECOVERING)
                or job.task is asyncio.current_task()):
            return False
        job.status = "paused"
        job.task.cancel()
        await asyncio.gather(job.task, return_exceptions=True)
        return True

    def resume(self, name):
        job = self._jobs[name]
        if self._closed or not job.controllable or job.status != "paused" or not job.task.done():
            return False
        job.status = STATUS_HEALTHY
        job.task = asyncio.create_task(self._supervise(job), name=name)
        return True

    async def shutdown(self):
        self._closed = True
        tasks = []
        for job in self._jobs.values():
            job.status = "stopped"
            if not job.task.cancelling():
                job.task.cancel()
            tasks.append(job.task)
        await asyncio.gather(*tasks, return_exceptions=True)
        with self._lock:
            self._jobs.clear()

    def snapshot(self):
        with self._lock:
            return {name: dict(status=j.status, retries=j.retries, controllable=j.controllable)
                    for name, j in self._jobs.items()}


class RuntimeOpsMonitor:
    """Create at startup. Wall timestamps are Unix seconds, uptime is monotonic."""

    def __init__(self, policy=RecoveryPolicy(), *, clock=time.time, monotonic=time.monotonic,
                 archive_after_sec=86400):
        self.policy = policy
        self._started_at = clock()
        self._tick = monotonic
        self._start = monotonic()
        self._lock = threading.RLock()
        self._states = dict.fromkeys(COMPONENTS, STATUS_HEALTHY)
        self.circuits = {s: ServiceCircuitBreaker(policy, clock=monotonic) for s in COMPONENTS}
        self.tasks = ManagedTaskRegistry(policy)
        self.diagnostics = ErrorDiagnosticsCenter(clock=clock, archive_after_sec=archive_after_sec)

    def report_service_state(self, service, status):
        _service(service)
        if status not in _SEVERITY:
            raise ValueError("unknown status")
        with self._lock:
            if status == STATUS_HEALTHY:
                if not self.circuits[service].record_success():
                    return False
                self.diagnostics.mark_service_recovered(service)
            elif status == STATUS_RECOVERING:
                self.diagnostics.mark_recovering(service)
            else:
                self.diagnostics._transition(service, "active")
            self._states[service] = status
            return True

    def record_error(self, service, error_type, signature="", *, affected_scope=None):
        with self._lock:
            circuit = self.circuits[_service(service)]
            circuit.record_failure()
            status = STATUS_FAULT if circuit.snapshot()["state"] == "open" else STATUS_DEGRADED
            self.report_service_state(service, status)
            return self.diagnostics.record_error(service, error_type, signature, affected_scope=affected_scope)

    def mark_service_recovered(self, service):
        return self.report_service_state(service, STATUS_HEALTHY)

    def overview_snapshot(self):
        with self._lock:
            tasks = self.tasks.snapshot()
            components = {s: dict(status=status, circuit=self.circuits[s].snapshot())
                          for s, status in self._states.items()}
            states = [*self._states.values(), *(t["status"] for t in tasks.values()
                                               if t["status"] in _SEVERITY)]
            return dict(status=max(states, key=_SEVERITY.index), components=components,
                        started_at=self._started_at, uptime_sec=max(0, self._tick() - self._start),
                        recovery_policy=asdict(self.policy), tasks=tasks)

    def diagnostics_snapshot(self):
        return self.diagnostics.snapshot()
