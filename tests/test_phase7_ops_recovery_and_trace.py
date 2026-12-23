import asyncio
import json
from dataclasses import asdict

import pytest

from qq_voice_bridge._runtime_ops import (
    COMPONENTS, ErrorDiagnosticsCenter, ManagedTaskRegistry, RecoveryPolicy,
    RuntimeOpsMonitor, ServiceCircuitBreaker,
)
from qq_voice_bridge._trace import ERROR_TYPES, STAGES, RequestTracer, classify_error


class Clock:
    now = 0

    def __call__(self):
        return self.now


PRIVATE = "Traceback\n用户聊天内容 提示词 回复正文 Authorization: Bearer secret-value"


def test_overview_and_lifecycle():
    wall, tick = Clock(), Clock()
    wall.now = 1000
    monitor = RuntimeOpsMonitor(clock=wall, monotonic=tick, archive_after_sec=5)
    tick.now = 17
    snap = monitor.overview_snapshot()
    assert snap["started_at"] == 1000 and snap["uptime_sec"] == 17
    assert snap["recovery_policy"] == asdict(RecoveryPolicy())
    assert set(snap["components"]) == {
        "onebot", "llm", "tts", "sqlite", "scheduler", "queue", "budget", "storage",
    }
    for service in COMPONENTS:
        for state in ("warning", "degraded", "fault", "recovering", "healthy"):
            assert monitor.report_service_state(service, state)
            result = monitor.overview_snapshot()
            assert result["status"] == result["components"][service]["status"] == state
    monitor.record_error("llm", "timeout", PRIVATE)
    monitor.record_error("tts", "timeout", PRIVATE)
    monitor.report_service_state("llm", "recovering")
    assert monitor.overview_snapshot()["status"] == "degraded"
    assert monitor.diagnostics_snapshot()[1]["recovery_status"] == "recovering"
    monitor.mark_service_recovered("llm")
    assert monitor.diagnostics_snapshot()[1]["recovery_status"] == "resolved"
    wall.now += 5
    assert [r["recovery_status"] for r in monitor.diagnostics_snapshot()] == ["active", "archived"]
    with pytest.raises(ValueError):
        monitor.report_service_state(PRIVATE, "healthy")
    with pytest.raises(ValueError):
        monitor.report_service_state("llm", PRIVATE)


def test_diagnostics_grouping_privacy_capacity_and_recurrence():
    clock = Clock()
    center = ErrorDiagnosticsCenter(clock=clock, capacity=3, archive_after_sec=10)
    center.record_error("storage", "io_error", PRIVATE, affected_scope=PRIVATE)
    clock.now = 3
    row = center.record_error("storage", "io_error", PRIVATE, affected_scope="private")
    assert (row["first_seen"], row["last_seen"], row["count"]) == (0, 3, 2)
    assert "磁盘" in row["suggestion"] and row["affected_scope"] == "private"
    row["count"] = 99
    assert center.snapshot()[0]["count"] == 2
    center.record_error("storage", "io_error", "different")
    center.record_error("storage", PRIVATE, PRIVATE, affected_scope=PRIVATE)
    assert len(center.snapshot()) == 3
    for secret in ("Traceback", "聊天内容", "secret-value", "提示词", "回复正文"):
        assert secret not in repr(center._rows)
    center.mark_service_recovered("storage")
    clock.now = 12
    assert all(r["recovery_status"] == "resolved" for r in center.snapshot())
    clock.now += 1
    assert all(r["recovery_status"] == "archived" for r in center.snapshot())
    assert center.record_error("storage", "io_error", PRIVATE)["count"] == 1
    for i in range(10):
        center.record_error("tts", "timeout", str(i))
    assert len(center.snapshot()) == 3
    defaults = ErrorDiagnosticsCenter()
    for i in range(150):
        defaults.record_error("queue", "timeout", str(i))
    assert len(defaults.snapshot()) == 128


def test_backoff(monkeypatch):
    policy = RecoveryPolicy(base_delay=2, jitter=1, max_delay=10, max_retries=4)
    monkeypatch.setattr("qq_voice_bridge._runtime_ops.random.uniform", lambda a, b: b)
    assert [policy.delay_for(i) for i in range(5)] == [3, 5, 9, 10, None]
    assert RecoveryPolicy(max_retries=0).delay_for(0) is None
    assert RecoveryPolicy(max_retries=2000).delay_for(1500) == 60
    for kwargs in (dict(max_retries=True), dict(failure_threshold=0), dict(jitter=-1),
                   dict(base_delay=float("nan")), dict(cooldown_sec=float("inf"))):
        with pytest.raises(ValueError):
            RecoveryPolicy(**kwargs)


def test_circuit_cooldown_and_isolation():
    clock = Clock()
    ops = RuntimeOpsMonitor(RecoveryPolicy(failure_threshold=2, cooldown_sec=10), monotonic=clock)
    llm = ops.circuits["llm"]
    ops.record_error("llm", "timeout")
    assert llm.allow_request()
    ops.record_error("llm", "timeout")
    assert ops.overview_snapshot()["status"] == "fault"
    assert llm.snapshot()["state"] == "open"
    assert not ops.mark_service_recovered("llm")
    clock.now = 9
    assert not llm.allow_request() and ops.circuits["tts"].allow_request()
    assert llm.snapshot()["retry_after_sec"] == 1
    clock.now += 1
    assert llm.allow_request() and not llm.allow_request()
    assert llm.snapshot()["state"] == "half_open"
    ops.record_error("llm", "timeout")
    assert not llm.allow_request()
    clock.now += 10
    assert llm.allow_request() and ops.mark_service_recovered("llm")
    assert llm.snapshot() == dict(state="closed", failures=0, retry_after_sec=0)
    assert ops.overview_snapshot()["status"] == "healthy"


def test_single_probe_owner_and_abandoned_probe():
    async def run():
        breaker = ServiceCircuitBreaker(RecoveryPolicy(failure_threshold=1, cooldown_sec=0))
        breaker.record_failure()
        ready, release = asyncio.Event(), asyncio.Event()

        async def probe():
            assert breaker.allow_request()
            ready.set()
            await release.wait()

        task = asyncio.create_task(probe())
        await asyncio.wait_for(ready.wait(), 1)
        assert not breaker.allow_request() and not breaker.record_success()
        release.set()
        await task
        assert breaker.allow_request() and breaker.record_success()

    asyncio.run(run())


def test_supervision_backoff_exhaustion_and_duplicate():
    async def run():
        calls, delays = [], []

        async def sleep(delay):
            delays.append(delay)
            assert registry.snapshot()["scheduler"]["status"] == "recovering"
            await asyncio.sleep(0)

        async def job():
            calls.append(1)
            if len(calls) != 2:  # premature return must consume a retry too
                raise RuntimeError(PRIVATE)

        registry = ManagedTaskRegistry(RecoveryPolicy(max_retries=3, jitter=0), sleep=sleep)
        assert registry.start("scheduler", job)
        assert not registry.start("scheduler", job)
        assert not await registry.pause("scheduler")
        for _ in range(10):
            await asyncio.sleep(0)
        assert delays == [1, 2, 4] and len(calls) == 4
        state = registry.snapshot()["scheduler"]
        assert state["status"] == "fault" and state["retries"] == 3
        assert not registry.start("scheduler", job)
        assert PRIVATE not in repr(registry.snapshot())
        await registry.shutdown()
        assert not registry.start("scheduler", job)

    asyncio.run(run())


def test_task_recovery_pause_resume_and_shutdown():
    async def run():
        ops = RuntimeOpsMonitor(RecoveryPolicy(base_delay=0, jitter=0))
        registry = ops.tasks
        started = asyncio.Event()
        attempts, cleaned = [], []

        async def job():
            attempts.append(1)
            if len(attempts) == 1:
                raise TimeoutError()
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                cleaned.append(1)

        registry.start("daily-digest", job, controllable=True)
        await asyncio.wait_for(started.wait(), 1)
        assert ops.overview_snapshot()["tasks"]["daily-digest"]["retries"] == 1
        assert not registry.resume("daily-digest")
        assert await registry.pause("daily-digest")
        assert registry.snapshot()["daily-digest"]["status"] == "paused"
        assert len(cleaned) == 1 and len(attempts) == 2
        started.clear()
        assert registry.resume("daily-digest")
        await asyncio.wait_for(started.wait(), 1)
        await registry.shutdown()
        assert len(cleaned) == 2 and registry.snapshot() == {}
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(run())


def test_shutdown_during_backoff():
    async def run():
        registry = ManagedTaskRegistry()
        calls = []

        async def fail():
            calls.append(1)
            raise ValueError()

        registry.start("outbox-cleanup", fail)
        await asyncio.sleep(0)
        assert registry.snapshot()["outbox-cleanup"]["status"] == "recovering"
        await registry.shutdown()
        assert calls == [1] and len(asyncio.all_tasks()) == 1

    asyncio.run(run())


def test_stage_timer_and_recent_privacy():
    clock = Clock()
    tracer = RequestTracer(timer=clock, clock=clock)
    trace = tracer.start("abc1234567", "group")
    for index, name in enumerate(STAGES, 1):
        with trace.stage(name):
            clock.now += index
    trace.finish()
    with pytest.raises(RuntimeError):
        trace.finish()
    row, = tracer.recent_traces()
    assert row["trace_id"] == "abc1234567"
    assert row["stages_ms"] == {name: i * 1000 for i, name in enumerate(STAGES, 1)}
    assert set(row) == {"trace_id", "chat_type", "timestamp", "status", "error_type", "stages_ms"}
    row["stages_ms"].clear()
    assert tracer.recent_traces()[0]["stages_ms"]["send"] == 6000
    tracer.record(PRIVATE, stages_ms={PRIVATE: PRIVATE}, chat_type=PRIVATE, service=PRIVATE,
                  error_type=RuntimeError(PRIVATE))
    assert len(tracer.recent_traces(status="success")) == 1
    assert tracer.recent_traces(error_type="service_error")[0]["chat_type"] == "unknown"
    for secret in ("Traceback", "聊天内容", "secret-value", "提示词", "回复正文"):
        assert secret not in repr(vars(tracer))
    json.dumps(tracer.recent_traces(), allow_nan=False)
    for value in (True, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            tracer.record("abc1234567", duration_ms=value)


def test_summary_exact_ranks_across_hours_and_cache():
    clock = Clock()
    tracer = RequestTracer(clock=clock, max_traces=2)
    for i in range(1, 101):
        clock.now = i // 51 * 3600
        tracer.record(f"{i:010x}", duration_ms=i, stages_ms={"llm": i, "tts": 3} if i <= 50 else {"llm": i},
                      service="llm", error_type="timeout" if i > 95 else None)
    summary = tracer.summary_snapshot()
    assert summary["total"] == 100 and summary["success_rate"] == .95
    assert (summary["avg_ms"], summary["p50_ms"], summary["p95_ms"]) == (50.5, 50, 95)
    assert not summary["percentiles_approximate"]
    assert summary["stage_avg_ms"]["tts"] == 3
    assert summary["stage_avg_ms"]["llm"] == 50.5
    assert summary["service_availability"]["llm"] == .95
    assert summary["service_availability"]["tts"] == 1
    assert summary["errors"]["timeout"] == 5
    summary["errors"].clear()
    assert tracer.summary_snapshot()["errors"]["timeout"] == 5
    assert tracer.summary_snapshot(1)["total"] == 50
    assert len(tracer.recent_traces()) == 2
    tracer.record("abcdef1234")
    assert tracer.summary_snapshot()["total"] == 101
    clock.now += 24 * 3600
    assert tracer.summary_snapshot()["total"] == 0


def test_classes_and_filtered_pages():
    errors = [TimeoutError(), "429", "401", "quota_exhausted", RuntimeError(), asyncio.CancelledError(), PRIVATE]
    assert tuple(map(classify_error, errors)) == ERROR_TYPES
    clock = Clock()
    tracer = RequestTracer(clock=clock)
    tracer.record("abcdef0123", service="tts", error_type="timeout")
    tracer.record("abcdef0124", service="tts", error_type="auth_failed")
    tracer.record("abcdef0125", service="llm", error_type="timeout")
    clock.now += 24 * 3600
    tracer.record("abcdef0126", service="llm")
    for key, hours in (("24h", 24), ("7d", 168), ("30d", 720)):
        page = tracer.trend_snapshot(key)
        assert page["total"] == hours and len(page["items"]) == 24
        assert page["items"][0]["successes"] == 1
    assert not tracer.trend_snapshot(page=2)["items"]
    page = tracer.trend_snapshot("7d", service="tts", error_type="timeout", page=2)
    assert page["items"][0] == dict(timestamp=0, total=1, successes=0, failures=1)
    assert tracer.trend_snapshot("30d", page=3, page_size=12)["items"][0]["total"] == 3
    assert tracer.trend_snapshot("7d", error_type="timeout", page=2)["items"][0]["total"] == 2
    with pytest.raises(ValueError):
        tracer.trend_snapshot(page=True)


def test_bounded_hours_ring_and_high_cardinality():
    clock = Clock()
    tracer = RequestTracer(clock=clock)
    for i in range(1500):
        clock.now = i * 3600
        tracer.record(f"{i:010x}", duration_ms=i)
        assert len(tracer._hours) <= 720
    assert len(tracer._hours) == tracer.summary_snapshot(720)["total"] == 720
    assert len(tracer.recent_traces(9999)) == 500
    assert tracer.summary_snapshot()["total"] == 24
    clock.now += 720 * 3600
    assert tracer.summary_snapshot(720)["total"] == 0 and not tracer._hours
    for i in range(1, 10001):
        tracer.record(f"{i:010x}", duration_ms=i, service=str(i), error_type=str(i))
    bucket, = tracer._hours.values()
    assert bucket.outcomes == {
        (None, "unknown"): 9997, (None, "auth_failed"): 2, (None, "rate_limited"): 1,
    }
    assert len(bucket.durations) <= 1900
    stats = tracer.summary_snapshot()
    assert stats["percentiles_approximate"]
    assert stats["p50_ms"] == 5000 and stats["p95_ms"] == 9500
    for window in range(1, 30):
        tracer.summary_snapshot(window)
    assert len(tracer._cache) <= 8
