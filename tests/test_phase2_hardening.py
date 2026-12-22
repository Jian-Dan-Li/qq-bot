from __future__ import annotations

import asyncio
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import FrozenInstanceError, replace

import httpx
import pytest

from qq_voice_bridge._llm_budget import BudgetDeniedError, BudgetLedger, UsageReport
from qq_voice_bridge._llm_cache import RequestKey, ScopedRequestCoalescer
from qq_voice_bridge._llm_context import ContextInput
from qq_voice_bridge._llm_resilience import CallAttemptOutcome, ErrorCategory, ResilienceController
from qq_voice_bridge._llm_router import CallContext, ModelRouter
from qq_voice_bridge._llm_runtime import LLMRuntime
from qq_voice_bridge.agy_client import AgyCliClient
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.llm_client import CloudLLMClient, LLMError
from qq_voice_bridge.settings import AccountSettingsStore

GROUP = CallContext("bot", "group", "100", "200")


class OfflineCloud:
    def __init__(self, model, calls, wait=None):
        self.model = model
        self.calls = calls
        self.wait = wait

    async def complete_with_meta(self, system, prompt, **kwargs):
        self.calls.append((self.model, prompt))
        if self.wait is not None:
            await self.wait(prompt)
        return self.model, UsageReport(10, 1, source="actual")

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_paid_alert_only_when_unauthorized_strong_is_relevant(tmp_path):
    settings = AccountSettingsStore(tmp_path / "settings.json")
    settings.set_llm_policy({"limits": {"models": {"gemini:main": {"calls": 0}}}}, revision=0)
    config = BridgeConfig(llm_model="main", llm_light_model="light", llm_strong_model="pro",
                          llm_smart_routing_enabled=True, llm_paid_models_allowed=frozenset({"light"}))
    for ctx, expected_tier in ((replace(GROUP, prompt="hello"), "low"),
                               (replace(GROUP, prompt="debug this code"), "high")):
        decision = ModelRouter(config, settings).route(ctx)
        assert decision.target_tier == expected_tier
        assert dict(decision.blocked_candidates) == {"gemini:pro": "authorization_required"}
        assert bool(decision.relevant_blocked) == (expected_tier == "high")
        with pytest.raises(FrozenInstanceError):
            decision.target_tier = "standard"
    ledger = BudgetLedger()
    calls = []
    runtime = LLMRuntime(config, settings, ledger=ledger,
                         cloud_factory=lambda cfg: OfflineCloud(cfg.llm_model, calls))
    try:
        assert await runtime.invoke(GROUP, ContextInput("hello")) == "light"
        assert runtime.get_metrics()["alerts"] == []
        # Clear the light authorization and deny the configured default by quota. The
        # blocked strong model must never run, even with no eligible authorized fallback.
        settings.set_llm_policy({
            "authorized_paid_models": [],
            "limits": {"models": {"gemini:main": {"calls": 0}, "gemini:light": {"calls": 0}}},
        }, revision=1)
        calls.clear()
        with pytest.raises(BudgetDeniedError):
            await runtime.invoke(GROUP, ContextInput("debug this code"))
        assert calls == []
        paid = [item for item in runtime.get_metrics()["alerts"] if item["kind"] == "paid_blocked"]
        assert [(item["reason"], item["count"]) for item in paid] == [("authorization_required", 1)]
    finally:
        await runtime.close()
        ledger.close()


@pytest.mark.asyncio
async def test_disabled_smart_routing_reports_block_only_on_actual_fallback(tmp_path):
    settings = AccountSettingsStore(tmp_path / "settings.json")
    config = BridgeConfig(llm_model="main", llm_light_model="light", llm_strong_model="pro")
    router = ModelRouter(config, settings)
    decision = router.route(replace(GROUP, prompt="debug this code"))
    assert decision.target_tier == "standard"
    assert not decision.relevant_blocked
    calls = []
    ledger = BudgetLedger()
    runtime = LLMRuntime(config, settings, ledger=ledger,
                         cloud_factory=lambda cfg: OfflineCloud(cfg.llm_model, calls))
    try:
        assert await runtime.invoke(GROUP, ContextInput("debug this code")) == "main"
        assert runtime.get_metrics()["alerts"] == []
        settings.set_llm_policy({"limits": {"models": {"gemini:main": {"calls": 0}}}}, revision=0)
        with pytest.raises(BudgetDeniedError):
            await runtime.invoke(GROUP, ContextInput("debug this code again"))
        assert calls == [("main", "debug this code")]
        assert [item["count"] for item in runtime.get_metrics()["alerts"] if item["kind"] == "paid_blocked"] == [1]
    finally:
        await runtime.close()
        ledger.close()


def test_event_migration_and_concurrent_fixed_window_aggregation(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE events(ts REAL, account TEXT, kind TEXT, reason TEXT)")
        connection.execute("INSERT INTO events VALUES (1000, 'bot', 'paid_blocked', 'authorization_required')")
    now = 1030
    a = BudgetLedger(path, clock=lambda: now)
    b = BudgetLedger(path, clock=lambda: now)

    def record(index):
        ledger = a if index % 2 else b
        ledger.record_event("paid_blocked", account_id="bot", reason="authorization_required")

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(record, range(30)))
        (bucket,) = a.query_metrics(account_id="bot")["alerts"]
        assert (bucket["ts"], bucket["last_ts"], bucket["count"]) == (1000, 1030, 31)
        assert a.overview_snapshot("bot", compact=True)["alert_counts"] == {"paid_blocked": 31}
        now = 1061
        a.record_event("paid_blocked", account_id="bot", reason="authorization_required")
        a.record_event("paid_blocked", account_id="other", reason="authorization_required")
        a.record_event("paid_blocked", account_id="bot", reason="authorization_required", dedup_window_sec=0)
        assert [(row["ts"], row["count"]) for row in a.query_metrics(account_id="bot")["alerts"]] == [
            (1061, 1), (1061, 1), (1000, 31),
        ]
    finally:
        a.close()
        b.close()


@pytest.mark.asyncio
async def test_coalescer_removes_failed_and_prestart_cancelled_producers():
    cache = ScopedRequestCoalescer()
    key = RequestKey("bot", "group", "100", "200", "persona", "summary", "main", "1", "in", "", (0,))

    async def failure():
        raise ValueError("offline failure")

    with pytest.raises(ValueError, match="offline failure"):
        await cache.run(key, failure)
    assert not cache._inflight

    async def produce():
        return "success"

    waiter = asyncio.create_task(cache.run(key, produce))
    await asyncio.sleep(0)
    cache._inflight[key].task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not cache._inflight
    assert await cache.run(key, produce) == ("success", False, False)
    await cache.close()


@pytest.mark.asyncio
async def test_last_waiter_cancellation_settles_submitted_probe_and_releases_slot(tmp_path):
    path = tmp_path / "ledger.db"
    ledger = BudgetLedger(path)
    offset = -11.0
    resilience = ResilienceController(clock=lambda: time.monotonic() + offset, background_concurrency=1)
    resilience.record_failure("gemini", "main", CallAttemptOutcome(False, True, ErrorCategory.RATE_LIMITED))
    offset = 0
    submitted = asyncio.Event()

    async def respond(_):
        submitted.set()
        await asyncio.Future()

    config = BridgeConfig(llm_model="main", gemini_api_key="offline-test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:
        runtime = LLMRuntime(config, ledger=ledger, resilience=resilience,
                             cloud_factory=lambda cfg: CloudLLMClient(cfg, transport))
        ctx = replace(GROUP, purpose="summary")
        tasks = [asyncio.create_task(runtime.invoke(ctx, ContextInput("summary"))) for _ in range(2)]
        try:
            await asyncio.wait_for(submitted.wait(), 2)
            assert runtime.get_circuits()[0]["probing"]
            assert resilience._queued == 1
            tasks[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await tasks[0]
            assert runtime.coalescer._inflight and not tasks[1].done()
            tasks[1].cancel()
            with pytest.raises(asyncio.CancelledError):
                await tasks[1]
            assert not runtime.coalescer._inflight and not runtime.coalescer._retiring
            assert resilience._queued == 0
            assert all(not item["probing"] for item in runtime.get_circuits())
            with sqlite3.connect(path) as db:
                assert db.execute("SELECT status,committed,submitted FROM attempts").fetchall() == [
                    ("unknown_outcome", 1, 1),
                ]
        finally:
            await runtime.close()
            ledger.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_agy_session_wait_releases_unsubmitted_reservation(tmp_path, monkeypatch, cancel):
    config = BridgeConfig(agy_enabled=True, agy_fallback_to_cloud=False, agy_model="agy-main")
    client = AgyCliClient(config)
    monkeypatch.setattr(client, "_binary_path", lambda: "offline-agy")
    monkeypatch.setattr(client, "_ensure_sandbox", lambda: tmp_path)
    path = tmp_path / "ledger.db"
    ledger = BudgetLedger(path)
    runtime = LLMRuntime(config, ledger=ledger, agy_client=client)
    ctx = replace(GROUP, provider="agy")
    context = ContextInput("hello", chat_key="group:100")
    lock = client._get_session_lock("bot:group:100")
    try:
        async with lock:
            waiting = asyncio.create_task(runtime.invoke(ctx, context, timeout_sec=1 if cancel else 0.1))
            await asyncio.sleep(0)
            with sqlite3.connect(path) as db:
                assert db.execute("SELECT status,committed FROM attempts").fetchall() == [("reserved", 0)]
            if cancel:
                waiting.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiting
            else:
                with pytest.raises((TimeoutError, LLMError)):
                    await waiting
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT status,committed,submitted FROM attempts").fetchall() == [
                ("released", 0, 0),
            ]
        assert runtime.get_metrics()["upstream_attempts"] == 0
    finally:
        await runtime.close()
        await client.close()
        ledger.close()


@pytest.mark.asyncio
async def test_thirty_interleaved_requests_keep_routes_alerts_and_attempts_isolated(tmp_path):
    config = BridgeConfig(llm_model="main", llm_light_model="light", llm_strong_model="pro",
                          llm_smart_routing_enabled=True)
    policies = [
        {"authorized_paid_models": ["light"]},
        {"limits": {"models": {"gemini:main": {"calls": 0}}}},
        {"authorized_paid_models": ["pro"], "limits": {"models": {"gemini:pro": {"calls": 0}}}},
        {"authorized_paid_models": ["light"]},
        {"authorized_paid_models": ["light"]},
    ]
    policy_index = ContextVar("offline_policy", default=0)

    class Settings:
        def get_llm_policy(self):
            return policies[policy_index.get()]

        def get_llm_policy_and_revision(self):
            return self.get_llm_policy(), policy_index.get()

    path = tmp_path / "ledger.db"
    ledger = BudgetLedger(path)
    resilience = ResilienceController(background_concurrency=12, background_queue=30)
    calls = []
    entered = {i: asyncio.Event() for i in range(18, 30)}

    async def pause(prompt):
        index = int(prompt.split()[-1])
        if index in entered:
            entered[index].set()
            await asyncio.Future()
        await asyncio.sleep(0)

    runtime = LLMRuntime(config, Settings(), ledger=ledger, resilience=resilience,
                         cloud_factory=lambda cfg: OfflineCloud(cfg.llm_model, calls, pause))

    async def request(index):
        variant = index // 6
        token = policy_index.set(variant)
        try:
            ctx = CallContext(
                f"bot-{index}", "group", str(100 + index), str(200 + index),
                ("chat", "ask", "ask", "summary", "summary")[variant],
            )
            prompt = f"{'debug this code' if variant in (1, 2) else 'message'} {index}"
            decision = runtime.router.route(replace(ctx, prompt=prompt))
            assert runtime.supports_vision(ctx)
            assert bool(decision.relevant_blocked) == (variant == 1)
            expected_tier = ("low", "high", "high", "standard", "standard")[variant]
            assert decision.target_tier == expected_tier
            return await runtime.invoke(ctx, ContextInput(prompt), timeout_sec=0.3 if variant == 4 else 3)
        finally:
            policy_index.reset(token)

    tasks = [asyncio.create_task(request(index)) for index in range(30)]
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), 2)
        for task in tasks[18:24]:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        assert results[:6] == ["light"] * 6
        assert all(isinstance(result, BudgetDeniedError) for result in results[6:12])
        assert results[12:18] == ["main"] * 6
        assert all(isinstance(result, asyncio.CancelledError) for result in results[18:24])
        assert all(isinstance(result, (LLMError, TimeoutError)) for result in results[24:])
        assert not runtime.coalescer._inflight and not runtime.coalescer._retiring
        assert resilience._queued == 0
        assert all(not circuit["probing"] for circuit in resilience.snapshot())
        assert len(calls) == 24
        assert all(model != "pro" for model, _ in calls)
        with sqlite3.connect(path) as db:
            rows = db.execute("SELECT account,group_id,user_id,status,degraded_from FROM attempts").fetchall()
        assert len(rows) == 24
        for account, group, user, status, degraded_from in rows:
            index = int(account.removeprefix("bot-"))
            assert (group, user) == (str(100 + index), str(200 + index))
            assert status == ("unknown_outcome" if index >= 18 else "success")
            assert degraded_from == ("gemini:pro" if 12 <= index < 18 else "")
        for index in range(30):
            alerts = runtime.get_metrics(account_id=f"bot-{index}")["alerts"]
            paid = [row for row in alerts if row["kind"] == "paid_blocked"]
            assert [row["count"] for row in paid] == ([1] if 6 <= index < 12 else [])
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await runtime.close()
        ledger.close()



@pytest.mark.asyncio
async def test_agy_cloud_fallback_alert_requires_actual_attempt_to_fall_back():
    config = BridgeConfig(agy_enabled=True, agy_fallback_to_cloud=True, llm_model="cloud")
    ledger = BudgetLedger()

    class OfflineAgy:
        failed = False

        async def complete_with_meta(self, *args, **kwargs):
            if self.failed:
                raise LLMError("offline unavailable", error_kind=ErrorCategory.MODEL_UNAVAILABLE, committed=False)
            return "agy", UsageReport(10, 1, source="actual")

    agy = OfflineAgy()
    runtime = LLMRuntime(config, ledger=ledger, agy_client=agy,
                         cloud_factory=lambda _: pytest.fail("unauthorized cloud fallback"))
    ctx = replace(GROUP, provider="agy")
    try:
        assert await runtime.invoke(ctx, ContextInput("healthy")) == "agy"
        assert runtime.get_metrics()["alerts"] == []
        agy.failed = True
        with pytest.raises(LLMError) as error:
            await runtime.invoke(ctx, ContextInput("fallback"))
        assert error.value.error_kind == ErrorCategory.MODEL_UNAVAILABLE
        paid = [item for item in runtime.get_metrics()["alerts"] if item["kind"] == "paid_blocked"]
        assert [item["count"] for item in paid] == [1]
    finally:
        await runtime.close()
        ledger.close()



@pytest.mark.asyncio
async def test_settlement_error_cannot_strand_reservation_or_probe(tmp_path, monkeypatch):
    now = time.monotonic() - 11
    resilience = ResilienceController(clock=lambda: now)
    resilience.record_failure("gemini", "main", CallAttemptOutcome(False, True, ErrorCategory.RATE_LIMITED))
    now += 11
    path = tmp_path / "ledger.db"
    ledger = BudgetLedger(path)

    def fail_settlement(*args, **kwargs):
        raise OSError("offline storage failure")

    monkeypatch.setattr(ledger, "settle", fail_settlement)
    runtime = LLMRuntime(BridgeConfig(llm_model="main"), ledger=ledger, resilience=resilience,
                         cloud_factory=lambda cfg: OfflineCloud(cfg.llm_model, []))
    try:
        with pytest.raises(OSError, match="offline storage failure"):
            await runtime.invoke(GROUP, ContextInput("hello"))
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT status,committed FROM attempts").fetchall() == [("unknown_outcome", 1)]
        assert runtime.get_circuits()[0]["probing"] is False
    finally:
        await runtime.close()
        ledger.close()



@pytest.mark.asyncio
async def test_short_waiter_deadline_does_not_end_shared_production():
    entered, finish = asyncio.Event(), asyncio.Event()
    calls = []

    async def pause(_):
        entered.set()
        await finish.wait()

    ledger = BudgetLedger()
    runtime = LLMRuntime(BridgeConfig(llm_model="main"), ledger=ledger,
                         cloud_factory=lambda cfg: OfflineCloud(cfg.llm_model, calls, pause))
    ctx = replace(GROUP, purpose="summary")
    source = ContextInput("summary")
    short = asyncio.create_task(runtime.invoke(ctx, source, timeout_sec=0.15))
    longer = None
    try:
        await asyncio.wait_for(entered.wait(), 1)
        longer = asyncio.create_task(runtime.invoke(ctx, source, timeout_sec=2))
        await asyncio.sleep(0)
        assert next(iter(runtime.coalescer._inflight.values())).waiters == 2
        with pytest.raises(TimeoutError):
            await short
        assert not longer.done()
        finish.set()
        assert await longer == "main"
        assert calls == [("main", "summary")]
        assert runtime.get_metrics()["upstream_attempts"] == 1
        assert not runtime.coalescer._inflight and not runtime.coalescer._retiring
    finally:
        finish.set()
        tasks = [short] if longer is None else [short, longer]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await runtime.close()
        ledger.close()



def _seed_attempt(ledger, attempt, *, report=None, logical_id=""):
    ledger.reserve(
        attempt, account_id="ledger-bot", scope_group_id="88", scope_user_id="99",
        model_id="gemini:main", purpose="chat", estimated_input_tokens=20,
        estimated_output_tokens=4, limits={}, logical_id=logical_id,
    )
    if report is not None:
        ledger.settle(attempt, usage=report, status="success", latency_ms=7)


def test_pruning_respects_calendar_retention_and_keeps_rollups(tmp_path):
    from datetime import datetime, timedelta

    from qq_voice_bridge._llm_budget import SHANGHAI

    today = datetime(2026, 12, 22, 0, 1, tzinfo=SHANGHAI)
    clock = today.timestamp()
    path = tmp_path / "retention.db"
    ledger = BudgetLedger(path, clock=lambda: clock)
    try:
        for age in (100, 40, 12, 7, 1, 0):
            clock = (today - timedelta(days=age)).timestamp()
            _seed_attempt(ledger, f"a{age}", report=UsageReport(20, 4, 12, "actual"), logical_id=f"r{age}")
            ledger.record_logical(f"r{age}", account_id="ledger-bot", model_id="gemini:main", coalesced=True)
        clock = (today - timedelta(days=100)).timestamp()
        _seed_attempt(ledger, "outstanding")
        ledger.record_event("paid_blocked", account_id="ledger-bot", reason="authorization_required")
        ledger.record_event("paid_blocked", account_id="ledger-bot", reason="authorization_required")

        clock = today.timestamp()
        assert ledger.prune_expired_history(retention_days=90, batch_size=1) == {
            "skipped_busy": False, "batches": 3, "attempts": 1, "logical_requests": 1, "events": 1,
        }
        assert ledger.prune_expired_history(retention_days=30)["attempts"] == 1
        assert ledger.prune_expired_history(retention_days=1)["attempts"] == 1
        with sqlite3.connect(path) as db:
            assert dict(db.execute("SELECT id,status FROM attempts")) == {
                "a7": "success", "a1": "success", "a0": "success", "outstanding": "reserved",
            }
        rows = ledger.get_historical_rollups(days=110, account_id="ledger-bot")
        models = [row for row in rows if row["model"]]
        assert len(models) == 3
        for row in models:
            assert row["upstream_attempts"] == row["logical_requests"] == row["coalesced"] == 1
            assert row["actual_cached_input_tokens"] == 12 and row["estimated_cached_input_tokens"] == 0
            assert row["latency_ms_sum"] == 7 and row["failure_rate"] == 0
        assert sum(row["alert_count"] for row in rows) == 2
        assert ledger.query_metrics("7d")["upstream_attempts"] == 2
        with pytest.raises(BudgetDeniedError):
            ledger.reserve("denied-today", account_id="ledger-bot", scope_group_id="", scope_user_id="",
                           model_id="gemini:main", purpose="chat", estimated_input_tokens=1,
                           estimated_output_tokens=1, limits={"global": {"calls": 1}})
    finally:
        ledger.close()


def test_archive_batch_failure_rolls_back_deletes_and_increments(tmp_path, monkeypatch):
    now = 2_000_000_000
    clock = now - 100 * 86400
    path = tmp_path / "rollback.db"
    ledger = BudgetLedger(path, clock=lambda: clock)
    for index in range(3):
        _seed_attempt(ledger, str(index), report=UsageReport(10, 2, 4, "estimated", "estimated"))
    clock = now
    original = ledger._archive_batch
    batches = 0

    def interrupted(*args):
        nonlocal batches
        batches += 1
        result = original(*args)
        if batches == 2:
            raise OSError("interrupt after INSERT and DELETE")
        return result

    try:
        monkeypatch.setattr(ledger, "_archive_batch", interrupted)
        with pytest.raises(OSError, match="interrupt"):
            ledger.prune_expired_history(batch_size=1)
        assert ledger.get_historical_rollups()[0]["upstream_attempts"] == 1
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 2
        monkeypatch.setattr(ledger, "_archive_batch", original)
        assert ledger.prune_expired_history(batch_size=1)["attempts"] == 2
        (rollup,) = ledger.get_historical_rollups()
        assert rollup["upstream_attempts"] == 3
        assert rollup["estimated_cached_input_tokens"] == 12
        assert rollup["actual_cached_input_tokens"] == 0
        assert rollup["upstream_cache_hit_rate"] is None
        assert ledger.prune_expired_history(batch_size=1)["attempts"] == 0
    finally:
        ledger.close()


def test_maintenance_mutex_and_batch_yield_allow_reserve_and_settle(tmp_path):
    import threading

    clock = 2_000_000_000 - 100 * 86400
    ledger = BudgetLedger(tmp_path / "concurrent-maintenance.db", clock=lambda: clock)
    _seed_attempt(ledger, "expired", report=UsageReport(10, 2, source="actual"))
    clock += 100 * 86400
    yielded = threading.Event()
    resume = threading.Event()

    class PauseBetweenBatches:
        def is_set(self):
            return resume.is_set()

        def wait(self, _):
            yielded.set()
            return resume.wait(4)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            pruning = pool.submit(ledger.prune_expired_history, batch_size=1, _stop_event=PauseBetweenBatches())
            try:
                assert yielded.wait(2)
                assert ledger.prune_expired_history()["skipped_busy"]
                reserve = pool.submit(_seed_attempt, ledger, "live", report=UsageReport(10, 1, source="actual"))
                reserve.result(timeout=2)
                assert not pruning.done()
            finally:
                resume.set()
            assert pruning.result(timeout=2)["attempts"] == 1
        assert ledger.query_metrics()["upstream_attempts"] == 1
    finally:
        ledger.close()


@pytest.mark.parametrize("value", [1, 30, 73, 90, 3650])
def test_retention_validates_environment_and_policy(value, monkeypatch, tmp_path):
    from qq_voice_bridge import config as config_module
    from qq_voice_bridge.settings import validate_llm_policy

    monkeypatch.setattr(config_module, "load_dotenv", lambda **_: None)
    monkeypatch.setenv("LLM_BUDGET_RETENTION_DAYS", str(value))
    assert BridgeConfig.from_env(tmp_path / "unused").llm_budget_retention_days == value
    assert validate_llm_policy({"retention_days": value}) == {"retention_days": value}


@pytest.mark.parametrize("value", [True, 0, -1, 3651, 1.5, float("nan"), float("inf"), "30", None])
def test_retention_rejects_invalid_values(value):
    from qq_voice_bridge.settings import validate_llm_policy

    with pytest.raises(ValueError):
        validate_llm_policy({"retention_days": value})
    with pytest.raises(ValueError):
        BridgeConfig(llm_budget_retention_days=value).validate()


def test_retention_environment_defaults_and_rejects_invalid_strings(monkeypatch, tmp_path):
    from qq_voice_bridge import config as config_module

    monkeypatch.setattr(config_module, "load_dotenv", lambda **_: None)
    monkeypatch.delenv("LLM_BUDGET_RETENTION_DAYS", raising=False)
    assert BridgeConfig.from_env(tmp_path / "unused").llm_budget_retention_days == 90
    for raw in ("0", "-1", "3651", "1.5", "nan", "inf", "true", "abc"):
        monkeypatch.setenv("LLM_BUDGET_RETENTION_DAYS", raw)
        with pytest.raises(ValueError):
            BridgeConfig.from_env(tmp_path / "unused")


@pytest.mark.asyncio
async def test_runtime_maintenance_uses_hot_policy_and_stops_thread(tmp_path, monkeypatch):
    import threading

    clock = 2_000_000_000 - 40 * 86400
    settings = AccountSettingsStore(tmp_path / "settings.json")
    ledger = BudgetLedger(tmp_path / "async-maintenance.db", clock=lambda: clock)
    _seed_attempt(ledger, "old", report=UsageReport(6, 2, source="actual"))
    clock += 40 * 86400
    runtime = LLMRuntime(BridgeConfig(), settings=settings, ledger=ledger)
    entered = threading.Event()
    stopped = threading.Event()

    def wait_for_stop(*, _stop_event, **_):
        entered.set()
        if _stop_event.wait(3):
            stopped.set()
        return {}

    try:
        assert (await runtime.run_budget_maintenance())["attempts"] == 0
        settings.set_llm_policy({"retention_days": 30}, revision=0)
        assert (await runtime.run_budget_maintenance())["attempts"] == 1
        monkeypatch.setattr(ledger, "prune_expired_history", wait_for_stop)
        task = asyncio.create_task(runtime.run_budget_maintenance())
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set() and not runtime._maintenance_jobs
    finally:
        await runtime.close()
        ledger.close()


_ABSENT_CACHE = object()


def _provider_payload(provider, cache):
    totals = {"input_tokens": 20, "output_tokens": 4}
    if provider == "gemini":
        usage = {"promptTokenCount": 20, "candidatesTokenCount": 4}
        if cache is not _ABSENT_CACHE:
            usage["cachedContentTokenCount"] = cache
        return {"usageMetadata": usage}
    if provider == "agy-outer":
        usage = {"prompt_tokens": 20, "completion_tokens": 4}
        if cache is not _ABSENT_CACHE:
            usage["cachedContentTokenCount"] = cache
        return {"usage": usage}
    if provider in {"openai-chat", "deepseek", "deepseek-details"}:
        totals = {"prompt_tokens": 20, "completion_tokens": 4}
    if provider == "agy-flat":
        if cache is not _ABSENT_CACHE:
            totals["cachedContentTokenCount"] = cache
        return {"result": totals}
    if cache is not _ABSENT_CACHE:
        if provider in {"deepseek", "agy"}:
            totals["prompt_cache_hit_tokens" if provider == "deepseek" else "cached_input_tokens"] = cache
        else:
            key = "input_tokens_details" if provider == "openai" else "prompt_tokens_details"
            totals[key] = {"cached_tokens": cache}
    return {"result": {"usage": totals}} if provider == "agy" else {"usage": totals}


@pytest.mark.parametrize("provider", [
    "gemini", "openai", "openai-chat", "deepseek", "deepseek-details", "agy", "agy-flat", "agy-outer",
])
@pytest.mark.parametrize("cache,label,expected", [
    (12, "actual", 12), (0, "actual", 0), (_ABSENT_CACHE, "unavailable", 0),
    (True, "unavailable", 0), (-1, "unavailable", 0), ("3", "unavailable", 0),
    (float("nan"), "unavailable", 0), (float("inf"), "unavailable", 0),
    (3.0, "unavailable", 0), (21, "unavailable", 0),
])
def test_prompt_cache_provider_matrix(provider, cache, label, expected):
    from qq_voice_bridge._llm_budget import parse_usage

    payload = _provider_payload(provider, cache)
    report = parse_usage(payload, provider.split("-")[0])
    assert report is not None
    assert (report.input_tokens, report.output_tokens, report.source) == (20, 4, "actual")
    assert (report.cache_source, report.cached_input_tokens) == (label, expected)


def test_cache_parser_defends_against_malformed_usage_and_allows_valid_fallback():
    from qq_voice_bridge._llm_budget import parse_usage

    assert parse_usage(None, "gemini") is None
    assert parse_usage([], "openai") is None
    assert parse_usage({"usageMetadata": []}, "gemini") is None
    assert parse_usage({"usage": []}, "openai") is None
    assert parse_usage({"usage": {"input_tokens": True, "output_tokens": 1}}, "openai") is None
    assert parse_usage({"usage": {"input_tokens": 15, "output_tokens": 4,
                                 "input_tokens_details": 3}}, "openai").cache_source == "unavailable"
    assert parse_usage({"usage": {"input_tokens": 15, "output_tokens": 4,
                                 "input_tokens_details": {"cached_tokens": 16}}}, "openai").cache_source == "unavailable"
    assert parse_usage({"result": {"usage": {"prompt_tokens": 15, "completion_tokens": 4,
                                             "prompt_tokens_details": ["bad"]}}}, "agy").cache_source == "unavailable"
    report = parse_usage({"usage": {
        "input_tokens": 15, "output_tokens": 4, "input_tokens_details": None,
        "prompt_tokens_details": {"cached_tokens": 8},
    }}, "openai")
    assert report.cached_input_tokens == 8
    assert parse_usage({"usageMetadata": {
        "promptTokenCount": 20, "candidatesTokenCount": 1, "thoughtsTokenCount": 2,
    }}, "gemini").output_tokens == 3


def test_cache_metrics_and_legacy_sqlite_migration(tmp_path):
    path = tmp_path / "legacy-cache.db"
    ledger = BudgetLedger(path)
    _seed_attempt(ledger, "old-hit", report=UsageReport(20, 4, 8, "actual"))
    _seed_attempt(ledger, "old-zero", report=UsageReport(20, 4, 0, "actual"))
    ledger.close()
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE attempts DROP COLUMN cache_source")
    ledger = BudgetLedger(path)
    try:
        old = ledger.query_metrics()
        assert old["actual_cached_input_tokens"] == 8
        assert old["cache_reported_attempts"] == old["cache_unavailable_attempts"] == 1
        _seed_attempt(ledger, "zero", report=UsageReport(20, 4, 0, "actual", "actual"))
        _seed_attempt(ledger, "estimate", report=UsageReport(20, 4, 3, "estimated", "estimated"))
        _seed_attempt(ledger, "missing", report=UsageReport(20, 4, source="actual"))
        metrics = ledger.query_metrics()
        assert metrics["cached_input_tokens"] == 11
        assert metrics["actual_cached_input_tokens"] == 8 and metrics["estimated_cached_input_tokens"] == 3
        assert metrics["cache_reported_attempts"] == 2 and metrics["cache_unavailable_attempts"] == 2
        assert metrics["upstream_cache_hit_rate"] == 0.5 and metrics["cache_hit_rate"] == 2 / 5
        assert ledger.query_metrics(account_id="not-found")["upstream_cache_hit_rate"] is None
    finally:
        ledger.close()
