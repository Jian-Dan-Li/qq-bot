from __future__ import annotations

import asyncio
import sqlite3
import time
from dataclasses import replace
from unittest.mock import AsyncMock

import httpx
import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task
from qq_voice_bridge._daily_digest import DigestTask
from qq_voice_bridge._health_stats import HealthStats
from qq_voice_bridge._llm_budget import BUDGET_LIMIT_MESSAGE, BudgetDeniedError, BudgetLedger, UsageReport
from qq_voice_bridge._llm_context import ContextBuilder, ContextInput
from qq_voice_bridge._llm_resilience import ErrorCategory, ResilienceController, classify_llm_error
from qq_voice_bridge._llm_router import CallContext
from qq_voice_bridge._llm_runtime import LLMRuntime
from qq_voice_bridge.agy_client import AgyCliClient
from qq_voice_bridge.app import BridgeApplication
from qq_voice_bridge.llm_client import LLMError, _check_http_response
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.models import ChatMessage, ImageAttachment
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker

ACCOUNT = "10001"
GROUP = "88888"
USER = "20002"
BASE = CallContext(ACCOUNT, "group", GROUP, USER, "summary")


class FakeUpstream:
    def __init__(self, reply="offline reply"):
        self.calls = []
        self.respond = AsyncMock(return_value=(reply, UsageReport(30, 5, 4, "actual")))

    def factory(self, _config):
        return self

    async def complete_with_meta(self, system, prompt, **kwargs):
        self.calls.append((system, prompt, kwargs))
        return await self.respond()

    async def close(self):
        pass


@pytest.fixture
def stack(tmp_path):
    config = replace(
        _cfg(tmp_path), allowed_group_ids=frozenset({GROUP}), allowed_private_qq=frozenset({USER}),
        llm_budget_file=tmp_path / "budget.db", long_memory_file=tmp_path / "long.db",
        tts_emotion_refs_file=tmp_path / "refs.json", stickers_dir=tmp_path / "stickers",
        long_memory_enabled=False,
    )
    settings = AccountSettingsStore(config.settings_file, allowed_private_qq=config.allowed_private_qq)
    settings.set_mode(ACCOUNT, "text")
    ledger = BudgetLedger(config.llm_budget_file)
    upstream = FakeUpstream()
    runtime = LLMRuntime(config, settings, ledger=ledger, cloud_factory=upstream.factory)
    worker = BridgeWorker(
        config, settings, FakeLLM(fail=True), FakeTTS(config.outbox_dir), FakeTransport(),
        llm_runtime=runtime, health_stats=HealthStats(),
    )
    yield config, settings, ledger, upstream, runtime, worker
    ledger.close()


@pytest.mark.asyncio
async def test_smart_routing_and_authorized_downgrade(stack):
    config, settings, ledger, upstream, _, _ = stack
    config = replace(config, llm_model="standard", llm_light_model="light", llm_strong_model="strong",
                     llm_smart_routing_enabled=True, llm_max_context_chars=1500)
    models = []

    def factory(cfg):
        models.append(cfg.llm_model)
        return upstream

    runtime = LLMRuntime(config, settings, ledger=ledger, cloud_factory=factory)
    settings.set_llm_policy({"authorized_paid_models": ["light", "strong"]}, revision=0)
    for purpose in ("chat", "chime"):
        await runtime.invoke(replace(BASE, purpose=purpose), ContextInput("hi"))
    assert models == ["light"]
    await runtime.invoke(replace(BASE, purpose="ask"), ContextInput("debug this multi-step problem"))
    assert models[-1] == "strong"
    context = ContextInput("hi", history=(ChatMessage("user", "x" * 1400),))
    assert runtime.router.select_candidates(replace(BASE, purpose="chat", context_chars=1400))[0].model == "strong"
    await runtime.invoke(replace(BASE, purpose="chat"), context)
    settings.set_llm_policy({
        "authorized_paid_models": ["light", "strong"],
        "limits": {"models": {"gemini:strong": {"calls": 0}, "gemini:standard": {"calls": 0}}},
    }, revision=1)
    await runtime.invoke(replace(BASE, purpose="ask"), ContextInput("debug this"))
    with sqlite3.connect(config.llm_budget_file) as db:
        assert db.execute("SELECT model, degraded_from FROM attempts ORDER BY rowid DESC LIMIT 1").fetchone() == (
            "gemini:light", "gemini:strong",
        )
    await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_fallback, authorized, expected", [
    (True, False, False), (False, True, False), (True, True, True),
])
async def test_agy_origin_background_cloud_guard(stack, allow_fallback, authorized, expected):
    config, settings, ledger, upstream, _, _ = stack
    config = replace(config, agy_enabled=True, agy_fallback_to_cloud=allow_fallback)
    settings.set_llm_policy({"authorized_paid_models": [config.llm_model] if authorized else []}, revision=0)
    runtime = LLMRuntime(config, settings, ledger=ledger, cloud_factory=upstream.factory)
    ctx = replace(BASE, agy_origin=True, cloud_only=True)
    for action in (runtime.generate_handoff, runtime.extract_long_term_facts):
        if expected:
            assert await action("rules", "input", call_ctx=ctx) == "offline reply"
        else:
            with pytest.raises(LLMError):
                await action("rules", "input", call_ctx=ctx)
    assert len(upstream.calls) == (2 if expected else 0)
    if allow_fallback and not authorized:
        assert {row["kind"] for row in runtime.get_metrics()["alerts"]} == {"paid_blocked"}
    await runtime.close()


@pytest.mark.asyncio
async def test_worker_keeps_images_on_agy_route_and_bilingual_falls_back(stack):
    config, settings, ledger, upstream, _, _ = stack
    config = replace(config, agy_enabled=True, llm_provider="openai")
    settings.set_mode(ACCOUNT, "both", voice_language="ja")
    settings.set_group_policy(GROUP, {"llm_route": "agy"})
    upstream.respond.return_value = ('{"text":"hello","voice_ja":"also English"}',
                                     UsageReport(30, 5, source="actual"))
    agy = type("FakeAgy", (), {"complete_with_meta": upstream.complete_with_meta})()
    runtime = LLMRuntime(config, settings, ledger=ledger, agy_client=agy,
                         cloud_factory=lambda _: pytest.fail("vision was rerouted to cloud"))
    image = ImageAttachment("image/png", "YQ==")
    downloader = AsyncMock(return_value=[image])
    tts = FakeTTS(config.outbox_dir)
    worker = BridgeWorker(
        config, settings, FakeLLM(fail=True), tts, FakeTransport(), llm_runtime=runtime,
        image_downloader=downloader,
    )
    task = replace(_task("ask", "look at the image"), chat_type="group", target_id=GROUP,
                   quoted_context="quote", image_urls=("offline-image",))
    await worker.process_one(task)
    downloader.assert_awaited_once_with(task.image_urls)
    _, prompt, kwargs = upstream.calls[0]
    assert kwargs["images"] == (image,)
    assert kwargs["account_id"] == ACCOUNT and kwargs["chat_key"] == f"group:{GROUP}"
    assert kwargs["clear_generation"] == (0, 0, 0)
    assert "quote" in prompt and "look at the image" in prompt
    assert tts.calls == ["hello"] and tts.call_langs == [None]
    await worker.stop()
    await runtime.close()


def test_context_budget_and_invalidation():
    builder = ContextBuilder(recent_turns=1, summary_threshold_chars=90)
    history = (
        ChatMessage("user", "Project Atlas launches on January 17."),
        ChatMessage("assistant", "The launch date is confirmed."),
        ChatMessage("user", "latest question"), ChatMessage("assistant", "latest reply"),
    )
    context = ContextInput(
        "current question", "persona", "rules", ACCOUNT, f"group:{GROUP}", history,
        quotes=("necessary quote",), group_background=(
            "ha", "necessary quote", "[\u7fa4\u53cb#1234]: latest question",
            "a useful background", "a useful background", "x" * 5000,
        ),
    )
    built = builder.build(context, max_chars=290)
    assert built.stable_prefix == "persona\n\nrules"
    assert built.history == history[-2:]
    assert "Atlas" in built.leading_context
    assert built.dynamic_input.count("a useful background") == 1
    assert built.dynamic_input.count("necessary quote") == 1
    assert "latest question" not in built.dynamic_input and "x" * 100 not in built.dynamic_input
    assert built.dynamic_input.endswith("current question")
    for change in ({"persona": "new persona"}, {"history_revision": "new rev"},
                   {"clear_generation": (0, 0, 1)}, {"long_clear_generation": (0, 0, 1)}):
        changed = builder.build(replace(context, history=history[-2:], **change), max_chars=290)
        assert "Atlas" not in changed.leading_context


@pytest.mark.parametrize("dimension,limits", [
    ("global", {"global": {"tokens": 0}}),
    ("models", {"models": {"gemini:main": {"calls": 0}}}),
    ("groups", {"groups": {GROUP: {"tokens": 0}}}),
    ("users", {"users": {USER: {"calls": 0}}}),
])
def test_four_budget_dimensions_independent(dimension, limits):
    ledger = BudgetLedger()
    kwargs = dict(account_id=ACCOUNT, scope_group_id=GROUP, scope_user_id=USER,
                  model_id="gemini:main", purpose="chat", estimated_input_tokens=0,
                  estimated_output_tokens=0)
    with pytest.raises(BudgetDeniedError) as blocked:
        ledger.reserve("one", limits=limits, **kwargs)
    assert blocked.value.dimension == dimension
    ledger.reserve("one", limits={"global": {"tokens": None, "calls": None}}, **kwargs)
    ledger.release("one")
    ledger.reserve("two", limits={"global": {"calls": 1}}, **kwargs)
    ledger.settle("two", usage=UsageReport(19, 9, source="actual"), status="success", latency_ms=1)
    ledger.settle("two", usage=UsageReport(100, 10, source="actual"), status="success", latency_ms=1)
    with pytest.raises(BudgetDeniedError, match="tokens"):
        ledger.reserve("three", limits={"global": {"tokens": 27}}, **kwargs)
    assert ledger.query_metrics()["actual_input_tokens"] == 19
    ledger.close()


def test_crash_recovers_both_kinds_of_reservation(tmp_path):
    now = 1000
    path = tmp_path / "recovery.db"
    ledger = BudgetLedger(path, clock=lambda: now)
    for attempt in ("before-send", "after-send"):
        ledger.reserve(
            attempt, account_id=ACCOUNT, scope_group_id=GROUP, scope_user_id=USER,
            model_id="test", purpose="chat", estimated_input_tokens=11, estimated_output_tokens=2,
            limits={},
        )
    ledger.mark_committed("after-send")
    ledger.close()
    now += 301
    ledger = BudgetLedger(path, clock=lambda: now)
    with sqlite3.connect(path) as db:
        assert dict(db.execute("SELECT id,status FROM attempts")) == {
            "before-send": "released", "after-send": "unknown_outcome",
        }
    assert ledger.query_metrics()["estimated_input_tokens"] == 11
    ledger.close()


@pytest.mark.asyncio
async def test_parallel_requests_reserve_only_one_slot(stack):
    _, settings, _, upstream, runtime, _ = stack
    settings.set_llm_policy({"limits": {"global": {"calls": 1}}}, revision=0)
    entered, finish = asyncio.Event(), asyncio.Event()

    async def gated():
        entered.set()
        await finish.wait()
        return "reply", UsageReport(20, 3, source="actual")

    upstream.respond.side_effect = gated
    ctx = replace(BASE, purpose="chat")
    one = asyncio.create_task(runtime.invoke(ctx, ContextInput("one")))
    await entered.wait()
    losers = await asyncio.gather(*(runtime.invoke(ctx, ContextInput(str(i))) for i in range(5)),
                                  return_exceptions=True)
    assert all(isinstance(exc, BudgetDeniedError) for exc in losers)
    finish.set()
    assert await one == "reply"
    assert len(upstream.calls) == 1
    await runtime.close()


@pytest.mark.asyncio
async def test_shared_summary_billed_once_and_each_scope_isolated(stack):
    _, _, _, upstream, runtime, _ = stack
    entered, finish = asyncio.Event(), asyncio.Event()

    async def gated():
        entered.set()
        await finish.wait()
        return "summary", UsageReport(8, 2, source="actual")

    upstream.respond.side_effect = gated
    source = ContextInput("same input", persona="same persona")
    first = asyncio.create_task(runtime.invoke(BASE, source))
    await entered.wait()
    second = asyncio.create_task(runtime.invoke(BASE, source))
    third = asyncio.create_task(runtime.invoke(BASE, source))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    finish.set()
    assert await asyncio.gather(second, third) == ["summary", "summary"]
    assert await runtime.invoke(BASE, source) == "summary"
    metrics = runtime.get_metrics()
    assert metrics["upstream_attempts"] == 1 and metrics["actual_input_tokens"] == 8
    assert metrics["coalesced"] == 2 and metrics["application_cache_hits"] == 1
    for field, value in (("account_id", "another"), ("chat_target", "999"), ("sender_id", "100")):
        await runtime.invoke(replace(BASE, **{field: value}), source)
    for field, value in (("persona", "different"), ("clear_generation", (0, 0, 1)),
                         ("long_clear_generation", (0, 0, 1))):
        await runtime.invoke(BASE, replace(source, **{field: value}))
    assert len(upstream.calls) == 7
    await runtime.close()


@pytest.mark.parametrize("status,detail,kind", [
    (429, '{"error":{"code":"rate_limit_exceeded"}}', ErrorCategory.RATE_LIMITED),
    (429, '{"error":{"code":"insufficient_quota"}}', ErrorCategory.QUOTA_EXHAUSTED),
    (404, '{"error":{"code":"model_not_found"}}', ErrorCategory.MODEL_UNAVAILABLE),
    (503, "busy", ErrorCategory.UNKNOWN_OUTCOME),
])
def test_http_error_categories(status, detail, kind):
    with pytest.raises(LLMError) as error:
        _check_http_response(status, detail, "offline", secrets=(), retry_server_errors=True)
    outcome = classify_llm_error(error.value)
    assert outcome.error_kind == kind
    assert outcome.committed == (kind == ErrorCategory.UNKNOWN_OUTCOME)
    assert classify_llm_error(httpx.ConnectTimeout("offline")).error_kind == ErrorCategory.NETWORK


@pytest.mark.asyncio
async def test_network_retries_and_releases_but_read_timeout_never_resends(stack, monkeypatch):
    _, settings, _, upstream, runtime, _ = stack
    sleep = AsyncMock()
    monkeypatch.setattr("qq_voice_bridge._llm_resilience.random.uniform", lambda low, high: low)
    monkeypatch.setattr("qq_voice_bridge._llm_resilience.asyncio.sleep", sleep)
    settings.set_llm_policy({"limits": {"global": {"calls": 1}}}, revision=0)
    upstream.respond.side_effect = [httpx.ConnectError("offline"), httpx.ConnectTimeout("offline"),
                                    ("success", UsageReport(20, 3, source="actual"))]
    assert await runtime.invoke(replace(BASE, purpose="chat"), ContextInput("hello")) == "success"
    assert [call.args[0] for call in sleep.await_args_list] == [0.1, 0.2]
    settings.set_llm_policy({}, revision=1)
    upstream.respond.side_effect = httpx.ConnectError("offline")
    with pytest.raises(LLMError):
        await runtime.invoke(replace(BASE, purpose="chat"), ContextInput("short"), timeout_sec=0.05)
    assert len(upstream.calls) == 4 and sleep.await_count == 2
    upstream.respond.side_effect = httpx.ReadTimeout("offline")
    with pytest.raises(LLMError) as captured:
        await runtime.invoke(replace(BASE, purpose="chat"), ContextInput("uncertain"))
    assert captured.value.error_kind == ErrorCategory.UNKNOWN_OUTCOME
    assert len(upstream.calls) == 5 and runtime.get_metrics()["estimated_output_tokens"] > 0
    await runtime.close()


@pytest.mark.asyncio
async def test_background_slots_and_single_half_open_probe():
    controller = ResilienceController(background_concurrency=1, background_queue=1)
    async with controller.acquire_background_slot(time.monotonic() + 2):
        with pytest.raises(TimeoutError):
            async with controller.acquire_background_slot(time.monotonic() + 0.01):
                pytest.fail("queue admitted a second producer")
    async with controller.acquire_background_slot(time.monotonic() + 1):
        pass
    now = 0
    controller = ResilienceController(clock=lambda: now)
    controller.record_failure("gemini", "a", classify_llm_error(
        LLMError("rate", error_kind=ErrorCategory.RATE_LIMITED, committed=False),
    ))
    assert not controller.check_available("gemini", "a")
    now = 20
    assert controller.check_available("gemini", "a")

    async def competing_probe():
        return controller.check_available("gemini", "a")

    assert not await asyncio.create_task(competing_probe())
    controller.record_success("gemini", "a")
    assert controller.check_available("gemini", "a")


@pytest.mark.asyncio
async def test_worker_all_denied_private_summary_chime_and_private_digest(stack, monkeypatch):
    config, settings, _, upstream, runtime, worker = stack
    settings.set_llm_policy({"limits": {"global": {"calls": 0}}}, revision=0)
    await worker.process_one(_task("chat", "hello"))
    group_task = replace(_task("chat", "hello"), chat_type="group", target_id=GROUP, is_chime_in=True)
    await worker.process_one(group_task)
    summary = replace(group_task, is_chime_in=False, command="summary", ambient_context=("good morning",))
    await worker.process_one(summary)
    assert worker._transport.sent_texts == [
        ("private", USER, BUDGET_LIMIT_MESSAGE), ("group", GROUP, BUDGET_LIMIT_MESSAGE),
    ]
    assert worker.memory.summary() == []
    settings.set_llm_policy({"limits": {"groups": {GROUP: {"calls": 0}}}}, revision=1)
    settings.set_group_policy(GROUP, {
        "digest_enabled": True, "digest_target": "private", "digest_private_qq": USER, "digest_min_msgs": 1,
    })
    policy = settings.resolve_group_policy(GROUP, config)

    class Handler:
        _wall_clock = staticmethod(lambda: 10.0)

    worker.daily_digest.handler = Handler()
    monkeypatch.setattr("qq_voice_bridge._daily_digest._collect_group_summary_lines",
                        AsyncMock(return_value=["offline group transcript"]))
    task = DigestTask(
        request_id="digest", account_id=ACCOUNT, connection_id="conn-1", chat_type="private",
        target_id=USER, sender_id=USER, message_id="", command="digest", argument="2026-12-22",
        group_id=GROUP, manual=True, policy=policy, enqueued_monotonic=time.monotonic(),
    )
    await worker.process_one(task)
    assert len(worker._transport.sent_texts) == 2 and not upstream.calls
    status = worker.daily_digest.status(ACCOUNT)[GROUP]
    assert status["status"] == "skipped" and status["reason"] == "budget_denied:groups.calls"
    assert worker._health_stats.snapshot()["digest_skipped"] == 1
    settings.set_llm_policy({"limits": {"users": {USER: {"calls": 0}}}}, revision=2)
    await worker.process_one(task)
    assert worker._transport.sent_texts[-1][:2] == ("private", USER)
    with sqlite3.connect(config.llm_budget_file) as db:
        assert db.execute("SELECT group_id,user_id,purpose FROM attempts").fetchone() == (GROUP, "", "digest")
    await worker.stop()
    await runtime.close()


@pytest.mark.asyncio
async def test_app_routes_reply_summary_translation_and_closes_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    config = replace(_cfg(tmp_path), expected_self_qq=ACCOUNT, allowed_group_ids=frozenset({GROUP}),
                     allowed_private_qq=frozenset({USER}), long_memory_enabled=False)
    app = BridgeApplication(config, demo_mode=True)
    assert app._worker._llm_runtime is app._admin._llm_runtime is app._llm_runtime
    monkeypatch.setattr(app._llm, "generate_reply", AsyncMock(side_effect=AssertionError("legacy path")))
    complete = AsyncMock(side_effect=[
        ("reply", UsageReport(10, 2, source="actual")),
        ("summary", UsageReport(10, 2, source="actual")),
        ("\u3053\u3093\u306b\u3061\u306f", UsageReport(10, 2, source="actual")),
    ])
    monkeypatch.setattr(app._llm, "complete_with_meta", complete)
    app._settings.set_mode(ACCOUNT, "text")
    conn = app._demo_transport.session_state.connection_id
    try:
        await app._worker.process_one(_task("chat", "hello", conn_id=conn))
        await app._worker.process_one(replace(_task("summary", conn_id=conn), chat_type="group",
                                              target_id=GROUP, ambient_context=("morning",)))
        assert [row["content"] for row in app._demo_transport.recent_sent()] == [
            "\u3010\u7fa4\u804a\u7701\u6d41\u3011\nsummary", "reply",
        ]
        app._settings.set_mode(ACCOUNT, "both", voice_language="ja")
        tts = FakeTTS(app._config.outbox_dir)
        app._worker._tts = tts
        await app._worker.process_one(_task("say", "hello", conn_id=conn))
        assert tts.calls == ["\u3053\u3093\u306b\u3061\u306f"] and tts.call_langs == ["all_ja"]
        assert complete.await_count == 3
        assert app._llm_runtime.get_metrics()["upstream_attempts"] == 3
    finally:
        monkeypatch.setattr(app._admin, "stop", AsyncMock(side_effect=RuntimeError("stop failure")))
        with pytest.raises(RuntimeError, match="stop failure"):
            await app.stop()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        app._llm_ledger.overview_snapshot()


@pytest.mark.asyncio
async def test_agy_generation_change_rotates_without_resuming_stale_session(tmp_path, monkeypatch):
    config = replace(_cfg(tmp_path), agy_warm_pool_size=0)
    memory = LongTermMemoryStore(tmp_path / "long.db")
    client = AgyCliClient(config, memory)
    monkeypatch.setattr(client, "_binary_path", lambda: "offline-agy")
    monkeypatch.setattr(client, "_ensure_sandbox", lambda: tmp_path)
    turns = AsyncMock(side_effect=[("one", "session1"), ("two", "session2"), ("three", "session3")])
    monkeypatch.setattr(client, "_run_oneshot_turn", turns)
    kwargs = {"account_id": ACCOUNT, "chat_key": f"group:{GROUP}", "persona": "stable persona",
              "model_override": "light"}
    await client.complete_with_meta("rules", "first", clear_generation=(0, 0, 0), **kwargs)
    await client.complete_with_meta("rules", "second", clear_generation=(0, 0, 0), **kwargs)
    await client.complete_with_meta("rules", "after deletion", clear_generation=(0, 0, 1), **kwargs)
    assert [call.kwargs["conversation_id"] for call in turns.await_args_list] == [None, "session1", None]
    assert [call.kwargs["model"] for call in turns.await_args_list] == ["light"] * 3
    await client.close()
    memory.close()



@pytest.mark.asyncio
async def test_inflight_worker_reply_cannot_restore_deleted_memory(stack):
    _, _, _, upstream, runtime, worker = stack
    started, resume = asyncio.Event(), asyncio.Event()

    async def gated():
        started.set()
        await resume.wait()
        return "reply from stale context", UsageReport(10, 5, source="actual")

    upstream.respond.side_effect = gated
    task = _task("chat", "current message")
    processing = asyncio.create_task(worker.process_one(task))
    await started.wait()
    worker.memory.clear_chat(task.account_id, task.chat_key)
    resume.set()
    await processing
    assert worker._transport.sent_texts == []
    assert worker.memory.get_history(task.account_id, task.chat_key) == []
    assert runtime.get_metrics()["actual_input_tokens"] == 10
    await worker.stop()
    await runtime.close()


@pytest.mark.asyncio
async def test_worker_background_extraction_attributes_group_and_guard(stack):
    config, settings, _, upstream, runtime, worker = stack
    turns = [ChatMessage("user", "Project Atlas meets every Tuesday."),
             ChatMessage("assistant", "I'll remember that.")]
    upstream.respond.return_value = ("[]", UsageReport(12, 2, source="actual"))
    chat = f"group:{GROUP}"
    await worker._extract_facts_background(
        ACCOUNT, chat, USER, turns, worker.memory.get_clear_generation(ACCOUNT, chat),
        chat_type="group",
    )
    with sqlite3.connect(config.llm_budget_file) as db:
        assert db.execute("SELECT group_id,user_id,purpose FROM attempts").fetchone() == (
            GROUP, USER, "extract",
        )
    disabled_config = replace(config, agy_enabled=True, agy_fallback_to_cloud=False)
    disabled = LLMRuntime(disabled_config, settings, ledger=runtime.ledger, cloud_factory=upstream.factory)
    other = BridgeWorker(disabled_config, settings, FakeLLM(fail=True), FakeTTS(config.outbox_dir),
                         FakeTransport(), llm_runtime=disabled)
    await other._extract_facts_background(
        ACCOUNT, chat, USER, turns, other.memory.get_clear_generation(ACCOUNT, chat),
        chat_type="group", agy_origin=True,
    )
    assert len(upstream.calls) == 1
    await other.stop()
    await worker.stop()
    await disabled.close()
    await runtime.close()
