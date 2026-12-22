import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime

import httpx
import pytest

from qq_voice_bridge._llm_budget import SHANGHAI, BudgetDeniedError, BudgetLedger, UsageReport
from qq_voice_bridge._llm_cache import RequestKey, ScopedRequestCoalescer
from qq_voice_bridge._llm_context import ContextBuilder, ContextInput
from qq_voice_bridge._llm_resilience import ErrorCategory, ResilienceController, classify_llm_error
from qq_voice_bridge._llm_router import CallContext, ModelRouter
from qq_voice_bridge._llm_runtime import LLMRuntime
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.llm_client import CloudLLMClient, LLMError
from qq_voice_bridge.models import ChatMessage
from qq_voice_bridge.settings import AccountSettingsStore, LLMPolicyConflictError, validate_llm_policy


def test_budget_serializes_reservations_and_recovers_after_day_boundary(tmp_path):
    now = datetime(2026, 12, 22, 23, 59, tzinfo=SHANGHAI).timestamp()
    path = tmp_path / "budget.db"
    ledger = BudgetLedger(path, clock=lambda: now)
    second = BudgetLedger(path, clock=lambda: now)

    def reserve(store, attempt_id):
        try:
            store.reserve(
                attempt_id, account_id="a", scope_group_id="1", scope_user_id="2",
                model_id="gemini:low", purpose="summary", estimated_input_tokens=5,
                estimated_output_tokens=5, limits={"groups": {"1": {"calls": 1}}},
            )
        except BudgetDeniedError as exc:
            assert exc.dimension == "groups"
            return None
        return attempt_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda item: reserve(*item), [(ledger, "a"), (second, "b")]))
    accepted = [result for result in results if result]
    assert len(accepted) == 1
    ledger.mark_committed(accepted[0])
    ledger.close()
    second.close()
    now += 360
    ledger = BudgetLedger(path, clock=lambda: now)
    assert reserve(ledger, "day-two") == "day-two"
    for tokens in (25, 100):
        ledger.settle("day-two", usage=UsageReport(tokens, 8, 2, "actual"),
                      status="success", latency_ms=10)
    metrics = ledger.query_metrics()
    assert metrics["actual_input_tokens"] == 25
    assert metrics["estimated_input_tokens"] == 5
    assert metrics["upstream_attempts"] == 2
    assert metrics["upstream_cache_hits"] == 1
    ledger.close()


def test_policy_revision_validation_and_corruption(tmp_path):
    for invalid in (True, float("nan"), float("inf"), -1):
        with pytest.raises(ValueError):
            validate_llm_policy({"limits": {"global": {"calls": invalid}}})
    path = tmp_path / "settings.json"
    store = AccountSettingsStore(path)
    policy = {"limits": {"global": {"calls": 0, "tokens": None}}, "smart_routing_enabled": True}
    assert store.set_llm_policy(policy, revision=0) == 1
    with pytest.raises(LLMPolicyConflictError):
        store.set_llm_policy({}, revision=0)
    assert AccountSettingsStore(path).get_llm_policy_and_revision() == (policy, 1)
    path.write_text('{"llm_policy_revision": true}', encoding="utf-8")
    with pytest.raises(OSError):
        AccountSettingsStore(path).set_llm_policy({}, revision=0)
    assert path.read_text(encoding="utf-8") == '{"llm_policy_revision": true}'


def test_context_protects_latest_turn_quotes_and_request():
    history = (ChatMessage("user", "Earlier project Atlas was approved."),
               ChatMessage("assistant", "I remember."),
               ChatMessage("user", "Newest question"), ChatMessage("assistant", "Newest answer"))
    source = ContextInput("Current request", "persona", "rules", "1", "group:2",
                          history, ("Atlas project",), ("x" * 1000, "Newest question"),
                          ("Required quote",))
    result = ContextBuilder(recent_turns=1).build(source, max_chars=250)
    assert result.stable_prefix == "persona\n\nrules"
    assert result.history == history[-2:]
    assert "Atlas" in result.leading_context
    assert result.dynamic_input.endswith("Required quote\n\nCurrent request")
    assert "Newest question" not in result.dynamic_input


def test_router_blocks_unknown_paid_upgrades_and_cloud_fallback():
    config = BridgeConfig(agy_enabled=True, llm_smart_routing_enabled=True,
                          llm_strong_model="strong", agy_model="agy-standard")
    router = ModelRouter(config)
    decision = router.route(CallContext(chat_type="private", prompt="analyze"))
    assert [choice.model for choice in decision.candidates] == ["agy-standard"]
    assert not decision.relevant_blocked
    assert set(dict(decision.blocked_candidates)) == {
        f"gemini:{config.llm_model}", "gemini:strong",
    }
    choices = router.select_candidates(
        CallContext(chat_type="private", provider="gemini", prompt="reasoning"),
        {"model_cost_classes": {f"gemini:{config.llm_model}": "free"}},
    )
    assert choices == []
    cloud_ctx = CallContext(prompt="reasoning")
    choices = router.select_candidates(cloud_ctx, {"authorized_paid_models": ["gemini:strong"]})
    assert [choice.model for choice in choices] == ["strong", config.llm_model]


def test_circuit_allows_only_one_probe_after_quota_backoff():
    now = 0
    controller = ResilienceController(clock=lambda: now)
    controller.record_failure("gemini", "primary", classify_llm_error(
        LLMError("quota", error_kind=ErrorCategory.QUOTA_EXHAUSTED, committed=False),
    ))
    assert not controller.check_available("gemini", "other")
    now = 301
    assert controller.check_available("gemini", "other")
    assert not controller.check_available("gemini", "primary")
    controller.record_success("gemini", "other")
    assert controller.check_available("gemini", "primary")


@pytest.mark.asyncio
async def test_single_flight_waiter_cancellation_and_scope_isolation():
    helper = ScopedRequestCoalescer()
    started = asyncio.Event()
    finish = asyncio.Event()
    calls = 0

    async def produce():
        nonlocal calls
        calls += 1
        started.set()
        await finish.wait()
        return "result"

    key = RequestKey("a", "group", "1", "2", "persona", "summary", "model", "1",
                     "input", "media", (0, 0))
    first = asyncio.create_task(helper.run(key, produce))
    await started.wait()
    second = asyncio.create_task(helper.run(key, produce))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    finish.set()
    assert await second == ("result", False, True)
    assert await helper.run(key, produce) == ("result", True, False)
    assert await helper.run(replace(key, sender_id="3"), produce) == ("result", False, False)
    assert await helper.run(replace(key, memory_gen=(0, 1)), produce) == ("result", False, False)
    assert calls == 3
    await helper.close()


@pytest.mark.asyncio
async def test_runtime_retains_unknown_usage_without_retry_then_accounts_cache():
    mode = "timeout"
    calls = []

    def respond(request):
        calls.append(request.url.path)
        if mode == "timeout":
            raise httpx.ReadTimeout("test timeout")
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "summary"}]}}],
            "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 4,
                              "cachedContentTokenCount": 20},
        })

    config = BridgeConfig(gemini_api_key="test", llm_fallback_model="fallback",
                          llm_paid_models_allowed=frozenset({"fallback"}))
    ledger = BudgetLedger()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        runtime = LLMRuntime(config, ledger=ledger, cloud_factory=lambda cfg: CloudLLMClient(cfg, http))
        ctx = CallContext(account_id="a", chat_type="group", chat_target="1", sender_id="2",
                          purpose="summary")
        with pytest.raises(LLMError) as error:
            await runtime.summarize_group_chat("text", call_ctx=ctx)
        assert error.value.error_kind == ErrorCategory.UNKNOWN_OUTCOME
        assert len(calls) == 1
        mode = "ok"
        assert await runtime.summarize_group_chat("text", call_ctx=ctx) == "summary"
        assert await runtime.summarize_group_chat("text", call_ctx=ctx) == "summary"
        assert len(calls) == 2
        metrics = runtime.get_metrics()
        assert metrics["logical_requests"] == 3
        assert metrics["upstream_attempts"] == 2
        assert metrics["actual_input_tokens"] == 40
        assert metrics["estimated_output_tokens"] == config.llm_max_output_tokens
        assert metrics["application_cache_hits"] == metrics["upstream_cache_hits"] == 1
        await runtime.close()
    ledger.close()



@pytest.mark.asyncio
async def test_provider_quota_blocks_authorized_same_provider_fallback():
    models = []

    def respond(request):
        model = request.url.path.split("/")[-1].split(":")[0]
        models.append(model)
        if model == "default":
            return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "reply"}]}}],
        })

    config = BridgeConfig(gemini_api_key="test", llm_model="default", llm_fallback_model="fallback",
                          llm_paid_models_allowed=frozenset({"fallback"}))
    ledger = BudgetLedger()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        runtime = LLMRuntime(config, ledger=ledger, cloud_factory=lambda cfg: CloudLLMClient(cfg, http))
        # A provider-wide quota must stop even an explicitly authorized same-provider fallback.
        with pytest.raises(LLMError) as error:
            await runtime.generate_reply("text")
        assert error.value.error_kind == ErrorCategory.QUOTA_EXHAUSTED
        assert models == ["default"]
        metrics = runtime.get_overview()
        assert metrics["upstream_attempts"] == 1
        assert metrics["estimated_input_tokens"] == 0
        assert any(event["reason"] == "quota_exhausted" for event in metrics["alerts"])
        await runtime.close()
    ledger.close()
