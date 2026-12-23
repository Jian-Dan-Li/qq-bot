import asyncio
import gc
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from qq_voice_bridge._llm_budget import BudgetLedger, UsageReport, estimate_tokens
from qq_voice_bridge._llm_context import ContextBuilder, ContextInput
from qq_voice_bridge._llm_pricing import (
    BILLING_MODES, cost_estimation_defaults, estimate_model_cost, validate_cost_estimation,
)
from qq_voice_bridge._llm_resilience import ErrorCategory
from qq_voice_bridge._llm_router import CallContext
from qq_voice_bridge._llm_runtime import LLMRuntime
from qq_voice_bridge.agy_client import AgyCliClient, AgyError, _WarmEntry
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.llm_client import CloudLLMClient, LLMError, LLMRetryableError
from qq_voice_bridge.models import ChatMessage


PAID = dict(billing_mode="pay_as_you_go", input_per_1m=2, output_per_1m=4, cached_input_per_1m=0.5)
CTX = CallContext("bot", "group", "100", "200", "ask", provider="agy", stateless=True)


def policy(entry):
    return dict(enabled=True, currency="CNY", models={"m": entry})


def test_pricing_defaults():
    defaults = cost_estimation_defaults()
    assert defaults == {"enabled": False, "currency": "USD", "models": {}}
    defaults["models"]["m"] = PAID
    assert not cost_estimation_defaults()["models"]
    assert estimate_model_cost("m", input_tokens=10, output_tokens=20) == dict(
        enabled=False, status="disabled", estimated_cost=None, billing_mode="unknown",
        currency="USD", is_estimate=True, disclaimer="参考估算（未启用）",
    )


@pytest.mark.parametrize("mode", BILLING_MODES)
def test_pricing_modes(mode):
    settings = validate_cost_estimation(policy(PAID if mode == "pay_as_you_go" else {"billing_mode": mode}))
    result = estimate_model_cost("provider/m", input_tokens=1_000_000, output_tokens=500_000,
                                 cached_input_tokens=200_000, policy=settings)
    assert result["billing_mode"] == mode and result["currency"] == "CNY"
    assert result["status"] == ("estimated" if mode == "pay_as_you_go" else mode)
    assert result["estimated_cost"] == {"free": 0.0, "pay_as_you_go": 3.7}.get(mode)
    assert result["is_estimate"] and "非真实账单" in result["disclaimer"]


def test_price_lookup_and_incomplete_rates():
    settings = policy(dict(PAID, cached_input_per_1m=None))
    for name in ("other", "m"):
        result = estimate_model_cost(name, input_tokens=11, output_tokens=2, cached_input_tokens=3,
                                     policy=settings)
        assert result["status"] == "unknown" and result["estimated_cost"] is None
    assert estimate_model_cost("agy:m", input_tokens=11, output_tokens=2, policy=settings,
                               has_estimated_usage=True)["status"] == "partial_estimate"
    settings["models"]["agy:m"] = {"billing_mode": "free"}
    assert estimate_model_cost("agy:m", input_tokens=1, output_tokens=1, policy=settings)["status"] == "free"


@pytest.mark.parametrize("bad", [True, -1, float("nan"), float("inf"), None, "1", 10**400])
@pytest.mark.parametrize("field", ["input_per_1m", "output_per_1m", "cached_input_per_1m"])
def test_invalid_rates(field, bad):
    with pytest.raises(ValueError):
        validate_cost_estimation(policy({**PAID, field: bad}))


@pytest.mark.parametrize("bad", [
    None, {"enabled": 1}, {"currency": "USD\n"}, {"extra": 0}, {"models": []},
    policy({"billing_mode": "invalid"}), policy(dict(PAID, extra=1)),
    {"models": {str(n): PAID for n in range(101)}},
    *({"models": {name: PAID}} for name in ("../x", "<x>", "a\n", "", "__proto__", "x\x00", 1)),
])
def test_invalid_settings(bad):
    with pytest.raises(ValueError):
        validate_cost_estimation(bad)


def reserve(ledger, key, account="a"):
    ledger.reserve(key, account_id=account, scope_group_id="", scope_user_id="", model_id="m",
                   purpose="ask", estimated_input_tokens=7, estimated_output_tokens=5, limits={})


def test_fast_restart_and_legacy_migration(tmp_path):
    path = tmp_path / "ledger.db"
    ledger = BudgetLedger(path, clock=lambda: 1000)
    reserve(ledger, "legacy")
    ledger._db.execute("ALTER TABLE attempts DROP COLUMN instance_id")
    ledger.close()
    ledger = BudgetLedger(path, clock=lambda: 1001)
    reserve(ledger, "sent")
    reserve(ledger, "unsent")
    ledger.mark_committed("sent")
    assert ledger.recover_stale_reservations(300, include_foreign_instances=True) == 0
    ledger.close()
    ledger = BudgetLedger(path, clock=lambda: 1002)
    try:
        assert dict(ledger._db.execute("SELECT id,status FROM attempts")) == {
            "sent": "unknown_outcome", "unsent": "released", "legacy": "reserved",
        }
        assert ledger.recover_stale_reservations(300) == 0
        assert ledger.recover_stale_reservations(1) == 1
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_periodic_recovery():
    now = 1000
    ledger = BudgetLedger(clock=lambda: now)
    runtime = LLMRuntime(BridgeConfig(), ledger=ledger)
    try:
        reserve(ledger, "sent")
        ledger.mark_committed("sent")
        now += 301
        await runtime.run_budget_maintenance()
        assert ledger.ops_usage_detailed() == [("m", 1, 7, 5, 0, 0, 0, 7, 5, 0)]
    finally:
        await runtime.close()
        ledger.close()


def test_detailed_partial_archive():
    now = 1_700_000_000
    ledger = BudgetLedger(clock=lambda: now)
    try:
        for n in range(2):
            reserve(ledger, str(n))
            ledger.settle(str(n), usage=UsageReport(8, 2, 3, "actual"), status="failed", latency_ms=2)
        now += 15 * 86400
        reserve(ledger, "new")
        ledger.release("new", committed=True)
        reserve(ledger, "other", "b")
        ledger.release("other", submitted=True)
        reserve(ledger, "pending")
        for _ in range(3):
            assert ledger.ops_usage_detailed(720, "a") == [("m", 3, 23, 9, 6, 16, 4, 7, 5, 2)]
            assert ledger.ops_usage_detailed()[0][1] == 4
            assert ledger.ops_usage_detailed(24, "a") == [("m", 1, 7, 5, 0, 0, 0, 7, 5, 0)]
            ledger.prune_expired_history(retention_days=9, batch_size=1, max_batches=1)
    finally:
        ledger.close()


@pytest.mark.parametrize("limit", [0, 1, 7, 60, 320, 1000, 2000])
def test_fixed_context_bound(limit):
    source = ContextInput("question", "p" * 80, "rule", quotes=("quote" * 50,),
                          dialogue_guidance="guide" * 100, facts=("fact about something",),
                          history=(ChatMessage("user", "previous"),), group_background=("background text",))
    built = ContextBuilder().build(source, max_chars=limit)
    sections = (built.stable_prefix, built.leading_context, built.dynamic_input)
    assert len("\n\n".join(filter(None, sections))) + sum(len(m.content) + 12 for m in built.history) <= limit
    assert built.dynamic_input.endswith("question"[:limit])
    assert built == ContextBuilder().build(source, max_chars=limit)
    assert built.dialogue_guidance in built.dynamic_input


@pytest.mark.asyncio
async def test_committed_no_fallback(monkeypatch):
    client = CloudLLMClient(BridgeConfig(llm_model="primary", llm_fallback_model="other"))
    dispatch = AsyncMock(side_effect=LLMRetryableError("timeout", committed=True))
    monkeypatch.setattr(client, "_dispatch_with_model", dispatch)
    try:
        with pytest.raises(LLMRetryableError):
            await client._dispatch("system", [], "question")
        assert dispatch.await_count == 1
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_active_pool_and_locks(tmp_path, monkeypatch):
    client = AgyCliClient(BridgeConfig(agy_warm_pool_size=1), clock=lambda: 100000)
    client._active_turns["a"] = asyncio.Event()
    client._warm_pool["a"] = _WarmEntry("a", SimpleNamespace(returncode=None), "", "", last_used=0)
    fallback = AsyncMock(return_value=("reply", "id"))
    monkeypatch.setattr(client, "_run_oneshot_turn", fallback)
    async with client._get_session_lock("a") as _:
        assert client._get_session_lock("a").locked()
        await client._run_warm_turn("b", "hi", conversation_id=None, sandbox_root=tmp_path,
                                    binary="offline", model="m", effort="", timeout_sec=1)
    fallback.assert_awaited_once()
    assert list(client._warm_pool) == ["a"]
    for n in range(100):
        async with client._get_session_lock(str(n)):
            pass
    gc.collect()
    assert not client._session_locks


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["missing", "cumulative", "error", "eof"])
async def test_agy_stream_usage(tmp_path, monkeypatch, terminal):
    client = AgyCliClient(BridgeConfig(agy_enabled=True, agy_model="m"))
    monkeypatch.setattr(client, "_binary_path", lambda: "offline")
    monkeypatch.setattr(client, "_ensure_sandbox", lambda: tmp_path)
    lines = [{"event": "step_update", "step_update": {"usage": {"input_tokens": 4, "output_tokens": 2}}}] * 2
    if terminal == "error":
        lines.append({"event": "error", "error": "rate limit"})
    elif terminal != "eof":
        lines.append({"event": "result", "result": {"response": "ok"}})
        if terminal == "cumulative":
            lines[-1]["usage"] = {"input_tokens": 12, "output_tokens": 6}
    proc = Mock(returncode=None)
    proc.stdin.drain = AsyncMock()
    proc.stdout.readline = AsyncMock(side_effect=[json.dumps(line).encode() for line in lines] + [b""])
    monkeypatch.setattr(client, "_start_entry", AsyncMock(return_value=_WarmEntry("", proc, "", "")))
    monkeypatch.setattr(client, "_stop_entry", AsyncMock())
    if terminal in {"error", "eof"}:
        with pytest.raises(AgyError) as caught:
            await client.complete_with_meta("", "hi")
        usage = caught.value.usage
        assert caught.value.committed
    else:
        _, usage = await client.complete_with_meta("", "hi")
    assert usage == (UsageReport(12, 6, source="actual") if terminal == "cumulative"
                     else UsageReport(8, 4, source="actual"))


@pytest.mark.asyncio
async def test_stateless_oneshot_and_wrapped_estimate(tmp_path, monkeypatch):
    config = BridgeConfig(agy_enabled=True, agy_model="m", agy_fallback_to_cloud=False)
    memory = Mock()
    client = AgyCliClient(config, memory)
    monkeypatch.setattr(client, "_binary_path", lambda: "offline")
    monkeypatch.setattr(client, "_ensure_sandbox", lambda: tmp_path)
    oneshot = AsyncMock(return_value=("ok", "id"))
    monkeypatch.setattr(client, "_run_oneshot_turn", oneshot)
    ledger = BudgetLedger()
    runtime = LLMRuntime(config, ledger=ledger, agy_client=client)
    try:
        await runtime.invoke(CTX, ContextInput("hi", chat_key="group:100"))
        assert not memory.mock_calls
        assert oneshot.await_args.kwargs["conversation_id"] is None
        row = ledger.ops_usage_detailed()[0]
        assert row[7] >= estimate_tokens(oneshot.await_args.args[0])
        assert row[8] >= config.llm_max_output_tokens
    finally:
        await runtime.close()
        ledger.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("actual", [True, False])
async def test_runtime_usage_on_error(actual):
    config = BridgeConfig(agy_enabled=True, agy_model="m", agy_fallback_to_cloud=False)
    error = AgyError("rate limited", usage=UsageReport(18 if actual else 0, 0, source="actual"))
    error.committed = False
    error.error_kind = ErrorCategory.RATE_LIMITED
    client = SimpleNamespace(complete_with_meta=AsyncMock(side_effect=error))
    ledger = BudgetLedger()
    runtime = LLMRuntime(config, ledger=ledger, agy_client=client)
    try:
        with pytest.raises(LLMError) as caught:
            await runtime.invoke(CTX, ContextInput("hi"))
        assert caught.value.committed is actual
        assert client.complete_with_meta.await_count == 1
        row = ledger._db.execute("SELECT status, committed, input, source FROM attempts").fetchone()
        if actual:
            assert tuple(row) == ("failed", 1, 18, "actual")
        else:
            assert row["status"] == "released"
    finally:
        await runtime.close()
        ledger.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 503])
async def test_unknown_http_outcomes_do_not_resend(status):
    calls = []

    class Stalled(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b" "
            await asyncio.sleep(2)

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, stream=Stalled()) if status == 200 else httpx.Response(503, text="busy")

    cfg = BridgeConfig(llm_provider="gemini", llm_model="primary", llm_fallback_model="backup",
                       gemini_api_key="offline", llm_timeout_sec=0.05)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(LLMRetryableError) as caught:
            await CloudLLMClient(cfg, http)._dispatch("", [], "question")
    assert caught.value.committed and len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [None, UsageReport(1, 1, source="estimated")])
async def test_visible_output_above_reservation(missing):
    config = BridgeConfig(agy_enabled=True, agy_model="m", agy_fallback_to_cloud=False,
                          llm_max_output_tokens=64)
    client = SimpleNamespace(complete_with_meta=AsyncMock(return_value=("界" * 90, missing)))
    ledger = BudgetLedger()
    runtime = LLMRuntime(config, ledger=ledger, agy_client=client)
    try:
        await runtime.invoke(CTX, ContextInput("question"))
        row = ledger.ops_usage_detailed()[0]
        assert row[7] >= estimate_tokens("question") and row[8] >= 90
    finally:
        await runtime.close()
        ledger.close()
