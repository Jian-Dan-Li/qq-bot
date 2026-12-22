from __future__ import annotations

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg
from qq_voice_bridge._llm_budget import BudgetLedger, UsageReport
from qq_voice_bridge._llm_context import ContextInput
from qq_voice_bridge._llm_resilience import CallAttemptOutcome, ErrorCategory
from qq_voice_bridge._llm_router import CallContext
from qq_voice_bridge._llm_runtime import LLMRuntime
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker

AUTH = {"Authorization": "Bearer offline-dashboard"}
MODEL = "gemini:primary"
ACCOUNT = "10001"


@pytest.fixture
def dashboard(tmp_path):
    config = replace(
        _cfg(tmp_path), admin_token="offline-dashboard", llm_model="primary",
        llm_light_model="light", llm_strong_model="strong", llm_paid_models_allowed=frozenset({"light"}),
        agy_enabled=True, agy_model="agy-primary", agy_strong_model="agy-strong",
        stickers_dir=tmp_path / "stickers", long_memory_file=tmp_path / "long.db",
    )
    settings = AccountSettingsStore(config.settings_file)
    transport = FakeTransport()
    worker = BridgeWorker(config, settings, FakeLLM(), FakeTTS(config.outbox_dir), transport)
    ledger = BudgetLedger()
    runtime = LLMRuntime(config, settings, ledger=ledger)
    admin = AdminServer(config, settings, transport, worker, llm_runtime=runtime)
    yield admin, runtime, settings, ledger, transport
    ledger.close()


def seed(ledger, account, attempt, tokens, model=MODEL):
    ledger.reserve(
        attempt, account_id=account, scope_group_id="888", scope_user_id="999",
        model_id=model, purpose="summary", estimated_input_tokens=10,
        estimated_output_tokens=10, limits={}, logical_id=attempt,
    )
    ledger.settle(attempt, usage=UsageReport(tokens, 3, 2, "actual"), status="success", latency_ms=12)
    ledger.record_logical(attempt, account_id=account, model_id=model)


@pytest.mark.asyncio
async def test_status_overview_metrics_ranges_and_account_scope(dashboard):
    admin, runtime, _, ledger, transport = dashboard
    seed(ledger, ACCOUNT, "one", 41)
    seed(ledger, "another", "two", 200)
    ledger.record_logical("cache", account_id=ACCOUNT, model_id=MODEL, cache_hit=True)
    ledger.record_logical("coalesced", account_id=ACCOUNT, model_id=MODEL, coalesced=True)
    ledger.record_event("paid_blocked", account_id=ACCOUNT, reason="authorization_required")
    ledger.record_event("budget_denied", account_id="another", reason="secret/token")
    runtime.resilience.record_failure("gemini", "primary", CallAttemptOutcome(
        False, True, ErrorCategory.RATE_LIMITED,
    ))
    async with TestClient(TestServer(admin.app)) as client:
        status = await (await client.get("/api/status", headers=AUTH)).json()
        assert status["session"]["account_id"] == ACCOUNT and status["llm_model"] == "primary"
        overview = status["llm_overview"]
        assert overview["actual_input_tokens"] == 41 and overview["alert_counts"] == {"paid_blocked": 1}
        assert overview["circuits"][0]["reason"] == "rate_limited"
        assert "trend" not in overview and "alerts" not in overview
        for value in ("24h", "7d"):
            response = await client.get(f"/api/llm/metrics?range={value}", headers=AUTH)
            assert response.status == 200
            data = await response.json()
            assert data["range_key"] == value and data["scope"] == "account"
            assert data["logical_requests"] == 3 and data["upstream_attempts"] == 1
            assert data["actual_output_tokens"] == 3 and data["estimated_input_tokens"] == 0
            assert data["cached_input_tokens"] == 2 and data["upstream_cache_hits"] == 1
            assert data["application_cache_hits"] == data["coalesced"] == data["cache_hit_rate"] == 1
            assert data["average_latency_ms"] == 12 and data["failure_rate"] == 0
            assert data["models"][MODEL]["actual_input_tokens"] == 41
            assert any(item["actual_input_tokens"] == 41 for item in data["trend"])
            assert {item["kind"] for item in data["alerts"]} == {"paid_blocked"}
        for query in ("range=12h", "range=24h&range=7d", "range="):
            assert (await client.get("/api/llm/metrics?" + query, headers=AUTH)).status == 400
        transport._state = replace(transport.session_state, connected=False)
        response = await client.get("/api/llm/metrics", headers=AUTH)
        data = await response.json()
        assert data["scope"] == "global" and data["actual_input_tokens"] == 241
        assert "secret/token" not in await response.text()


@pytest.mark.asyncio
async def test_metrics_cache_sources_and_aggregated_alert_counts(dashboard):
    admin, _, _, ledger, _ = dashboard

    def settle(attempt, report):
        ledger.reserve(
            attempt, account_id=ACCOUNT, scope_group_id="888", scope_user_id="999",
            model_id=MODEL, purpose="summary", estimated_input_tokens=10,
            estimated_output_tokens=10, limits={}, logical_id=attempt,
        )
        ledger.settle(attempt, usage=report, status="success", latency_ms=5)
        ledger.record_logical(attempt, account_id=ACCOUNT, model_id=MODEL)

    settle("hit", UsageReport(40, 5, 10, "actual", "actual"))
    settle("miss", UsageReport(20, 3, 0, "actual", "actual"))
    settle("estimated", UsageReport(15, 2, 4, "estimated", "estimated"))
    settle("missing", UsageReport(10, 1, source="actual"))
    ledger.record_event("paid_blocked", account_id=ACCOUNT, reason="authorization_required")
    ledger.record_event("paid_blocked", account_id=ACCOUNT, reason="authorization_required")
    ledger.record_event("budget_denied", account_id=ACCOUNT, reason="global")
    async with TestClient(TestServer(admin.app)) as client:
        response = await client.get("/api/llm/metrics?range=24h", headers=AUTH)
        assert response.status == 200
        data = await response.json()
        assert data["actual_cached_input_tokens"] == 10
        assert data["estimated_cached_input_tokens"] == 4
        assert data["cache_reported_attempts"] == 2
        assert data["cache_estimated_attempts"] == 1
        assert data["cache_unavailable_attempts"] == 1
        assert data["upstream_cache_hit_rate"] == 0.5
        alerts = {item["kind"]: item for item in data["alerts"]}
        assert alerts["paid_blocked"]["count"] == 2
        assert alerts["budget_denied"]["count"] == 1
        overview = (await (await client.get("/api/status", headers=AUTH)).json())["llm_overview"]
        assert overview["actual_cached_input_tokens"] == 10
        assert overview["estimated_cached_input_tokens"] == 4
        assert overview["upstream_cache_hit_rate"] == 0.5
        assert overview["alert_counts"] == {"paid_blocked": 2, "budget_denied": 1}


@pytest.mark.asyncio
async def test_safe_empty_status_and_metrics_without_runtime(dashboard):
    admin, _, settings, _, transport = dashboard
    empty = AdminServer(admin._config, settings, transport, admin._worker)
    async with TestClient(TestServer(empty.app)) as client:
        overview = (await (await client.get("/api/status", headers=AUTH)).json())["llm_overview"]
        assert overview["logical_requests"] == 0 and overview["circuits"] == []
        data = await (await client.get("/api/llm/metrics", headers=AUTH)).json()
        assert data["models"] == {} and data["alerts"] == [] and data["trend"] == []


@pytest.mark.asyncio
async def test_policy_get_patch_post_and_conflict(dashboard):
    admin, _, settings, _, _ = dashboard
    async with TestClient(TestServer(admin.app)) as client:
        route = "/api/llm/policy"
        response = await client.get(route, headers=AUTH)
        data = await response.json()
        assert response.status == 200 and data["revision"] == 0
        assert data["policy"]["cache_enabled"] is True
        assert data["policy"]["retention_days"] == 90
        models = {model["id"]: model for model in data["candidates"]}
        assert models[MODEL]["is_configured_default"]
        assert models["gemini:light"]["authorization_locked"]
        assert not models["gemini:strong"]["authorized"]
        assert models["agy:agy-strong"]["cost_class"] == "subscription"
        assert "offline-dashboard" not in await response.text()

        policy = {
            "smart_routing_enabled": True, "context_summary_enabled": False, "cache_enabled": False,
            "retention_days": 30,
            "authorized_paid_models": ["gemini:strong"],
            "limits": {
                "global": {"tokens": None, "calls": 0},
                "models": {MODEL: {"tokens": 500}},
                "groups": {"888": {"calls": 1}}, "users": {"999": {"tokens": 0}},
            },
        }
        response = await client.patch(route, json={"revision": 0, "policy": policy}, headers=AUTH)
        data = await response.json()
        assert response.status == 200 and data["revision"] == 1
        assert data["policy"] == policy
        assert next(model for model in data["candidates"] if model["id"] == "gemini:strong")["authorized"]
        assert (await client.patch(route, json={"revision": 0, "policy": {}}, headers=AUTH)).status == 409
        posted = await client.post(route, json={"revision": 1, "policy": {}}, headers=AUTH)
        posted_data = await posted.json()
        assert posted.status == 200 and posted_data["revision"] == 2
        assert posted_data["policy"]["retention_days"] == 90
        assert AccountSettingsStore(settings.path).get_llm_policy_and_revision() == ({}, 2)


@pytest.mark.asyncio
async def test_policy_bad_body_and_persisted_write_protection(dashboard, monkeypatch):
    admin, _, settings, _, _ = dashboard
    async with TestClient(TestServer(admin.app)) as client:
        route = "/api/llm/policy"
        for body in (
            {"policy": {}}, {"revision": True, "policy": {}},
            {"revision": 0, "policy": {"cache_enabled": 0}},
            {"revision": 0, "policy": {"authorized_paid_models": ["gemini:C:/Users/private"]}},
            {"revision": 0, "policy": {"limits": {"global": {"tokens": float("nan")}}}},
            {"revision": 0, "policy": {"limits": {"global": {"tokens": -1}}}},
            {"revision": 0, "policy": {"retention_days": True}},
            {"revision": 0, "policy": {"retention_days": 0}},
            {"revision": 0, "policy": {"retention_days": 3651}},
            {"revision": 0, "policy": {"retention_days": "30"}},
            {"revision": 0, "policy": {"retention_days": 1.5}},
            {"revision": 0, "policy": {"retention_days": None}},
        ):
            assert (await client.patch(route, headers=AUTH, json=body)).status == 400
        assert (await client.post(route, headers=AUTH, data="{")).status == 400
        assert (await client.patch(route, headers=AUTH, data=" " * (32 * 1024 + 1))).status == 413
        monkeypatch.setattr(settings, "_write_atomic",
                            lambda _: (_ for _ in ()).throw(OSError("C:/local/secret")))
        response = await client.post(route, headers=AUTH, json={"revision": 0, "policy": {}})
        assert response.status == 503 and "C:/local/secret" not in await response.text()
        settings.path.write_text("{", encoding="utf-8")
        unreadable = AccountSettingsStore(settings.path)
        protected = AdminServer(admin._config, unreadable, admin._transport, admin._worker)
        async with TestClient(TestServer(protected.app)) as other:
            response = await other.patch(route, headers=AUTH, json={"revision": 0, "policy": {}})
            assert response.status == 503 and settings.path.read_text(encoding="utf-8") == "{"


@pytest.mark.asyncio
async def test_reset_auth_host_and_csp_assets(dashboard):
    admin, runtime, _, _, _ = dashboard
    runtime.resilience.record_failure("gemini", "primary", CallAttemptOutcome(
        False, False, ErrorCategory.MODEL_UNAVAILABLE,
    ))
    async with TestClient(TestServer(admin.app)) as client:
        for method, path in (
            ("GET", "/api/llm/metrics"), ("GET", "/api/llm/policy"),
            ("PATCH", "/api/llm/policy"), ("POST", "/api/llm/policy"),
            ("POST", "/api/llm/reset-circuits"),
        ):
            assert (await client.request(method, path)).status == 401
            assert (await client.request(method, path, headers={**AUTH, "Host": "bad.test"})).status == 403
        reset = await client.post("/api/llm/reset-circuits", json={}, headers=AUTH)
        assert reset.status == 200 and await reset.json() == {"ok": True, "circuits": []}
        assert runtime.get_circuits() == []
        assert (await client.post("/api/llm/reset-circuits", data="x" * 1025, headers=AUTH)).status == 413
        index = await client.get("/")
        html = await index.text()
        assert html.index("/assets/admin.js") < html.index("/assets/admin-llm.js") < html.index("/assets/admin-status.js")
        assert 'href="#sec-llm"' in html and 'id="sec-llm"' in html
        assert "script-src 'self'" in index.headers["Content-Security-Policy"]
        asset = await client.get("/assets/admin-llm.js")
        assert asset.status == 200 and asset.content_type == "text/javascript"
        assert asset.headers["X-Content-Type-Options"] == "nosniff"
        assert "innerHTML" not in await asset.text()
        assert (await client.get("/assets/not-allowed.js")).status == 404


@pytest.mark.asyncio
async def test_metrics_discards_inflight_old_account(dashboard, monkeypatch):
    import threading

    admin, runtime, _, _, transport = dashboard
    entered = threading.Event()
    release = threading.Event()
    original = runtime.get_metrics

    def delayed(range_key, account):
        entered.set()
        if not release.wait(2):
            raise RuntimeError("test did not release metrics query")
        return original(range_key, account)

    monkeypatch.setattr(runtime, "get_metrics", delayed)
    async with TestClient(TestServer(admin.app)) as client:
        pending = asyncio.create_task(client.get("/api/llm/metrics", headers=AUTH))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            transport.switch_account("another", "conn-2")
        finally:
            release.set()
        assert (await pending).status == 409


@pytest.mark.asyncio
async def test_cache_policy_takes_effect_for_next_request(dashboard):
    admin, _, settings, ledger, _ = dashboard
    from types import SimpleNamespace

    upstream = AsyncMock(return_value=("offline summary", UsageReport(6, 1, source="actual")))
    cloud = SimpleNamespace(complete_with_meta=upstream)
    runtime = LLMRuntime(admin._config, settings, ledger=ledger, cloud_llm=cloud)
    ctx = CallContext(ACCOUNT, "group", "888", "999", "summary")
    input_data = ContextInput("same prompt")
    for _ in range(2):
        await runtime.invoke(ctx, input_data)
    assert upstream.await_count == 1
    settings.set_llm_policy({"cache_enabled": False}, revision=0)
    await asyncio.gather(runtime.invoke(ctx, input_data), runtime.invoke(ctx, input_data))
    assert upstream.await_count == 3
    settings.set_llm_policy({"cache_enabled": True}, revision=1)
    await runtime.invoke(ctx, input_data)
    assert upstream.await_count == 4
    await runtime.close()
