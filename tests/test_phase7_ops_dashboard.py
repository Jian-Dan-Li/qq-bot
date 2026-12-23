import asyncio
import os
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from qq_voice_bridge._backup_manager import BackupManager
from qq_voice_bridge._config_history import ConfigHistoryStore
from qq_voice_bridge._media_temp import TempMediaManager
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.models import SessionState
from qq_voice_bridge.settings import AccountSettingsStore


AUTH = {"Authorization": "Bearer test-secret"}
GET = ["ops/overview", "ops/trends", "ops/diagnostics", "ops/backups", "config/history", "config/diff"]
POST = ["ops/tasks/toggle", "ops/backups/action", "config/rollback"]


@pytest.fixture
def admin(tmp_path):
    cfg = BridgeConfig(admin_token="test-secret", settings_file=tmp_path / "modes.json",
                       stickers_dir=tmp_path / "stickers", outbox_dir=tmp_path / "out")
    transport = SimpleNamespace(session_state=SessionState(
        connected=True, authorized=True, account_id="42", nickname="", connection_id="1", reason=""))
    return AdminServer(cfg, AccountSettingsStore(cfg.settings_file), transport, SimpleNamespace(),
                       temp_media=TempMediaManager(cfg.outbox_dir), backup_manager=BackupManager(tmp_path),
                       proactive=Mock(stats_snapshot=lambda: {"sent": 1, "paused": 3}),
                       config_history=ConfigHistoryStore(tmp_path / "history.json"))


@pytest.mark.asyncio
async def test_ops_boundary(admin):
    async with TestClient(TestServer(admin.app)) as client:
        for route in GET + POST:
            call = client.get if route in GET else client.post
            url = "/api/" + route
            response = await call(url)
            assert response.status == 401
            assert response.headers["Cache-Control"] == "no-store"
            assert (await call(url, headers={**AUTH, "Host": "evil.test"})).status == 403


@pytest.mark.asyncio
async def test_ops_telemetry_and_tasks(admin, tmp_path):
    monitor = admin._ops_monitor
    monitor.record_error("tts", "timeout", "secret input")
    admin._tracer.record("secret input", stages_ms={"tts": 81}, service="tts", error_type="timeout")
    monitor.tasks.start("scheduler", asyncio.Event().wait, controllable=True)
    monitor.tasks.start("internal", asyncio.Event().wait)
    try:
        async with TestClient(TestServer(admin.app), headers=AUTH) as client:
            for path in GET[:-1]:
                res = await client.get("/api/" + path)
                assert res.status == 200, await res.text()
                assert res.headers["Cache-Control"] == "no-store"
                content = await res.text()
                assert all(s not in content
                           for s in ("secret input", "test-secret", tmp_path.name))
            overview = await (await client.get("/api/ops/overview")).json()
            assert overview["today"]["p95_ms"] == 81
            assert len(overview["components"]) == 8 and overview["online"]
            diag = await (await client.get("/api/ops/diagnostics")).json()
            assert diag["errors"][0]["count"] == 1
            assert diag["traces"][0]["stages_ms"]["tts"] == 81
            for period, hours in [("24h", 24), ("7d", 168), ("30d", 720)]:
                result = await (await client.get(
                    f"/api/ops/trends?range={period}&service=tts&error_type=timeout&page_size=2")).json()
                assert result["total"] == hours and len(result["items"]) == 2
                assert result["items"][0]["failures"] == 1
            assert (await client.get("/api/ops/trends?page=-1")).status == 400
            for name, action, expected in [("internal", "pause", 400), ("sh", "resume", 400),
                                           ("scheduler", "exec", 400), ("scheduler", "pause", 200),
                                           ("scheduler", "resume", 200)]:
                r = await client.post("/api/ops/tasks/toggle", json=dict(name=name, action=action))
                assert r.status == expected
    finally:
        await monitor.tasks.shutdown()


@pytest.mark.asyncio
async def test_ops_backup_and_cleanup(admin, tmp_path):
    db = sqlite3.connect(tmp_path / "long_memory.db")
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE facts(item)")
        db.commit()
        async with TestClient(TestServer(admin.app), headers=AUTH) as client:
            url = "/api/ops/backups/action"
            assert (await client.post(url, json={"action": "backup"})).status == 200
            res = await client.get("/api/ops/backups")
            assert tmp_path.name not in await res.text()
            result = await res.json()
            assert result["sqlite"]["long_memory.db"]["status"] == "ok"
            item, = result["backups"]
            assert item["verified"]
            name = item["name"]
            for prefix in ("/assets/", "/backups/", "/assets/backups/"):
                assert (await client.get(prefix + name)).status == 404
            for filename, expected in [(name, 200), ("../" + name, 400), ("long_memory.db", 400)]:
                assert (await client.post(url, json=dict(action="drill", filename=filename))).status == expected
            folder = admin._config.outbox_dir
            folder.mkdir()
            leased, old = folder / "tts-active.wav", folder / "tts-old.wav"
            for path in (leased, old):
                path.touch()
                os.utime(path, (1000000000, 1000000000))
            with admin._temp_media.lease(leased):
                assert (await client.post(url, json={"action": "cleanup_temp"})).status == 200
                assert leased.exists() and not old.exists()
    finally:
        db.close()


@pytest.mark.asyncio
async def test_history_cas_and_rollback(admin, tmp_path):
    async with TestClient(TestServer(admin.app), headers=AUTH) as client:
        route = "/api/proactive/pause"
        assert (await client.post(route, json=dict(paused=True))).status == 200
        changes = await asyncio.gather(*(client.post(route, json=dict(paused=False, expected_revision=1))
                                         for _ in range(2)))
        assert sorted(r.status for r in changes) == [200, 409]
        for url, patch in [("dialogue", {"reset": True}), ("voice-media", {"temp_policy": {"ttl_sec": 600}}),
                           ("llm", {"revision": 0, "policy": {"cache_enabled": True}})]:
            r = await client.post("/api/" + url + "/policy", json=dict(expected_revision=0, **patch))
            assert r.status == 409
        history = await client.get("/api/config/history")
        assert (await history.json())["current_revision"] == 2
        assert "test-secret" not in await history.text()
        diff = await (await client.get("/api/config/diff?from=1&to=2")).json()
        assert any(c["path"] == "proactive_policy.paused" and c["effect"] == "hot_reload"
                   for c in diff["changes"])
        rollback = "/api/config/rollback"
        payload = dict(target_revision=1, expected_revision=2, confirm=True)
        assert (await client.post(rollback, json={**payload, "confirm": 1})).status == 400
        r = await client.post(rollback, json=payload)
        assert r.status == 200, await r.text()
        assert admin._proactive.update_policy.call_args.args[0]["paused"]
        assert (await client.post(rollback, json=payload)).status == 409
        original = admin._settings.path.read_bytes()
        rev = admin._config_history.record_change("invalid", {}, {"sticker_prob": True, "api_key": "test-secret"})
        assert rev == 4
        assert "test-secret" not in admin._config_history.path.read_text(encoding="utf8")
        r = await client.post(rollback, json=dict(target_revision=rev, expected_revision=rev, confirm=True))
        assert r.status == 400 and admin._settings.path.read_bytes() == original
        assert admin._config_history.current_revision() == rev
        admin._config_history.record_change("metadata", {}, {"agy_model": "test-secret"})
        diff = await client.get("/api/config/diff?from=3&to=5")
        assert diff.status == 200 and "test-secret" not in await diff.text()



@pytest.mark.asyncio
async def test_budget_costs_and_archived_usage(admin):
    from qq_voice_bridge._llm_budget import BudgetLedger, UsageReport
    from qq_voice_bridge._llm_runtime import LLMRuntime

    now = 1800000000
    ledger = BudgetLedger(clock=lambda: now)
    admin._llm_runtime = LLMRuntime(admin._config, admin._settings, ledger=ledger)
    try:
        for attempt in ("older", "recent"):
            ledger.reserve(attempt, account_id="42", scope_group_id="", scope_user_id="",
                           model_id="model-a", purpose="summary", estimated_input_tokens=5,
                           estimated_output_tokens=3, limits={})
            ledger.settle(attempt, usage=UsageReport(5, 3, source="actual"), status="success", latency_ms=12)
            if attempt == "older":
                now += 12 * 86400
                ledger.prune_expired_history(retention_days=8)
        async with TestClient(TestServer(admin.app), headers=AUTH) as client:
            overview = await (await client.get("/api/ops/overview")).json()
            assert overview["llm"]["today"] == {"calls": 1, "tokens": 8}
            trend = await (await client.get("/api/ops/trends?range=30d")).json()
            assert trend["by_model"]["model-a"] == {"calls": 2, "tokens": 16}
            assert trend["by_scene"]["summary"]["tokens"] == 8
            assert trend["by_scene"]["archived"]["tokens"] == 8
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_rollback_history_io_failure_compensated(admin, monkeypatch):
    async with TestClient(TestServer(admin.app), headers=AUTH) as client:
        for paused in (True, False):
            assert (await client.post("/api/proactive/pause", json=dict(paused=paused))).status == 200
        original = admin._settings.path.read_bytes()
        monkeypatch.setattr(admin._config_history, "record_change", Mock(side_effect=OSError("private")))
        res = await client.post("/api/config/rollback", json=dict(target_revision=1, expected_revision=2,
                                                                 confirm=True))
        assert res.status == 503 and "private" not in await res.text()
        assert original == admin._settings.path.read_bytes()
        assert not admin._settings.get_proactive_policy()["paused"]
        assert admin._config_history.current_revision() == 2

