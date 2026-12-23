import asyncio
import json
import sqlite3
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS, _task
from qq_voice_bridge._diagnostics import run_config_self_check
from qq_voice_bridge._llm_budget import BudgetDeniedError
from qq_voice_bridge._proactive import ProactiveRequest
from qq_voice_bridge._trace import STAGES
from qq_voice_bridge.app import BridgeApplication
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.onebot_client import OneBotWSClient
from qq_voice_bridge.settings import AccountSettingsStore


def config(root):
    return BridgeConfig(
        settings_file=root / "settings.json", memory_file=root / "memory.json",
        long_memory_file=root / "memory.db", stickers_dir=root / "stickers",
        tts_emotion_refs_file=root / "refs.json", outbox_dir=root / "outbox",
        allowed_private_qq=frozenset({"20002"}), expected_self_qq="10001",
    )


async def turn(app, text):
    transport = app._worker._transport = FakeTransport()
    await app._dispatch_event(dict(
        post_type="message", message_type="private", self_id="10001", user_id="20002",
        message_id=text, message=[dict(type="text", data={"text": text})],
    ), transport.session_state)
    await app._worker.process_one(app._worker._queue.popleft())
    return transport.sent_texts[-1][2]


@pytest.mark.asyncio
async def test_preferences_and_frequency_survive_restart(tmp_path):
    cfg = config(tmp_path)
    morning = ProactiveRequest("morning_greeting", "10001", "20002", explicit_authorization=True)
    night = replace(morning, kind="night_greeting")
    first = BridgeApplication(cfg)
    try:
        first._settings.set_proactive_policy(dict(
            enabled=True, quiet_hours_enabled=False, allow_users=["20002"], hourly_limit=1,
        ))
        assert "停止" in await turn(first, "关闭早安问候")
        assert first._proactive.evaluate(night).allowed
        first._proactive.record_proactive_sent(night)
    finally:
        await first.stop()
    second = BridgeApplication(cfg)
    try:
        assert second._proactive.evaluate(morning).reason == "opt_out"
        assert second._proactive.evaluate(night).reason == "hourly_limit"
        assert "停止" in await turn(second, "不要再打扰我")
    finally:
        await second.stop()
    third = BridgeApplication(cfg)
    try:
        third._settings.set_proactive_policy(dict(hourly_limit=3, min_interval_sec=0))
        assert third._proactive.evaluate(night).reason == "opt_out"
        assert "恢复" in await turn(third, "重新订阅早安问候")
        assert third._proactive.evaluate(morning).allowed
        assert third._proactive.evaluate(night).reason == "opt_out"
        third._settings.set_proactive_policy({"deny_users": ["20002"]})
        assert "恢复" in await turn(third, "恢复主动消息")
        assert third._proactive.evaluate(night).reason == "denied"
    finally:
        await third.stop()


@pytest.mark.asyncio
async def test_failed_refusal_is_conservative(tmp_path, monkeypatch):
    app = BridgeApplication(config(tmp_path))
    try:
        def unavailable():
            raise sqlite3.OperationalError("unavailable")

        monkeypatch.setattr(app._proactive_state, "_clock", unavailable)
        text = await turn(app, "退订提醒")
        assert "保存失败" in text and "暂时拦截" in text and "已按" not in text
        assert app._proactive_state.is_opted_out("10001", "20002", "reminder")
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_worker_trace_and_recovery(tmp_path):
    app = BridgeApplication(config(tmp_path))
    worker = app._worker
    worker._transport = FakeTransport()
    worker._tts = FakeTTS(app.config.outbox_dir)
    worker._llm = FakeLLM(reply="private-reply")
    worker._llm_runtime = None
    try:
        app._settings.set_mode("10001", "both", active_account_id="10001")
        assert worker.tracer is app._admin._tracer
        assert worker.ops_monitor is app._admin._ops_monitor
        task = _task("chat", "private-question")
        await worker.process_one(task)
        row, = worker.tracer.recent_traces()
        assert row["trace_id"] == task.request_id
        assert set(row["stages_ms"]) == set(STAGES)
        worker._llm.fail = True
        await worker.process_one(_task("chat", "private-question"))
        assert worker.tracer.recent_traces()[0]["error_type"] == "service_error"
        worker._llm.generate_reply = AsyncMock(side_effect=BudgetDeniedError("global", "tokens"))
        await worker.process_one(_task("chat", "private-question"))
        assert worker.tracer.recent_traces()[0]["error_type"] == "budget_denied"
        worker._llm = FakeLLM()
        await worker.process_one(_task("chat", "private-question"))
        summary = worker.tracer.summary_snapshot()
        assert summary["total"] == 4 and 0 < summary["p50_ms"] <= summary["p95_ms"]
        assert "private-" not in str((worker.tracer.recent_traces(), worker.ops_monitor.diagnostics_snapshot()))
        for service in ("budget", "llm"):
            assert worker.ops_monitor.overview_snapshot()["components"][service]["status"] == "healthy"
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_supervised_jobs(tmp_path, monkeypatch):
    app = BridgeApplication(config(tmp_path))
    for obj in (app._admin, app._ws_client):
        monkeypatch.setattr(obj, "start", AsyncMock())
    registry = app._ops_monitor.tasks
    failed = asyncio.Event()
    running = asyncio.Event()

    async def flaky():
        if not failed.is_set():
            failed.set()
            raise RuntimeError("private-detail")
        running.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(app, "_periodic_cleanup_loop", flaky)
    try:
        await app.start()
        await asyncio.wait_for(failed.wait(), 2)
        jobs = registry.snapshot()
        assert jobs["outbox-cleanup"]["status"] == "recovering"
        assert {k for k, v in jobs.items() if v["controllable"]} == {
            "scheduler", "daily-digest", "outbox-cleanup", "backup-maintenance",
        }
        assert not registry.start("scheduler", flaky)
        assert not await registry.pause("llm-budget-maintenance")
        await asyncio.wait_for(running.wait(), 5)
        assert await registry.pause("scheduler")
        assert registry.resume("scheduler") and not registry.resume("scheduler")
        await asyncio.sleep(0)
        tasks = [registry.task_for(name) for name in jobs]
    finally:
        await app.stop()
    assert all(t.done() for t in tasks) and not registry.snapshot()
    assert not app._proactive_state.integrity_ok()


@pytest.mark.asyncio
async def test_backup_cycle_drill_and_corruption(tmp_path):
    app = BridgeApplication(replace(config(tmp_path), backups_dir=tmp_path / "archives"))
    try:
        manager = app._backup_manager
        assert app._admin._backup_manager is manager
        assert app._proactive.opt_out_user("10001", "20002")
        app._settings.set_backup_policy({"enabled": False})
        await asyncio.to_thread(app._maintain_backups)
        assert not manager.backup_dir.exists()
        app._settings.set_backup_policy({"enabled": True})
        await asyncio.to_thread(app._maintain_backups)
        backup, = manager.backup_dir.glob("*-proactive_state.db")
        drill = manager.run_restore_drill(backup)
        assert drill["ok"] and drill["row_counts"]["proactive_opt_outs"] == 1
        await asyncio.to_thread(app._maintain_backups)
        assert list(manager.backup_dir.glob("*-proactive_state.db")) == [backup]
        check = run_config_self_check(app.config, app._settings, proactive_state=app._proactive_state,
                                      backup_manager=manager)
        assert len(check["items"]) == 11
    finally:
        await app.stop()
    app.config.proactive_state_db_file.write_bytes(b"damaged")
    assert manager.backup_all()["proactive_state.db"] is None
    assert app.config.proactive_state_db_file.read_bytes() == b"damaged"
    assert manager.verify_backup(backup)


def test_snapshot_atomic_and_sanitized(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"account_modes": {"10001": "voice"}}))
    store = AccountSettingsStore(path, default_persona="private-persona")
    old = store.export_sanitized_snapshot()
    assert "private-persona" not in str(old)
    store.set_backup_policy({"keep_count": 9})
    store.set_mode("10001", "text", active_account_id="10001")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        store.apply_rollback_snapshot(old | {"backup_policy": {"keep_count": True}})
    with monkeypatch.context() as patch:
        def fail(payload):
            raise OSError
        patch.setattr(store, "_write_atomic", fail)
        with pytest.raises(OSError):
            store.apply_rollback_snapshot(old)
    assert path.read_bytes() == before and store.get_mode("10001") == "text"
    store.apply_rollback_snapshot(old)
    assert AccountSettingsStore(path).export_sanitized_snapshot() == old
    path.write_bytes(b"{")
    with pytest.raises(OSError):
        AccountSettingsStore(path).set_backup_policy({"enabled": False})
    assert path.read_bytes() == b"{"


@pytest.mark.asyncio
async def test_onebot_health_backoff_and_reset(tmp_path, monkeypatch):
    events, delays = [], []
    client = OneBotWSClient(
        replace(config(tmp_path), onebot_reconnect_delay_sec=1), AsyncMock(),
        on_health_event=lambda *event: events.append(event),
    )

    async def connect():
        if len(delays) < 8:
            raise TimeoutError("private-detail")
        await client._set_state(FakeTransport().session_state)

    async def sleep(delay):
        delays.append(delay)
        if len(delays) == 9:
            client._stop_event.set()

    monkeypatch.setattr(client, "_connect_once", connect)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    await client._run_loop()
    for delay, base in zip(delays, [1, 2, 4, 8, 16, 32, 60, 60, 1], strict=True):
        assert 0.8 * base <= delay <= base
    assert events[0] == ("onebot", "fault", "timeout")
    assert [e[1] for e in events[-3:]] == ["healthy", "degraded", "recovering"]
    assert "private-detail" not in str(events)


@pytest.mark.asyncio
async def test_demo_isolation_and_queued_preferences(tmp_path):
    cfg = replace(config(tmp_path), proactive_state_db_file=tmp_path / "custom.db",
                  backups_dir=tmp_path / "custom", config_history_file=tmp_path / "custom.json")
    app = BridgeApplication(cfg, demo_mode=True)
    try:
        root = app.config.settings_file.parent
        for path in (app.config.proactive_state_db_file, app.config.backups_dir, app.config.config_history_file):
            assert path.parent == root
        for command in ("恢复主动消息", "退订主动消息"):
            assert (await app._simulate_demo_message(command, "20002"))["accepted"]
        assert len(app._worker._queue) == 2
        await app._worker.process_one(app._worker._queue.popleft())
        assert app._proactive_state.is_opted_out("10001", "20002", "reminder")
    finally:
        await app.stop()
    assert not root.exists()
