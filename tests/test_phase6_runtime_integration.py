from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS
from qq_voice_bridge._llm_budget import UsageReport
from qq_voice_bridge._llm_resilience import mark_llm_submitted
from qq_voice_bridge._proactive import ProactiveRequest, proactive_policy_defaults
from qq_voice_bridge._scheduler import TaskScope
from qq_voice_bridge.app import BridgeApplication
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.models import CommandTask
from qq_voice_bridge.onebot_client import OneBotUncertainSendError
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker


def _config(tmp_path):
    return BridgeConfig(
        settings_file=tmp_path / "settings.json", memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "memory.db", outbox_dir=tmp_path / "outbox",
        stickers_dir=tmp_path / "stickers", tts_emotion_refs_file=tmp_path / "refs.json",
        allowed_private_qq=frozenset({"20002"}), allowed_group_ids=frozenset({"30003"}),
    )


def _scope(transport):
    return TaskScope(account_id=transport.session_state.account_id, chat_type="private",
                     target_id="20002", creator_id="20002")


@pytest.mark.asyncio
async def test_reminder_conversation_round_trip(tmp_path):
    app = BridgeApplication(_config(tmp_path), demo_mode=True)
    transport = app._demo_transport
    scope = _scope(transport)
    llm = FakeLLM(reply="今天也适合散步。")
    app._worker._llm = llm
    app._worker._llm_runtime = None
    app._settings.set_mode(scope.account_id, "text", active_account_id=scope.account_id)

    async def turn(text):
        assert (await app._simulate_demo_message(text, scope.creator_id))["accepted"]
        await app._worker.process_one(app._worker._queue.popleft())
        return transport.recent_sent()[0]["content"]

    try:
        assert "已设置" in await turn("明天下午三点提醒我交报告")
        task, = app._scheduler_store.list_tasks(scope=scope)
        task_id = task["task_id"]
        assert f"#{task_id}" in await turn("看看我有哪些提醒")
        assert "已修改" in await turn("把刚才的提醒改到下午四点")
        updated = app._scheduler_store.get_task(task_id, scope=scope)
        assert updated["next_run_at"] == task["next_run_at"] + 3600
        for command, label, status in [
            ("暂停交报告的提醒", "已暂停", "paused"),
            (f"恢复提醒 #{task_id}", "已恢复", "active"),
            ("取消明天的提醒", "已取消", "cancelled"),
        ]:
            assert label in await turn(command)
            assert app._scheduler_store.get_task(task_id, scope=scope)["status"] == status
        assert "日期" in await turn("下午三点提醒我交作业")
        assert not llm.calls
        assert await turn("今天适合去散步吗") == llm.reply
        assert len(llm.calls) == 1
        assert not app._scheduler_store.list_tasks(scope=scope)
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_refusal_takes_effect_at_ingress(tmp_path, monkeypatch):
    app = BridgeApplication(_config(tmp_path), demo_mode=True)
    transport = app._demo_transport
    scope = _scope(transport)
    app._settings.set_proactive_policy({"quiet_hours_enabled": False})
    request = ProactiveRequest(kind="reminder", account_id=scope.account_id, user_id=scope.creator_id)
    model = AsyncMock()
    monkeypatch.setattr(app._llm_runtime, "invoke", model)
    try:
        app._settings.set_proactive_paused(True)
        assert app._proactive.evaluate(request).reason == "paused"
        app._settings.set_proactive_paused(False)
        assert app._proactive.evaluate(request).allowed
        assert (await app._simulate_demo_message("不要再打扰我", scope.creator_id))["accepted"]
        assert app._proactive.evaluate(request).reason == "opt_out"
        result = await app._dispatch_scheduled_task({
            "account_id": scope.account_id, "target_id": scope.target_id, "creator_id": scope.creator_id,
            "chat_type": "private", "kind": "reminder", "task_id": "task", "scheduled_for": 1,
            "content": "交报告", "use_llm": False,
        })
        assert (result.status, result.error) == ("skipped", "opt_out")
        assert not transport.recent_sent()
        await app._worker.process_one(app._worker._queue.popleft())
        assert "已按你的要求停止" in transport.recent_sent()[0]["content"]
        model.assert_not_called()
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_scheduler_persists_uncertain_send_without_retry(tmp_path, monkeypatch):
    app = BridgeApplication(_config(tmp_path), demo_mode=True)
    transport = app._demo_transport
    scope = _scope(transport)
    app._settings.set_proactive_policy({"quiet_hours_enabled": False})
    clock = [time.time()]
    monkeypatch.setattr(app._scheduler_store, "_clock", lambda: clock[0])
    send = AsyncMock(side_effect=OneBotUncertainSendError("receipt timeout"))
    model = AsyncMock()
    monkeypatch.setattr(transport, "send_text", send)
    monkeypatch.setattr(app._llm_runtime, "invoke", model)
    try:
        task = app._scheduler_store.create_task(
            scope=scope, content="提交报告", schedule_type="once", schedule_spec={"run_at": clock[0] + 1},
        )
        clock[0] += 1
        assert await app._scheduler.tick() == 1
        stored = app._scheduler_store.get_task(task["task_id"], scope=scope)
        assert stored["last_status"] == "unknown"
        assert await app._scheduler.tick() == 0
        send.assert_awaited_once()
        assert "提交报告" in send.await_args.args[2]
        model.assert_not_called()
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_queue_window_sender_isolation_and_expired_chime(tmp_path):
    config = replace(_config(tmp_path), max_pending_queue=3)
    worker = BridgeWorker(
        config, AccountSettingsStore(config.settings_file), FakeLLM(),
        FakeTTS(config.outbox_dir), FakeTransport(),
    )
    now = time.monotonic()
    base = CommandTask(
        "owner", "10001", "conn-1", "group", "30003", "20002", "m", "status", "",
        enqueued_monotonic=now,
    )

    def chat(sender, text, at=now, **kwargs):
        return replace(base, request_id=uuid4().hex, sender_id=sender, command="chat",
                       argument=text, enqueued_monotonic=at, **kwargs)

    try:
        assert await worker.enqueue(base)
        assert await worker.enqueue(chat("40004", "旧消息", now - 20))
        assert await worker.enqueue(chat("40004", "新消息"))
        assert await worker.enqueue(chat("50005", "其他人", now - 31, is_chime_in=True))
        assert await worker.enqueue(chat("60006", "另一位群友"))
        assert [item.argument for item in worker._queue] == ["", "旧消息", "新消息", "另一位群友"]
        assert worker._queue[0].command == "status"
        assert any(item["detail"] == "expired_chime_in" for item in worker.recent_logs())
    finally:
        await worker.stop()


@pytest.mark.asyncio
async def test_application_scheduler_lifecycle(tmp_path, monkeypatch):
    app = BridgeApplication(_config(tmp_path))
    monkeypatch.setattr(app._admin, "start", AsyncMock())
    monkeypatch.setattr(app._ws_client, "start", AsyncMock())
    monkeypatch.setattr(app._tts, "warmup", AsyncMock(return_value=True))
    try:
        assert app.config.scheduler_db_file == tmp_path / "scheduler.db"
        assert app._worker.scheduler is app._admin._scheduler is app._scheduler
        await app.start()
        await asyncio.sleep(0)
        runner = app._scheduler._runner
        assert runner is not None and not runner.done()
    finally:
        await app.stop()
    assert runner.done()
    with pytest.raises(sqlite3.ProgrammingError):
        app._scheduler_store.next_wake_at()


def test_proactive_settings_preserve_legacy_and_corrupt_files(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"account_modes": {"10001": "voice"}}), encoding="utf-8")
    settings = AccountSettingsStore(path)
    assert settings.get_proactive_policy() == proactive_policy_defaults()
    detached = settings.set_proactive_policy({"deny_users": ["20002"]})
    detached["deny_users"].clear()
    settings.set_proactive_paused(True)
    reloaded = AccountSettingsStore(path)
    assert reloaded.get_mode("10001") == "voice"
    assert reloaded.get_proactive_policy()["deny_users"] == ["20002"]
    assert reloaded.get_proactive_policy()["paused"] is True
    assert reloaded.reset_proactive_policy() == proactive_policy_defaults()
    path.write_text("{ broken", encoding="utf-8")
    broken = AccountSettingsStore(path)
    with pytest.raises(OSError):
        broken.set_proactive_paused(True)
    assert path.read_text(encoding="utf-8") == "{ broken"


@pytest.mark.asyncio
async def test_scheduled_model_requires_authorization_and_proactive_budget(tmp_path, monkeypatch):
    config = _config(tmp_path)
    app = BridgeApplication(config, demo_mode=True)
    transport = app._demo_transport
    scope = _scope(transport)

    async def complete(*args, **kwargs):
        mark_llm_submitted()
        return "早上好，祝你今天顺利。", UsageReport(15, 10)

    upstream = AsyncMock(side_effect=complete)
    monkeypatch.setattr(app._llm_runtime, "_upstream", upstream)
    claim = {
        "account_id": scope.account_id, "target_id": scope.target_id, "creator_id": scope.creator_id,
        "chat_type": "private", "kind": "morning_greeting", "task_id": "greeting",
        "scheduled_for": 1, "content": "早间问候", "use_llm": True,
    }

    try:
        app._settings.set_proactive_policy({
            "enabled": True, "allow_users": [scope.target_id], "quiet_hours_enabled": False,
            "min_interval_sec": 0, "hourly_limit": 10, "max_unreplied_streak": 0,
            "proactive_daily_call_limit": 1,
        })
        result = await app._dispatch_scheduled_task(claim)
        assert result.status == "sent" and not result.llm_used
        upstream.assert_not_called()
        policy, revision = app._settings.get_llm_policy_and_revision()
        app._settings.set_llm_policy(
            {**policy, "authorized_paid_models": [f"{config.llm_provider}:{config.llm_model}"]},
            revision=revision,
        )
        result = await app._dispatch_scheduled_task(dict(claim, scheduled_for=2))
        assert result.status == "sent" and result.llm_used
        assert transport.recent_sent()[0]["content"] == "早上好，祝你今天顺利。"
        result = await app._dispatch_scheduled_task(dict(claim, scheduled_for=3))
        assert result.status == "sent" and not result.llm_used
        upstream.assert_awaited_once()
        duplicate = await app._dispatch_scheduled_task(dict(claim, scheduled_for=3))
        assert (duplicate.status, duplicate.error) == ("skipped", "duplicate")
    finally:
        await app.stop()


def test_scheduler_path_from_environment(tmp_path, monkeypatch):
    path = tmp_path / "custom-scheduler.db"
    monkeypatch.setenv("SCHEDULER_DB_FILE", str(path))
    assert BridgeConfig.from_env(tmp_path / "unused-config").scheduler_db_file == path
