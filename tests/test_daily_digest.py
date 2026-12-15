from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task
from qq_voice_bridge._health_stats import HealthStats
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.app import BridgeApplication
from qq_voice_bridge.handlers import MessageHandler
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker
from tests.test_summary import _group_event

DUE = datetime(2026, 12, 10, 23)
GROUP = "88888"
ALLOWED = frozenset({"20002", "20001"})


def make_worker(tmp_path):
    cfg = replace(_cfg(tmp_path), admin_token="test-token", allowed_group_ids=frozenset({GROUP}),
                  allowed_private_qq=ALLOWED, max_pending_queue=1, stickers_dir=tmp_path / "stickers",
                  tts_emotion_refs_file=tmp_path / "refs.json")
    settings = AccountSettingsStore(cfg.settings_file, allowed_private_qq=ALLOWED)
    llm = FakeLLM()
    llm.summarize_group_chat = AsyncMock(return_value="活动改到周六。")
    worker = BridgeWorker(cfg, settings, llm, FakeTTS(cfg.outbox_dir), FakeTransport(), health_stats=HealthStats())
    worker.daily_digest.handler = MessageHandler(
        cfg, worker.enqueue, settings=settings, wall_clock_fn=DUE.timestamp,
    )
    return worker


def event(mid, text, age=1, sender="30000"):
    return _group_event(sender_id=sender, text=text, msg_id=mid, epoch=DUE.timestamp() - age)


@pytest.mark.parametrize(("key", "value"), [
    ("enabled", 1), ("enabled", "true"), ("time", 1234), ("time", "2:00"), ("time", "24:00"),
    ("time", "23:60"), ("time", "23:00\n"), ("time", "１２:００"), ("time", "23:00:00"),
    ("target", "both"), ("target", []), ("private_qq", 20002), ("private_qq", "12345"),
    ("private_qq", "２０００２"), ("private_qq", " 20002"), ("min_msgs", 0), ("min_msgs", 501),
    ("min_msgs", True), ("min_msgs", 1.0), ("min_msgs", float("inf")), ("min_msgs", float("nan")),
])
def test_policy_validation(tmp_path, key, value):
    store = make_worker(tmp_path)._settings
    with pytest.raises(ValueError):
        store.set_group_policy(GROUP, {"digest_" + key: value})
    assert not store.path.exists()


def test_old_policy_defaults_atomic_claim_and_corrupt_protection(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.settings_file.write_text('{"account_modes":{"1":"both"},"group_policies":{"88":{"muted":true}}}')
    store = AccountSettingsStore(cfg.settings_file, allowed_private_qq=ALLOWED)
    policy = store.resolve_group_policy("88", cfg)
    assert policy.muted and not policy.digest_enabled
    assert (policy.digest_time, policy.digest_target, policy.digest_private_qq, policy.digest_min_msgs) == (
        "23:00", "group", "", 15,
    )
    for hour, count in [("00:00", 1), ("23:59", 500)]:
        store.set_group_policy("88", {"digest_time": hour, "digest_min_msgs": count})
    assert store.claim_digest_day("1", "88", "2026-12-10")
    store.set_persona("new")
    reloaded = AccountSettingsStore(cfg.settings_file)
    assert reloaded.get_mode("1") == "both"
    assert not reloaded.claim_digest_day("1", "88", "2026-12-10")
    assert reloaded.claim_digest_day("2", "88", "2026-12-10")
    assert reloaded.claim_digest_day("1", "99", "2026-12-10")
    cfg.settings_file.write_bytes(b"{")
    with pytest.raises(OSError):
        AccountSettingsStore(cfg.settings_file).claim_digest_day("1", "88", "2026-12-10")
    assert cfg.settings_file.read_bytes() == b"{"


@pytest.mark.asyncio
@pytest.mark.parametrize(("target", "qq", "expected"), [
    ("private", "", "20001"), ("private", "20002", "20002"), ("group", "", GROUP),
])
async def test_scheduled_report_and_restart(tmp_path, target, qq, expected):
    worker = make_worker(tmp_path)
    digest = worker.daily_digest
    worker._settings.set_group_policy(GROUP, {
        "digest_enabled": True, "muted": target == "private", "digest_target": target,
        "digest_private_qq": qq, "digest_min_msgs": 2, "summary_enabled": False,
    })
    handler = digest.handler
    handler._group_summary_other_last_trigger[GROUP] = 123
    for item in [
        event("old", "本地旧记录", 90000), event("a", "周六见"),
        event("b", "未来记录", -1), event("c", "/ask 问题"),
    ]:
        await handler.handle_event(item, worker._transport.session_state)
    handler._fetch_group_history = AsyncMock(return_value=[
        event("a", "周六见"), event("d", "活动延期", 86400), event("e", "过期", 86401),
        event("f", "未来消息", -1), event("g", "/总结"), event("h", "自身消息", sender="10001"),
        event("i", "/say hello"), event("j", "无效日期", 10**10), dict(event("k", "其他群"), group_id=5),
    ])
    await digest.tick(DUE - timedelta(seconds=1))
    await digest.tick(DUE + timedelta(seconds=600))
    assert not worker.pending_count
    await asyncio.gather(digest.tick(DUE), digest.tick(DUE))
    assert worker.pending_count == 1
    task = worker._queue.popleft()
    assert worker._queue_priority(task, ALLOWED) == 2
    await worker.process_one(task)
    assert worker._transport.sent_texts == [
        (target, expected, f"【群聊日报｜群 {GROUP} · 2026-12-10 · 近 24 小时 · 2 条】\n活动改到周六。")
    ]
    transcript = worker._llm.summarize_group_chat.await_args.args[0]
    assert [line.split("]: ")[1] for line in transcript.splitlines()] == ["活动延期", "周六见"]
    assert worker.memory.summary() == []
    assert worker._tts.calls == []
    assert handler._group_summary_other_last_trigger == {GROUP: 123}
    assert worker._health_stats.snapshot()["digest_success"] == 1
    await digest.tick(DUE + timedelta(seconds=599))
    assert digest.status("10001")[GROUP]["status"] == "sent"
    assert not worker.pending_count and not digest.status("other")
    restarted = make_worker(tmp_path)
    await restarted.daily_digest.tick(DUE)
    assert not restarted.pending_count
    await restarted.daily_digest.tick(DUE + timedelta(days=1))
    assert restarted.pending_count == 1


@pytest.mark.asyncio
async def test_skips_without_leaking_fallback_or_consuming_interactive_limits(tmp_path):
    worker = make_worker(tmp_path)
    digest = worker.daily_digest
    await digest.tick(DUE)
    assert not worker.pending_count
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True, "muted": True})
    await digest.tick(DUE)
    assert not worker.pending_count
    assert "静音" in digest.status("10001")[GROUP]["reason"]
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True})
    await digest.tick(DUE + timedelta(days=1))
    await worker.process_one(worker._queue.popleft())
    assert "未达到" in digest.status("10001")[GROUP]["reason"]
    worker._llm.summarize_group_chat.assert_not_awaited()
    assert not worker._transport.sent_texts
    assert worker._health_stats.snapshot()["digest_skipped"] == 2
    assert not digest.handler._group_summary_other_last_trigger


@pytest.mark.asyncio
@pytest.mark.parametrize("condition", ["demo", "disconnected", "unauthorized", "removed_recipient"])
async def test_no_unauthorized_delivery(tmp_path, condition):
    worker = make_worker(tmp_path)
    digest = worker.daily_digest
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True, "digest_target": "private",
                                              "digest_private_qq": "20002"})
    if condition == "removed_recipient":
        digest.config = replace(worker._config, allowed_private_qq=frozenset({"20001"}))
    elif condition == "demo":
        digest.demo_mode = True
    else:
        worker._transport._state = replace(worker._transport.session_state,
            connected=condition != "disconnected", authorized=condition != "unauthorized")
    await digest.tick(DUE)
    assert (await digest.trigger(GROUP))[0] == 409
    assert not worker.pending_count


@pytest.mark.asyncio
async def test_trial_api_limits_and_status(tmp_path):
    worker = make_worker(tmp_path)
    admin = AdminServer(worker._config, worker._settings, worker._transport, worker)
    route = "/api/group-digest/trigger"
    auth = {"Authorization": "Bearer test-token"}
    payload = {"group_id": GROUP}
    async with TestClient(TestServer(admin.app)) as client:
        assert (await client.post(route, json=payload)).status == 401
        assert (await client.post(route, json=payload, headers={**auth, "Host": "evil.test"})).status == 403
        assert (await client.post(route, data=b"x" * 1025, headers=auth)).status == 413
        for invalid in [{}, [], {"group_id": "99"}, {"group_id": 88888}, {**payload, "target": "private"}]:
            assert (await client.post(route, json=invalid, headers=auth)).status == 400
        for qq, status in [("999", 400), ("20002", 200)]:
            policy = {"digest_target": "private", "digest_private_qq": qq}
            response = await client.post("/api/group-policy", json={**payload, "policy": policy}, headers=auth)
            assert response.status == status
        response = await client.post(route, json=payload, headers=auth)
        assert response.status == 200 and await response.json() == {**payload, "status": "queued"}
        assert worker._queue[0].target_id == "20002"
        snapshot = await (await client.get("/api/status", headers=auth)).json()
        assert snapshot["allowed_private_qq"] == sorted(ALLOWED)
        assert snapshot["digest_status"][GROUP]["status"] == "queued"
        assert "digest_days" not in json.loads(worker._settings.path.read_text("utf-8"))
        key = ("10001", GROUP)
        deadline = worker.daily_digest._manual_next.pop(key)
        assert (await client.post(route, json=payload, headers=auth)).status == 429
        worker.daily_digest._manual_next[key] = deadline
        await worker.process_one(worker._queue.popleft())
        assert (await client.post(route, json=payload, headers=auth)).status == 429
        assert not worker.pending_count


@pytest.mark.asyncio
async def test_digest_low_priority_eviction_and_rejection_are_silent(tmp_path):
    worker = make_worker(tmp_path)
    worker._in_flight = _task("chat")
    worker._settings.set_group_policy(GROUP, {"digest_target": "private"})
    assert (await worker.daily_digest.trigger(GROUP))[0] == 200
    assert await worker.enqueue(_task("chat"))
    assert worker.daily_digest.status("10001")[GROUP]["status"] == "skipped"
    worker.daily_digest._manual_next.clear()
    assert (await worker.daily_digest.trigger(GROUP))[0] == 429
    assert not worker._busy_notices and not worker._transport.sent_texts
    assert [t.command for t in worker._queue] == ["chat"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["switch", "mute", "llm"])
async def test_rechecks_before_send_and_redacts_errors(tmp_path, failure):
    worker = make_worker(tmp_path)
    digest = worker.daily_digest
    worker._settings.set_group_policy(GROUP, {"digest_min_msgs": 1})
    digest.handler._fetch_group_history = AsyncMock(return_value=[event("a", "不要记录原文")])

    async def generate(*args, **kwargs):
        if failure == "mute":
            worker._settings.set_group_policy(GROUP, {"muted": True})
        elif failure == "switch":
            worker._transport.switch_account("other", "new")
        else:
            raise RuntimeError("SECRET")
        return "不要记录原文"

    worker._llm.summarize_group_chat.side_effect = generate
    await digest.trigger(GROUP)
    await worker.process_one(worker._queue.popleft())
    assert not worker._transport.sent_texts and not worker.memory.summary()
    assert worker._health_stats.snapshot()["digest_failure"] == 1
    for text in ["SECRET", "不要记录原文"]:
        assert text not in str(worker.recent_logs()) + str(digest.status("10001"))


@pytest.mark.asyncio
async def test_scheduler_start_stop_without_network(tmp_path, monkeypatch):
    app = BridgeApplication(make_worker(tmp_path)._config)
    for service in [app._ws_client, app._admin]:
        monkeypatch.setattr(service, "start", AsyncMock())
        monkeypatch.setattr(service, "stop", AsyncMock())
    await app.start()
    try:
        task = app._digest_task
        await asyncio.sleep(0)
        assert task and not task.done()
        assert app._digest.handler is app._handler
    finally:
        await app.stop()
    assert task.cancelled() and app._digest_task is None


@pytest.mark.asyncio
async def test_busy_group_includes_early_and_late_context_with_bounded_prompt(tmp_path):
    worker = make_worker(tmp_path)
    worker._settings.set_group_policy(GROUP, {
        "digest_enabled": True, "digest_min_msgs": 500, "digest_target": "private", "muted": True,
    })
    digest = worker.daily_digest
    digest.handler._fetch_group_history = AsyncMock(return_value=[])
    for i in range(800):
        await digest.handler.handle_event(
            event(str(i), f"讨论第{i}项", (800 - i) * 100), worker._transport.session_state,
        )
    await digest.tick(DUE)
    await worker.process_one(worker._queue.popleft())
    digest.handler._fetch_group_history.assert_not_awaited()
    prompt = worker._llm.summarize_group_chat.await_args.args[0]
    assert len(prompt.splitlines()) == 500
    assert "讨论第0项" in prompt and "讨论第799项" in prompt
    assert "800 条（抽取 500 条）" in worker._transport.sent_texts[0][2]
    assert all(log["chat_key"] == f"group:{GROUP}" for log in worker.recent_logs())


@pytest.mark.asyncio
async def test_saved_recipient_revoked_does_not_redirect_to_default(tmp_path):
    worker = make_worker(tmp_path)
    worker._settings.set_group_policy(GROUP, {
        "digest_enabled": True, "digest_target": "private", "digest_private_qq": "20002",
    })
    cfg = replace(worker._config, allowed_private_qq=frozenset({"20001"}))
    store = AccountSettingsStore(cfg.settings_file, allowed_private_qq=cfg.allowed_private_qq)
    restarted = BridgeWorker(cfg, store, FakeLLM(), FakeTTS(cfg.outbox_dir), FakeTransport())
    assert not store.resolve_group_policy(GROUP, cfg).digest_enabled
    await restarted.daily_digest.tick(DUE)
    assert (await restarted.daily_digest.trigger(GROUP))[0] == 409
    assert not restarted.pending_count


@pytest.mark.asyncio
async def test_midnight_window_restart_and_natural_day_limit(tmp_path):
    worker = make_worker(tmp_path)
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True, "digest_time": "23:59"})
    due = DUE.replace(minute=59)
    await worker.daily_digest.tick(due + timedelta(seconds=599))
    assert worker.pending_count == 1
    assert worker._queue[0].argument == due.date().isoformat()
    restarted = make_worker(tmp_path)
    await restarted.daily_digest.tick(due + timedelta(seconds=599))
    await restarted.daily_digest.tick(due + timedelta(days=1))
    assert not restarted.pending_count
    await restarted.daily_digest.tick(due + timedelta(days=2))
    assert restarted.pending_count == 1


@pytest.mark.asyncio
async def test_midnight_never_replays_previous_day_or_expired_window(tmp_path):
    worker = make_worker(tmp_path)
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True, "digest_time": "23:59"})
    due = DUE.replace(minute=59)
    await worker.daily_digest.tick(due)
    assert worker.pending_count == 1
    restarted = make_worker(tmp_path)
    await restarted.daily_digest.tick(due + timedelta(minutes=2))
    assert not restarted.pending_count
    await restarted.daily_digest.tick(due + timedelta(days=1, seconds=600))
    assert not restarted.pending_count


@pytest.mark.asyncio
async def test_muted_private_without_recipients_never_falls_back_to_group(tmp_path):
    worker = make_worker(tmp_path)
    worker._settings.set_group_policy(GROUP, {
        "digest_enabled": True, "digest_target": "private", "muted": True,
    })
    worker.daily_digest.config = replace(worker._config, allowed_private_qq=frozenset())
    await worker.daily_digest.tick(DUE)
    assert (await worker.daily_digest.trigger(GROUP))[0] == 409
    assert not worker.pending_count and not worker._transport.sent_texts


def test_release_digest_day_restores_previous_value_and_guards_expected(tmp_path):
    cfg = _cfg(tmp_path)
    store = AccountSettingsStore(cfg.settings_file, allowed_private_qq=ALLOWED)
    assert store.digest_day("1", "88") is None
    assert store.claim_digest_day("1", "88", "2026-12-10")
    assert store.digest_day("1", "88") == "2026-12-10"
    # A mismatched expected value must leave the newer reservation untouched.
    assert not store.release_digest_day("1", "88", None, expected="2026-12-11")
    assert store.digest_day("1", "88") == "2026-12-10"
    assert store.release_digest_day("1", "88", None, expected="2026-12-10")
    assert store.digest_day("1", "88") is None
    assert "digest_days" not in json.loads(cfg.settings_file.read_text("utf-8"))
    assert not store.release_digest_day("1", "88", None, expected="2026-12-10")
    assert store.claim_digest_day("1", "88", "2026-12-10")
    assert store.release_digest_day("1", "88", "2026-12-09", expected="2026-12-10")
    assert store.digest_day("1", "88") == "2026-12-09"
    reloaded = AccountSettingsStore(cfg.settings_file)
    assert reloaded.digest_day("1", "88") == "2026-12-09"
    cfg.settings_file.write_bytes(b"{")
    with pytest.raises(OSError):
        AccountSettingsStore(cfg.settings_file).release_digest_day(
            "1", "88", None, expected="2026-12-09",
        )
    assert cfg.settings_file.read_bytes() == b"{"


@pytest.mark.asyncio
async def test_scheduled_claim_rolls_back_when_queue_is_full(tmp_path):
    worker = make_worker(tmp_path)
    digest = worker.daily_digest
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True, "digest_min_msgs": 1})
    worker._in_flight = _task("chat")
    assert await worker.enqueue(_task("chat"))

    await digest.tick(DUE)
    assert [task.command for task in worker._queue] == ["chat"]
    assert digest.status("10001")[GROUP]["status"] == "skipped"
    assert "digest_days" not in json.loads(worker._settings.path.read_text("utf-8"))

    worker._queue.clear()
    await digest.tick(DUE + timedelta(seconds=30))
    assert worker.pending_count == 1
    assert worker._queue[0].command == "digest"


@pytest.mark.asyncio
async def test_scheduled_claim_rolls_back_when_task_becomes_invalid(tmp_path, monkeypatch):
    worker = make_worker(tmp_path)
    digest = worker.daily_digest
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True, "digest_min_msgs": 1})
    with monkeypatch.context() as patch:
        patch.setattr(worker, "_is_task_still_valid", lambda *args: (False, "digest_policy_changed"))
        assert (await digest.trigger(GROUP, scheduled=DUE, checked_at=DUE)) == (
            409, "会话或分群设置已变更",
        )
    assert not worker.pending_count
    assert "digest_days" not in json.loads(worker._settings.path.read_text("utf-8"))
    assert (await digest.trigger(GROUP, scheduled=DUE, checked_at=DUE))[0] == 200
    assert worker.pending_count == 1


@pytest.mark.asyncio
async def test_missing_recipient_does_not_consume_daily_claim(tmp_path):
    worker = make_worker(tmp_path)
    digest = worker.daily_digest
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True, "digest_min_msgs": 1, "muted": True})
    await digest.tick(DUE)
    assert not worker.pending_count
    assert "静音" in digest.status("10001")[GROUP]["reason"]
    assert "digest_days" not in json.loads(worker._settings.path.read_text("utf-8"))
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True, "digest_min_msgs": 1})
    await digest.tick(DUE + timedelta(seconds=30))
    assert worker.pending_count == 1


@pytest.mark.asyncio
async def test_rollback_failure_is_logged_without_changing_response(tmp_path, monkeypatch, caplog):
    worker = make_worker(tmp_path)
    digest = worker.daily_digest
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True, "digest_min_msgs": 1})
    worker._in_flight = _task("chat")
    assert await worker.enqueue(_task("chat"))

    def fail_release(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(worker._settings, "release_digest_day", fail_release)
    with caplog.at_level(logging.WARNING):
        await digest.tick(DUE)
    assert "rollback failed" in caplog.text
    assert digest.status("10001")[GROUP]["status"] == "skipped"
    assert [task.command for task in worker._queue] == ["chat"]


@pytest.mark.asyncio
async def test_run_logs_traceback_when_tick_fails(tmp_path, monkeypatch, caplog):
    digest = make_worker(tmp_path).daily_digest
    calls: list[int] = []

    async def failing_tick() -> None:
        calls.append(1)
        raise RuntimeError("tick boom")

    monkeypatch.setattr(digest, "tick", failing_tick)
    with caplog.at_level(logging.WARNING):
        runner = asyncio.create_task(digest.run())
        try:
            await asyncio.sleep(0.01)
        finally:
            runner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await runner
    assert calls
    record = next(r for r in caplog.records if "Daily digest check failed." in r.getMessage())
    assert record.exc_info is not None and record.exc_info[0] is RuntimeError


@pytest.mark.asyncio
async def test_tick_continues_after_unexpected_group_failure(tmp_path, monkeypatch, caplog):
    worker = make_worker(tmp_path)
    digest = worker.daily_digest
    second = "99999"
    digest.config = replace(worker._config, allowed_group_ids=frozenset({GROUP, second}))
    for group in (GROUP, second):
        worker._settings.set_group_policy(group, {"digest_enabled": True, "digest_min_msgs": 1})
    original = digest.trigger

    async def flaky_trigger(group, **kwargs):
        if group == GROUP:
            raise RuntimeError("unexpected trigger failure")
        return await original(group, **kwargs)

    monkeypatch.setattr(digest, "trigger", flaky_trigger)
    with caplog.at_level(logging.WARNING):
        await digest.tick(DUE)
    assert worker.pending_count == 1
    assert worker._queue[0].group_id == second
    record = next(r for r in caplog.records if "Daily digest trigger failed" in r.getMessage())
    assert record.exc_info is not None and record.exc_info[0] is RuntimeError
