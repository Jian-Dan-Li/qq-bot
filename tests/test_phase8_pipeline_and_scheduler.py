from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from conftest import _task
from tests.test_daily_digest import DUE, GROUP, event, make_worker
from tests.test_onebot_client import FakeWebSocket, next_item, start_client
from tests.test_phase4_integration import bridge
from tests.test_phase6_scheduler_and_tools import Clock, SCOPE, create
from qq_voice_bridge._proactive import ProactiveDecision, ProactiveEngine
from qq_voice_bridge._scheduler import ScheduledTaskStore, resolve_timezone
from qq_voice_bridge.onebot_client import OneBotSendError, OneBotUncertainSendError


def group_task(**kwargs):
    return replace(_task("chat", "今天有什么计划"), chat_type="group", target_id=GROUP,
                   sender_id="30000", **kwargs)


def digest_worker(tmp_path):
    worker = make_worker(tmp_path)
    worker._settings.set_group_policy(GROUP, {"digest_enabled": True, "digest_min_msgs": 1})
    worker.daily_digest.handler._fetch_group_history = AsyncMock(return_value=[event("a", "今天开会")])
    worker._proactive = ProactiveEngine()
    return worker


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", [
    "paused", "denied", "opt_out", "quiet_hours", "state_unavailable", "rate_limited",
    "min_interval", "unreplied_cooldown", "llm_budget_exceeded", "disabled",
])
async def test_digest_admission(tmp_path, reason):
    worker = digest_worker(tmp_path)
    worker.proactive.evaluate = Mock(return_value=ProactiveDecision(False, reason))
    result, _ = await worker.daily_digest.trigger(GROUP)
    assert result == (200 if reason == "disabled" else 409)
    assert worker.proactive.evaluate.call_args.args[0].need_llm


@pytest.mark.asyncio
@pytest.mark.parametrize(("error", "expected"), [
    (None, "sent"), (OneBotSendError, "failed"), (OneBotUncertainSendError, "unknown"),
    (TimeoutError, "unknown"),
])
async def test_digest_receipt_and_no_replay(tmp_path, error, expected):
    worker = digest_worker(tmp_path)
    digest = worker.daily_digest
    worker._transport.send_text = AsyncMock(side_effect=error)
    await digest.tick(DUE)
    await worker.process_one(worker._queue.popleft())
    assert digest.status("10001")[GROUP]["status"] == expected
    assert worker.proactive.stats_snapshot()[expected] == 1
    await digest.tick(DUE)
    assert not worker.pending_count
    worker._transport.send_text.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("digest_first", [False, True])
async def test_last_call_delivers_then_blocks_other_scene(tmp_path, digest_first):
    worker = digest_worker(tmp_path)
    worker.proactive.update_policy({"proactive_daily_call_limit": 1})
    task = group_task(is_chime_in=True)
    if digest_first:
        await worker.daily_digest.tick(DUE)
        await worker.process_one(worker._queue.popleft())
        assert not await worker.enqueue(task)
        await worker.process_one(task)
        assert not worker._llm.calls
    else:
        await worker.process_one(task)
        assert len(worker._llm.calls) == 1
        assert (await worker.daily_digest.trigger(GROUP))[0] == 409
    assert len(worker._transport.sent_texts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("block", ["paused", "deny", "opt_out", "unavailable"])
async def test_keyword_default_and_live_block(tmp_path, block):
    worker = digest_worker(tmp_path)
    handler = worker.daily_digest.handler
    handler._config = replace(worker._config, bot_trigger_keywords=frozenset({"小星喵"}),
                              natural_chat_enabled=True)
    handler._proactive = worker.proactive
    assert await handler.handle_event(event("k", "小星喵在吗"), worker._transport.session_state)
    task = worker._queue.popleft()
    assert task.trigger_kind == "keyword"
    if block == "paused":
        worker.proactive.update_policy({"paused": True})
    elif block == "deny":
        worker.proactive.update_policy({"deny_groups": [GROUP]})
    elif block == "opt_out":
        worker.proactive.opt_out_user(task.account_id, task.sender_id)
    else:
        worker.proactive._store.history = Mock(side_effect=OSError())
    assert not await worker.enqueue(replace(task, request_id="another"))
    assert not await worker._deliver_text(task, "test", "text", worker._settings.get_version("10001"),
                                          0, stage="send_text")
    assert not worker._transport.sent_texts
    assert await worker.enqueue(replace(task, trigger_kind="", request_id="direct"))


@pytest.mark.asyncio
@pytest.mark.parametrize("pause", [False, True])
async def test_chime_bubbles_recheck_policy(tmp_path, monkeypatch, pause):
    worker = digest_worker(tmp_path)
    worker._config = replace(worker._config, multi_bubble_delay_sec=0)
    worker.proactive.update_policy({"min_interval_sec": 300})
    monkeypatch.setattr(worker._settings, "get_multi_bubble_enabled", lambda: True)
    monkeypatch.setattr("qq_voice_bridge._worker_delivery.split_natural_bubbles",
                        lambda *a, **kw: ["first", "next"])
    task = group_task(is_chime_in=True)
    send = worker._transport.send_text

    async def first(*args):
        if pause:
            worker.proactive.update_policy({"paused": True})
        return await send(*args)

    worker._transport.send_text = first
    await worker._deliver_text_bubbles_with_text(
        task, "first next", "text", worker._settings.get_version("10001"), 0,
        stage="send_text", allow_split=True,
    )
    assert len(worker._transport.sent_texts) == (1 if pause else 2)
    assert worker.proactive.stats_snapshot()["sent"] == 1
    assert not await worker.enqueue(replace(task, request_id="new"))


def test_invalid_timezone_has_actionable_message():
    with pytest.raises(ValueError, match="Missing/Nowhere.*Windows.*tzdata"):
        resolve_timezone("Missing/Nowhere")


@pytest.mark.parametrize("operation", ["recover", "overdue", "claim_skip", "finish"])
def test_bad_zone_isolated(operation):
    clock = Clock()
    store = ScheduledTaskStore(clock=clock)
    try:
        bad, good = [create(store, "daily", {"hour": 0, "minute": 1}, missed_policy="skip")
                     for _ in range(2)]
        clock.value = bad["next_run_at"]
        if operation in {"recover", "finish"}:
            claims = store.claim_due_tasks("test", lease_sec=1)
            assert len(claims) == 2
        store._db.execute("UPDATE scheduled_tasks SET timezone='Missing/Zone' WHERE task_id=?",
                          (bad["task_id"],))
        clock.value += 2
        if operation == "recover":
            assert store.recover_stale_claims() == 2
        elif operation == "finish":
            for claim in claims:
                assert store.complete_execution(claim["exec_id"], status="sent")
        elif operation == "overdue":
            assert store.handle_overdue() == 2
        else:
            assert not store.claim_due_tasks("test")
        broken = store.get_task(bad["task_id"], scope=SCOPE)
        assert broken["status"] == "paused"
        assert broken["last_error"] == "invalid_or_unavailable_timezone"
        assert broken["claim_token"] is broken["claim_expires_at"] is None
        assert store.get_task(good["task_id"], scope=SCOPE)["next_run_at"] > clock.value
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("in_flight", [True, False])
async def test_clear_boundary(tmp_path, in_flight):
    worker = make_worker(tmp_path)
    old = _task("chat", "旧消息")
    assert await worker.enqueue(old)
    if in_flight:
        worker._in_flight = worker._queue.popleft()
    worker.memory.clear_chat(old.account_id, old.chat_key)
    assert await worker.enqueue(_task("chat", "新消息"))
    assert worker._queue[-1].argument == "新消息"
    assert old.request_id not in worker._superseded_requests


@pytest.mark.asyncio
async def test_rejected_replacement_keeps_original(tmp_path, monkeypatch):
    worker = make_worker(tmp_path)
    monkeypatch.setattr(worker, "_schedule_busy_text_notice", Mock())
    original = group_task()
    assert await worker.enqueue(original)
    worker._in_flight = worker._queue.popleft()
    assert await worker.enqueue(_task("ask", "占位"))
    assert not await worker.enqueue(replace(original, request_id="new", argument="补充"))
    assert not worker._superseded_requests
    await worker.process_one(worker._in_flight)
    assert worker._transport.sent_texts


@pytest.mark.asyncio
async def test_memory_io_off_loop(tmp_path, monkeypatch):
    worker = make_worker(tmp_path)
    loop_thread = threading.get_ident()
    calls = []

    def track(name, method):
        def wrapper(*args, **kwargs):
            calls.append((name, threading.get_ident()))
            return method(*args, **kwargs)
        return wrapper

    for name in ("append_turn", "get_clear_generation"):
        monkeypatch.setattr(worker.memory, name, track(name, getattr(worker.memory, name)))
    assert await worker.enqueue(_task("chat", "hello"))
    await worker.process_one(worker._queue.popleft())
    assert {name for name, _ in calls} == {"append_turn", "get_clear_generation"}
    assert all(thread != loop_thread for _, thread in calls)


@pytest.mark.asyncio
async def test_busy_notice_respects_mute(tmp_path):
    worker = make_worker(tmp_path)
    worker._settings.set_group_policy(GROUP, {"muted": True})
    await worker._send_busy_text_notice(group_task(), 0)
    assert not worker._transport.sent_texts


@pytest.mark.asyncio
async def test_cancel_during_voice_keeps_file(tmp_path):
    worker = make_worker(tmp_path)
    path = tmp_path / "voice.wav"
    path.write_bytes(b"wav")
    worker._transport.send_voice = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        await worker._deliver_voice(_task("say", "test"), path, "voice",
                                    worker._settings.get_version("10001"), 0)
    assert path.exists()


@pytest.mark.asyncio
async def test_image_lease_during_upload(bridge):
    bridge._settings.set_media_tools({"image_gen_enabled": True})
    seen = []

    async def upload(chat, target, path, **kwargs):
        seen.append((path, bridge._image_gen.temp_manager.is_leased(path)))
        return {}

    bridge._transport.send_image = upload
    await bridge.process_one(_task("draw", "一朵花"))
    assert seen and seen[0][1]
    assert not bridge._image_gen.temp_manager.is_leased(seen[0][0])


@pytest.mark.asyncio
@pytest.mark.parametrize(("receipt", "valid"), [
    ({"status": "ok"}, True), ({"retcode": 0}, True), ({"status": "async", "retcode": 0}, True),
    ({}, False), ({"status": "async"}, False), ({"status": None, "retcode": 0}, False),
    ({"status": "other", "retcode": 0}, False), ({"status": "ok", "retcode": False}, False),
    ({"status": "ok", "retcode": "0"}, False), ({"retcode": 0.0}, False),
    ({"status": "ok", "retcode": None}, False), ({"status": "ok", "retcode": 1}, False),
])
async def test_matched_receipt(start_client, receipt, valid):
    ws = FakeWebSocket()
    client, _, transitions = await start_client(ws)
    await next_item(transitions)
    pending = asyncio.create_task(client.call_action("sample", {}))
    frame = await next_item(ws.actions)
    ws.feed_json(dict(receipt, echo=frame["echo"]))
    if valid:
        assert await asyncio.wait_for(pending, 2)
    else:
        with pytest.raises(OneBotSendError):
            await asyncio.wait_for(pending, 2)
    assert not client._pending


@pytest.mark.asyncio
async def test_failed_digest_still_charges_call(tmp_path):
    worker = digest_worker(tmp_path)
    worker.proactive.update_policy({"proactive_daily_call_limit": 1})
    worker._llm.summarize_group_chat.side_effect = RuntimeError("upstream unavailable")
    await worker.daily_digest.tick(DUE)
    await worker.process_one(worker._queue.popleft())
    assert worker.daily_digest.status("10001")[GROUP]["status"] == "failed"
    assert not await worker.enqueue(group_task(is_chime_in=True))
