import asyncio
import io
import sqlite3
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from qq_voice_bridge import _scheduler
from qq_voice_bridge._scheduler import (
    DispatchResult, ScheduledTaskStore, TaskScheduler, TaskScope,
    resolve_timezone, task_to_public_dict,
)
from qq_voice_bridge._tools import InternalToolRegistry, ToolCallContext, parse_reminder_command


SHANGHAI = resolve_timezone("Asia/Shanghai")
JAN_31 = datetime(2028, 1, 31, 23, 50, tzinfo=SHANGHAI)
SCOPE = TaskScope(account_id="bot-a", chat_type="group", target_id="group-a", creator_id="member-a")


class Clock:
    def __init__(self, start=JAN_31):
        self.value = start.timestamp()

    def __call__(self):
        return self.value


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(clock):
    result = ScheduledTaskStore(clock=clock)
    yield result
    result.close()


def create(store, kind="once", spec=None, *, scope=SCOPE, **options):
    if spec is None:
        spec = {"run_at": store.now() + 10}
    return store.create_task(scope=scope, content="交作业", schedule_type=kind, schedule_spec=spec, **options)


def local(year, month, day, hour, minute=0, *, zone=SHANGHAI):
    return datetime(year, month, day, hour, minute, tzinfo=zone).timestamp()


def test_calendar_rollovers_and_fixed_offset(store, clock):
    daily = create(store, "daily", {"hour": 0, "minute": 5})
    weekly = create(store, "weekly", {"weekday": 3, "hour": 8, "minute": 0})
    leap = create(store, "date", {"date": "2028-02-29", "hour": 9, "minute": 0}, timezone="UTC+05:30")
    assert daily["next_run_at"] == local(2028, 2, 1, 0, 5)
    assert weekly["next_run_at"] == local(2028, 2, 3, 8)
    assert leap["next_run_at"] == local(2028, 2, 29, 9, zone=timezone(timedelta(hours=5, minutes=30)))
    clock.value = leap["next_run_at"]
    claims = store.claim_due_tasks("calendar")
    assert [task["task_id"] for task in claims] == [leap["task_id"]]
    assert store.get_task(daily["task_id"], scope=SCOPE)["next_run_at"] == local(2028, 3, 1, 0, 5)
    assert store.complete_execution(claims[0]["exec_id"], status="sent")
    assert store.get_task(leap["task_id"], scope=SCOPE)["status"] == "completed"


def test_dst_gap_and_fold_use_local_wall_clock(monkeypatch):
    # A small TZif with 2028 US transitions keeps the test independent of host tzdata.
    transitions = (int(local(2028, 3, 12, 7, zone=timezone.utc)),
                   int(local(2028, 11, 5, 6, zone=timezone.utc)))
    header = b"TZif\0" + bytes(15) + struct.pack(">6i", 0, 0, 0, 2, 2, 8)
    payload = struct.pack(">2i2B", *transitions, 1, 0)
    payload += struct.pack(">iBBiBB", -18000, 0, 0, -14400, 1, 4) + b"EST\0EDT\0"
    zone = ZoneInfo.from_file(io.BytesIO(header + payload), key="Test/Eastern")
    monkeypatch.setattr(_scheduler, "ZoneInfo", lambda name: zone)
    clock = Clock(datetime(2028, 3, 11, 10, tzinfo=zone))
    store = ScheduledTaskStore(clock=clock)
    try:
        gap = create(store, "daily", {"hour": 2, "minute": 30}, timezone="Test/Eastern")
        assert gap["next_run_at"] == local(2028, 3, 12, 3, 30, zone=zone)
        clock.value = gap["next_run_at"]
        claim, = store.claim_due_tasks("spring")
        store.complete_execution(claim["exec_id"], status="sent")
        assert store.get_task(gap["task_id"], scope=SCOPE)["next_run_at"] == local(2028, 3, 13, 2, 30, zone=zone)
        store.cancel_task(gap["task_id"], scope=SCOPE)
        clock.value = local(2028, 11, 4, 10, zone=zone)
        fold = create(store, "weekly", {"hour": 1, "minute": 30, "weekday": 6}, timezone="Test/Eastern")
        assert fold["next_run_at"] == local(2028, 11, 5, 5, 30, zone=timezone.utc)
        clock.value = fold["next_run_at"]
        claim, = store.claim_due_tasks("fall")
        store.complete_execution(claim["exec_id"], status="sent")
        clock.value += 3600
        assert not store.claim_due_tasks("second-fold")
        assert store.get_task(fold["task_id"], scope=SCOPE)["next_run_at"] == local(2028, 11, 12, 1, 30, zone=zone)
    finally:
        store.close()


def test_two_instances_race_on_same_sqlite_occurrence(tmp_path, clock):
    path = tmp_path / "schedule.db"
    first, second = (ScheduledTaskStore(path, clock=clock) for _ in range(2))
    try:
        task = create(first)
        assert first._db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        clock.value = task["next_run_at"]
        barrier = threading.Barrier(2)

        def race(store, instance):
            barrier.wait(timeout=5)
            return store.claim_due_tasks(instance)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(race, first, "first"), pool.submit(race, second, "second")]
            claims = [row for future in futures for row in future.result(timeout=10)]
        claim, = claims
        assert first._db.execute("SELECT COUNT(*) FROM task_executions").fetchone()[0] == 1
        assert first.complete_execution(claim["exec_id"], status="unknown", error="receipt_timeout")
        assert not second.complete_execution(claim["exec_id"], status="sent")
        assert not second.claim_due_tasks("second")
        task = second.get_task(task["task_id"], scope=SCOPE)
        assert (task["status"], task["last_status"], task["last_error"], task["run_count"]) == (
            "completed", "unknown", "receipt_timeout", 1,
        )
    finally:
        first.close()
        second.close()


def test_expired_lease_recovery_is_unknown_and_preserves_future_phase(tmp_path, clock):
    path = tmp_path / "restart.db"
    original = ScheduledTaskStore(path, clock=clock)
    once = create(original, missed_policy="catch_up_once")
    recurring = create(original, "interval", {"seconds": 10}, missed_policy="catch_up_once")
    clock.value += 10
    claims = original.claim_due_tasks("before-crash", lease_sec=20)
    assert len(claims) == 2
    original.close()
    restarted = ScheduledTaskStore(path, clock=clock)
    try:
        clock.value += 19
        assert restarted.recover_stale_claims() == 0
        assert not restarted.claim_due_tasks("restart")
        clock.value += 1
        assert restarted.recover_stale_claims() == 2
        assert restarted.recover_stale_claims() == 0
        for prior in (once, recurring):
            assert restarted.get_task(prior["task_id"], scope=SCOPE)["last_status"] == "unknown"
        assert restarted.get_task(once["task_id"], scope=SCOPE)["status"] == "completed"
        assert restarted.get_task(recurring["task_id"], scope=SCOPE)["next_run_at"] == clock.value + 10
        assert not restarted.claim_due_tasks("restart")
        for claim in claims:
            assert not restarted.complete_execution(claim["exec_id"], status="sent")
    finally:
        restarted.close()


def test_30_day_simulation_never_calls_llm_for_regular_reminders(store, clock):
    sent = []
    model_calls = []

    async def dispatch(task):
        sent.append((task["schedule_type"], task["scheduled_for"]))
        assert task["content"] == "交作业"
        return DispatchResult("sent")

    async def render(task):
        model_calls.append(task)
        return "模型内容"

    start = clock.value
    create(store, "daily", {"hour": 0, "minute": 0})
    create(store, "weekly", {"weekday": 3, "hour": 0, "minute": 0})
    create(store, "interval", {"seconds": 7200})
    create(store, "date", {"date": "2028-02-29", "hour": 9, "minute": 0})
    create(store)

    async def simulate():
        scheduler = TaskScheduler(store, dispatcher=dispatch, render_with_llm=render, clock=clock)
        while (next_run := store.next_wake_at()) <= start + 30 * 86400:
            clock.value = next_run
            assert await scheduler.tick() >= 1
        assert not model_calls
        assert len(sent) == len(set(sent)) == 396
        assert store._db.execute("SELECT SUM(llm_used) FROM task_executions").fetchone()[0] == 0
        await scheduler.stop()

    asyncio.run(simulate())


def test_overdue_catchup_limit_and_failure_progression(store, clock):
    seen = []

    async def dispatch(task):
        seen.append(task)
        return DispatchResult("failed", "connection_unavailable")

    for _ in range(8):
        create(store, "interval", {"seconds": 86400}, missed_policy="catch_up_once", max_catchup_sec=30 * 86400)
    expired = create(store, "interval", {"seconds": 3600}, missed_policy="catch_up_once", max_catchup_sec=60)
    skip = create(store, "daily", {"hour": 8, "minute": 0})
    clock.value += 30 * 86400
    assert store.handle_overdue() == 2

    async def run():
        scheduler = TaskScheduler(store, dispatcher=dispatch)
        assert await scheduler.tick() == 5
        assert await scheduler.tick() == 0
        assert len(seen) == 5 and all(task["catchup"] for task in seen)
        rows = {task["task_id"]: task for task in store.list_tasks(scope=SCOPE)}
        assert all(task["next_run_at"] > clock.value for task in rows.values())
        assert sum(task["last_error"] == "catchup_limit" for task in rows.values()) == 3
        assert sum(task["last_error"] == "connection_unavailable" for task in rows.values()) == 5
        assert rows[expired["task_id"]]["last_status"] == rows[skip["task_id"]]["last_status"] == "skipped"
        await scheduler.stop()

    asyncio.run(run())


def test_exact_catchup_boundary_and_no_replay_after_time_edit(store, clock):
    recurring = create(store, "interval", {"seconds": 10}, missed_policy="catch_up_once", max_catchup_sec=20)
    clock.value += 30
    claim, = store.claim_due_tasks("late")
    assert claim["catchup"] and claim["scheduled_for"] == recurring["next_run_at"]
    assert store.complete_execution(claim["exec_id"], status="unknown")
    assert store.get_task(recurring["task_id"], scope=SCOPE)["next_run_at"] == clock.value + 10
    clock.value = recurring["next_run_at"] - 1
    store.update_task(recurring["task_id"], scope=SCOPE, schedule_spec={"seconds": 1})
    clock.value += 1
    assert not store.claim_due_tasks("rewind")
    assert store.get_task(recurring["task_id"], scope=SCOPE)["next_run_at"] == clock.value + 1
    assert store._db.execute("SELECT COUNT(*) FROM task_executions").fetchone()[0] == 1


def test_task_scope_crud_and_safe_public_result(store, clock):
    task = create(store)
    key = task["task_id"]
    owner = replace(SCOPE, creator_id="owner", target_id="group-b", is_owner=True)
    admin = replace(owner, is_owner=False, is_admin=True)
    outsiders = (replace(SCOPE, creator_id="other"), replace(SCOPE, target_id="group-b"),
                 replace(owner, account_id="bot-b"), replace(admin, account_id="bot-b"))
    for outsider in outsiders:
        assert store.get_task(key, scope=outsider) is None
        assert not store.list_tasks(scope=outsider)
        for operation in (store.pause_task, store.resume_task, store.delete_task):
            with pytest.raises(PermissionError):
                operation(key, scope=outsider)
        with pytest.raises(PermissionError):
            store.update_task(key, scope=outsider, content="changed")
    with pytest.raises(PermissionError):
        create(store, kind="once", use_llm=True)
    special = store.create_task(scope=owner, content="greeting", kind="morning_greeting",
                                schedule_type="daily", schedule_spec={"hour": 8, "minute": 0})
    assert store.get_task(special["task_id"], scope=replace(owner, is_owner=False)) is None
    assert store.pause_task(key, scope=admin)["status"] == "paused"
    clock.value += 20
    assert not store.claim_due_tasks("paused")
    with pytest.raises(ValueError):
        store.resume_task(key, scope=owner)
    updated = store.update_task(key, scope=SCOPE, schedule_spec={"run_at": clock.value + 60})
    assert updated["status"] == "paused"
    assert store.resume_task(key, scope=SCOPE)["status"] == "active"
    assert store.delete_task(key, scope=owner)["status"] == "cancelled"
    assert not store.list_tasks(scope=SCOPE)
    public = task_to_public_dict(dict(updated, claim_token="private-claim", last_error="private error"))
    assert public["content"] == public["last_error"] == "[已隐藏]"
    assert "private-claim" not in repr(public) and "member-a" not in repr(public)


@pytest.mark.parametrize("spec", [{"seconds": True}, {"seconds": 0}, {"seconds": float("inf")},
                                    {"seconds": 15, "start_at": float("nan")}])
def test_invalid_schedule_values_are_rejected(store, spec):
    with pytest.raises(ValueError):
        create(store, "interval", spec)


def test_event_wake_and_stop_cancel_in_flight_without_leaks(tmp_path, clock):
    store = ScheduledTaskStore(tmp_path / "stop.db", clock=clock)

    async def run():
        entered = asyncio.Event()
        cleaned = asyncio.Event()

        async def dispatch(task):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                cleaned.set()

        scheduler = TaskScheduler(store, dispatcher=dispatch)
        runner = scheduler.start()
        await asyncio.sleep(0)  # Wait until the initially empty store has armed its event.
        task = create(store)
        clock.value = task["next_run_at"]
        await asyncio.wait_for(entered.wait(), timeout=2)
        await scheduler.stop()
        assert cleaned.is_set() and runner.done()
        with pytest.raises(sqlite3.ProgrammingError):
            store.next_wake_at()
        assert not (asyncio.all_tasks() - {asyncio.current_task()})

    asyncio.run(run())
    restarted = ScheduledTaskStore(tmp_path / "stop.db", clock=clock)
    try:
        result, = restarted.list_tasks(scope=SCOPE)
        assert (result["status"], result["last_status"], result["claim_token"]) == ("completed", "unknown", None)
    finally:
        restarted.close()


def test_dispatch_timeout_is_unknown_and_explicit_model_use_is_recorded(store, clock):
    owner = replace(SCOPE, is_owner=True)
    task = create(store, scope=owner, use_llm=True)
    clock.value = task["next_run_at"]
    cancelled = []

    async def render(claim):
        return "生成后的提醒"

    async def dispatch(claim):
        assert claim["content"] == "生成后的提醒"
        try:
            await asyncio.Future()
        finally:
            cancelled.append(True)

    async def run():
        scheduler = TaskScheduler(store, dispatcher=dispatch, render_with_llm=render, dispatch_timeout_sec=0.01)
        assert await scheduler.tick() == 1
        assert cancelled == [True]
        result = store.get_task(task["task_id"], scope=owner)
        assert result["status"] == "completed" and result["last_status"] == "unknown"
        assert store._db.execute("SELECT llm_used FROM task_executions").fetchone()[0] == 1
        assert await scheduler.tick() == 0
        await scheduler.stop()

    asyncio.run(run())


def test_stop_also_releases_a_manually_started_tick(store, clock):
    task = create(store)
    clock.value = task["next_run_at"]

    async def run():
        entered = asyncio.Event()

        async def dispatch(claim):
            entered.set()
            await asyncio.Future()

        scheduler = TaskScheduler(store, dispatcher=dispatch)
        tick = asyncio.create_task(scheduler.tick())
        await asyncio.wait_for(entered.wait(), timeout=2)
        await asyncio.wait_for(scheduler.stop(), timeout=2)
        assert tick.cancelled()
        with pytest.raises(sqlite3.ProgrammingError):
            store.next_wake_at()

    asyncio.run(run())


NOW = datetime(2026, 12, 23, 10, tzinfo=SHANGHAI)


@pytest.mark.parametrize(("text", "kind", "spec", "content"), [
    ("明天下午三点提醒我交作业", "once", {"run_at": local(2026, 12, 24, 15)}, "交作业"),
    ("每周一早上八点提醒我上课", "weekly", {"weekday": 0, "hour": 8, "minute": 0}, "上课"),
    ("每天早上7点半提醒我背单词", "daily", {"hour": 7, "minute": 30}, "背单词"),
    ("12月25日上午9点提醒我发祝福", "date", {"date": "2026-12-25", "hour": 9, "minute": 0}, "发祝福"),
    ("2026年12月25日 09:00 提醒我开会", "date", {"date": "2026-12-25", "hour": 9, "minute": 0}, "开会"),
    ("30分钟后提醒我关火", "once", {"run_at": NOW.timestamp() + 1800}, "关火"),
    ("2小时后提醒我喝水", "once", {"run_at": NOW.timestamp() + 7200}, "喝水"),
    ("每隔3小时提醒我起身活动", "interval", {"seconds": 10800, "start_at": NOW.timestamp() + 10800}, "起身活动"),
    ("2月29日晚上八点提醒我纪念", "date", {"date": "2028-02-29", "hour": 20, "minute": 0}, "纪念"),
])
def test_parse_create(text, kind, spec, content):
    result = parse_reminder_command(text, now=NOW)
    assert (result["action"], result["schedule_type"], result["schedule_spec"], result["content"]) == (
        "create", kind, spec, content,
    )


@pytest.mark.parametrize(("text", "expected"), [
    ("取消刚才的提醒", {"action": "cancel", "selector": {"latest": True}}),
    ("删除提醒 #xxxx", {"action": "cancel", "selector": {"task_id": "xxxx"}}),
    ("取消交作业的提醒", {"action": "cancel", "selector": {"content": "交作业"}}),
    ("看看我有哪些提醒", {"action": "list"}), ("我的提醒列表", {"action": "list"}),
    ("查一下提醒", {"action": "list"}),
    ("把明天的提醒改到下午五点", {"action": "update", "selector": {"relative_day": "明天"},
                                   "wall_time": {"hour": 17, "minute": 0}}),
    ("把交作业的提醒改到17:00", {"action": "update", "selector": {"content": "交作业"},
                                     "wall_time": {"hour": 17, "minute": 0}}),
    ("暂停交作业的提醒", {"action": "pause", "selector": {"content": "交作业"}}),
    ("恢复交作业的提醒", {"action": "resume", "selector": {"content": "交作业"}}),
])
def test_parse_management(text, expected):
    assert parse_reminder_command(text, now=NOW) == expected


@pytest.mark.parametrize("text", ["明天提醒我交作业", "下午提醒我交作业", "3点提醒我", "明天下午三点提醒我",
                                  "明天三点提醒张三开会", "明天下午三点提醒我们开会", "明天下午三点提醒我妈开会",
                                  "3点提醒我交作业",
                                  "明天25:00提醒我交作业", "2月30日09:00提醒我开会", "把我的提醒改到17:00"])
def test_parse_ambiguous_requests(text):
    result = parse_reminder_command(text, now=NOW)
    assert result["action"] == "clarification_needed" and result["message"]


@pytest.mark.parametrize("text", ["明天下午三点我要交作业", "每周一早上八点都有课", "明天有人提醒我交作业",
                                  "我已经取消交作业的提醒", "他说‘我的提醒列表’"])
def test_ordinary_chat_is_ignored(text):
    assert parse_reminder_command(text, now=NOW) is None


def context(**overrides):
    return ToolCallContext(**(vars(SCOPE) | overrides))


def test_internal_tools_permissions_validation_and_reminder_lifecycle(store, clock):
    async def run():
        tools = InternalToolRegistry(store, max_calls_per_turn=20)
        me = context()
        args = {"content": "交作业", "schedule_type": "once", "schedule_spec": {"run_at": clock.value + 60}}
        for invalid in ({}, args | {"target_id": "other"}, args | {"content": "字" * 1001},
                        args | {"schedule_spec": {"run_at": True}}, args | {"use_llm": True}):
            assert (await tools.call("reminder.create", invalid, context=me)).error == "invalid_arguments"
        reminder = await tools.call("reminder.create", args, context=me)
        assert reminder.ok and reminder.data["content"] == "交作业" and reminder.data["use_llm"] == 0
        key = {"task_id": reminder.data["task_id"]}
        for outsider in (context(target_id="different-group"), context(account_id="different-bot", is_owner=True)):
            assert (await tools.call("reminder.list", {}, context=outsider)).data == []
            assert (await tools.call("reminder.cancel", key, context=outsider)).error == "forbidden"
        assert (await tools.call("reminder.update", key | {"content": "阅读"}, context=me)).data["content"] == "阅读"
        assert (await tools.call("reminder.pause", key, context=me)).data["status"] == "paused"
        assert (await tools.call("reminder.resume", key, context=me)).data["status"] == "active"
        assert (await tools.call("reminder.cancel", key, context=me)).data["status"] == "cancelled"
        assert (await tools.call("reminder.list", {}, context=me)).data == []

    asyncio.run(run())


def test_tool_call_policy_timeout_quota_and_proactive_adapters(store):
    opted_out = set()
    cancelled = []

    async def status(scope):
        if scope.creator_id == "slow":
            try:
                await asyncio.Future()
            finally:
                cancelled.append(True)
        if scope.creator_id == "broken":
            raise RuntimeError("sensitive internal traceback")
        return (scope.account_id, scope.creator_id) not in opted_out

    async def opt_out(scope):
        opted_out.add((scope.account_id, scope.creator_id))
        return True

    async def run():
        tools = InternalToolRegistry(store, timeout_sec=0.01, proactive_status=status, proactive_opt_out=opt_out)
        with pytest.raises(ValueError):
            tools.register("system.shell", status)
        group = context(is_owner=True)
        assert (await tools.call("system.shell", {"command": "anything"}, context=group)).error == "unknown_tool"
        assert (await tools.call("config.self_check", {}, context=group)).error == "forbidden"
        assert (await tools.call("proactive.opt_out", {}, context=group)).error == "forbidden"
        assert (await tools.call("reminder.list", {}, context=group)).error == "call_limit"
        private = dict(chat_type="private", target_id="member-a")
        member = context(**private)
        assert (await tools.call("config.self_check", {}, context=member)).error == "forbidden"
        assert (await tools.call("proactive.opt_out", {}, context=member)).data["enabled"] is False
        assert (await tools.call("proactive.status", {}, context=member)).data["enabled"] is False
        assert (await tools.call("proactive.status", {}, context=context(account_id="bot-b", **private))).data["enabled"]
        owner = context(**private, is_owner=True)
        assert (await tools.call("config.self_check", {}, context=owner)).data["scheduler_store"] == "ready"
        assert (await tools.call("proactive.status", {}, context=context(creator_id="slow"))).error == "timeout"
        assert cancelled == [True]
        failed = await tools.call("proactive.status", {}, context=context(creator_id="broken"))
        assert failed.error == "tool_failed" and failed.data is None

    asyncio.run(run())
