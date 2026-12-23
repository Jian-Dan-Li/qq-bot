"""Restart and wall-clock regressions for proactive delivery."""
import shutil
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from qq_voice_bridge import _scheduler
from qq_voice_bridge._proactive import (
    ProactiveEngine, ProactiveRequest, ProactiveStateStore, _timezone,
    detect_proactive_opt_out, detect_proactive_resubscribe,
)
from qq_voice_bridge._scheduler import ScheduledTaskStore, TaskScope, _next_run, resolve_timezone


class Clock:
    now = datetime(2028, 2, 29, 12, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


POLICY = dict(enabled=True, allow_users=["u", "v"], quiet_hours_enabled=False,
              hourly_limit=10, daily_limit=20, min_interval_sec=0, max_unreplied_streak=0)
REQ = ProactiveRequest("morning_greeting", "a", "u", explicit_authorization=True)
NIGHT = replace(REQ, kind="night_greeting")
SCOPE = TaskScope(account_id="a", chat_type="private", target_id="u", creator_id="u")


def test_preference_restart_and_live_recheck(tmp_path):
    db = tmp_path / "state.db"
    policy = POLICY.copy()
    with closing(ProactiveStateStore(db)) as first, closing(ProactiveStateStore(db)) as second:
        sender = ProactiveEngine(policy_source=lambda: policy, state_store=first)
        writer = ProactiveEngine(policy, state_store=second)
        assert sender.evaluate(REQ).allowed
        writer.record_user_activity("a", "u", "关闭早安问候")
        assert sender.reverify_before_send(REQ).reason == "opt_out"
        assert sender.evaluate(NIGHT).allowed
        assert sender.evaluate(replace(REQ, account_id="b")).allowed
        assert sender.evaluate(replace(REQ, user_id="v")).allowed
        assert sender.reverify_before_send(NIGHT, session_allowed=False).reason == "session_not_allowed"
        policy["deny_users"] = ["u"]
        assert sender.reverify_before_send(REQ).reason == "denied"
        policy["deny_users"].clear()
        assert sender.reverify_before_send(REQ).reason == "opt_out"
    with closing(ProactiveStateStore(db)) as store:
        engine = ProactiveEngine(policy, state_store=store)
        entry, = engine.list_opt_outs("a")
        assert entry["scene"] == REQ.kind and entry["source"] == "user"
        assert engine.evaluate(REQ).reason == "opt_out"
        assert engine.evaluate(NIGHT).allowed
        engine.record_user_activity("a", "u", "不要再主动发消息了")
        assert engine.evaluate(NIGHT).reason == "opt_out"
        engine.record_user_activity("a", "u", "重新开启早安问候")
        assert engine.evaluate(REQ).allowed
        assert engine.evaluate(NIGHT).reason == "opt_out"
    with closing(ProactiveStateStore(db)) as store:
        engine = ProactiveEngine(policy, state_store=store)
        assert engine.evaluate(REQ).allowed
        assert engine.evaluate(NIGHT).reason == "opt_out"
        engine.update_policy({"deny_users": ["u"]})
        engine.record_user_activity("a", "u", "恢复主动消息")
        assert engine.list_opt_outs("a", "u") == []
        assert engine.evaluate(NIGHT).reason == "denied"
        engine.update_policy({"deny_users": []})
        assert engine.evaluate(NIGHT).allowed
        assert engine.evaluate(replace(REQ, explicit_authorization=False)).reason == "not_subscribed"


@pytest.mark.parametrize("text,scene", [
    ("关闭早安问候", REQ.kind), ("别发晚安了", NIGHT.kind), ("不要再主动发消息了", "all"),
    ("取消群聊日报", "digest"), ("别再主动插话了", "chime_in"), ("退订主动消息", "all"),
])
def test_refusals(text, scene):
    assert detect_proactive_opt_out(text) == (True, scene)
    assert detect_proactive_resubscribe(text) == (False, "")


@pytest.mark.parametrize("text", ["不要恢复主动消息", "他说恢复主动消息", "恢复主动消息吗？", "关闭早安问候是什么意思"])
def test_ambiguous_commands(text):
    assert detect_proactive_resubscribe(text) == detect_proactive_opt_out(text) == (False, "")


@pytest.mark.parametrize("failure", [sqlite3.OperationalError, OSError])
def test_failed_write_blocks_until_retry(tmp_path, monkeypatch, failure):
    def fail():
        raise failure()

    store = ProactiveStateStore(tmp_path / "state.db")
    with closing(store):
        engine = ProactiveEngine(POLICY, state_store=store)
        with monkeypatch.context() as patch:
            patch.setattr(store, "_clock", fail)
            assert engine.opt_out_user("a", "u", REQ.kind) is False
            with pytest.raises(OSError):
                engine.record_user_activity("a", "u", "关闭早安问候")
        assert engine.reverify_before_send(NIGHT).reason == "opt_out"
        with closing(ProactiveStateStore(tmp_path / "state.db")) as reopened:
            assert ProactiveEngine(POLICY, state_store=reopened).evaluate(NIGHT).reason == "opt_out"
        assert engine.evaluate(replace(NIGHT, user_id="v")).allowed
        assert engine.resubscribe_user("a", "u", NIGHT.kind)
        assert engine.evaluate(NIGHT).reason == "opt_out"
        assert engine.opt_out_user("a", "u", REQ.kind)
        assert engine.evaluate(NIGHT).allowed
        assert engine.evaluate(REQ).reason == "opt_out"
        assert store.integrity_ok()
    assert not store.integrity_ok()
    assert not engine.opt_out_user("a", "v")
    assert not engine.evaluate(replace(REQ, user_id="v")).allowed
    with closing(ProactiveStateStore(tmp_path / "state.db")) as reopened:
        assert reopened.is_opted_out("a", "v", NIGHT.kind)
        assert reopened.opt_out("a", "v")


@pytest.mark.parametrize("changes,reason,seconds", [
    (dict(hourly_limit=1), "hourly_limit", 3600),
    (dict(daily_limit=1), "daily_limit", 4 * 3600),
    (dict(min_interval_sec=400000), "min_interval", 400000),
    (dict(max_unreplied_streak=1, unreplied_cooldown_sec=400000), "unreplied_cooldown", 400000),
    ({}, "duplicate", 600),
    (dict(proactive_daily_call_limit=1), "llm_budget", 4 * 3600),
    (dict(proactive_daily_token_limit=10), "llm_budget", 4 * 3600),
])
def test_restart_and_expiry(tmp_path, changes, reason, seconds):
    db = tmp_path / "state.db"
    clock = Clock()
    req = replace(REQ, need_llm=reason == "llm_budget", estimated_tokens=2,
                  dedup_key="occurrence" if reason == "duplicate" else None)
    policy = {**POLICY, **changes}
    with closing(ProactiveStateStore(db)) as store:
        engine = ProactiveEngine(policy, state_store=store, clock=clock, dedup_ttl_sec=600)
        if req.need_llm:
            engine.record_llm_usage(req, 9)
        else:
            engine.record_proactive_sent(req)
    clock.now += timedelta(seconds=seconds - 1)
    with closing(ProactiveStateStore(db)) as store:
        store.prune(clock.now)
        engine = ProactiveEngine(policy, state_store=store, clock=clock)
        engine.update_policy(policy, replace=True)
        decision = engine.reverify_before_send(req)
        assert decision.reason == reason
        assert decision.allowed == decision.degrade_to_plain_text == req.need_llm
        assert engine.evaluate(replace(req, account_id="b")).reason == "allowed"
        clock.now += timedelta(seconds=1)
        assert engine.evaluate(req).reason == "allowed"
        store.prune(clock.now + timedelta(days=4))
        for table in ("proactive_dedup", "proactive_llm_usage", "proactive_send_log"):
            assert store._db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_real_activity_reset_survives_restart(tmp_path):
    db = tmp_path / "state.db"
    clock = Clock()
    policy = dict(POLICY, max_unreplied_streak=1)
    with closing(ProactiveStateStore(db)) as store:
        engine = ProactiveEngine(policy, state_store=store, clock=clock)
        engine.record_proactive_sent(REQ)
        engine.record_user_activity("a", "u", is_real_message=False)
        assert engine.evaluate(REQ).reason == "unreplied_cooldown"
        engine.record_user_activity("a", "u")
    with closing(ProactiveStateStore(db)) as store:
        assert ProactiveEngine(policy, state_store=store, clock=clock).evaluate(REQ).allowed
        assert store._db.execute("SELECT last_activity FROM proactive_history").fetchone()[0] == clock.now.timestamp()


@pytest.fixture
def eastern(monkeypatch):
    key = "America/New_York"
    try:
        zone = ZoneInfo(key)
    except ZoneInfoNotFoundError:
        # Older Windows venvs may predate the tzdata dependency.
        root = Path(shutil.which("git")).resolve().parents[1] / "mingw64/share/zoneinfo"
        with (root / key).open("rb") as file:
            zone = ZoneInfo.from_file(file, key=key)
        monkeypatch.setattr(_scheduler, "ZoneInfo", lambda name: zone if name == key else ZoneInfo(name))
    assert _timezone(key) == resolve_timezone(key) == zone
    return zone


@pytest.mark.parametrize("month,day,hour,utc_hour,utc_minute", [(3, 12, 2, 7, 0), (11, 5, 1, 5, 30)])
def test_dst_dispatch_once(eastern, month, day, hour, utc_hour, utc_minute):
    clock = Clock()
    due = datetime(2028, month, day, utc_hour, utc_minute, tzinfo=timezone.utc)
    clock.now = due - timedelta(hours=12)
    spec = dict(hour=hour, minute=30)
    with closing(ScheduledTaskStore(clock=clock)) as store:
        task = store.create_task(scope=SCOPE, content="test", schedule_type="daily",
                                 schedule_spec=spec, timezone=eastern.key)
        assert task["next_run_at"] == due.timestamp()
        assert _next_run("weekly", dict(spec, weekday=6), eastern, clock.now.timestamp()) == due.timestamp()
        clock.now = due
        assert store.handle_overdue() == 0
        claim, = store.claim_due_tasks("one")
        assert not claim["catchup"]
        assert store.complete_execution(claim["exec_id"], status="sent")
        clock.now += timedelta(hours=1)
        assert not store.claim_due_tasks("two")
        tomorrow = datetime(2028, month, day + 1, hour, 30, tzinfo=eastern).timestamp()
        assert store.next_wake_at() == _next_run("daily", spec, eastern, due.timestamp()) == tomorrow
        assert _next_run("date", dict(spec, date=due.date().isoformat()), eastern, due.timestamp()) is None


@pytest.mark.parametrize("name,hours", [("Asia/Shanghai", 8), ("UTC", 0), ("UTC+8", 8),
                                         ("+08:00", 8), ("-05:00", -5), ("UTC+05:30", 5.5)])
def test_timezone_boundaries(name, hours):
    zone = resolve_timezone(name)
    start = datetime(2028, 2, 28, 23, 59, tzinfo=zone)
    assert start.utcoffset() == start.astimezone(_timezone(name)).utcoffset() == timedelta(hours=hours)
    spec = dict(hour=0, minute=0)
    leap = _next_run("daily", spec, zone, start.timestamp())
    assert leap == datetime(2028, 2, 29, tzinfo=zone).timestamp()
    assert _next_run("daily", spec, zone, leap) == datetime(2028, 3, 1, tzinfo=zone).timestamp()


def test_timezone_edit():
    clock = Clock()
    with closing(ScheduledTaskStore(clock=clock)) as store:
        task = store.create_task(scope=SCOPE, content="test", schedule_type="daily", timezone="UTC",
                                 schedule_spec=dict(hour=15, minute=0))
        assert task["next_run_at"] == (clock.now + timedelta(hours=3)).timestamp()
        store.update_task(task["task_id"], scope=SCOPE, timezone="UTC+8")
        clock.now += timedelta(hours=3)
        assert not store.claim_due_tasks("old")
        assert store.next_wake_at() == datetime(2028, 3, 1, 7, tzinfo=timezone.utc).timestamp()


@pytest.mark.parametrize("name", ["", "../UTC", "Mars/Unknown", "UTC+24", "-12:60", "UTC+8:7", None])
def test_invalid_zones(name):
    for resolver in (_timezone, resolve_timezone):
        with pytest.raises(ValueError):
            resolver(name)
