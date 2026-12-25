from datetime import datetime, timedelta

import pytest

from qq_voice_bridge.soma import ACTIVITIES, EVENT_TYPES, RhythmEngine, SomaPolicy, resolve_timezone


def test_restart_and_jitter(tmp_path):
    engine = RhythmEngine()
    plan = engine.plan_for("a", "p", "2026-12-24")
    assert plan == RhythmEngine().plan_for("a", "p", "2026-12-24")
    assert abs(plan.wake_minute-450) <= 20
    assert len({engine.plan_for("a", str(i), plan.date_key).wake_minute for i in range(12)}) > 1
    assert all(b.kind == "planned" and b.activity in ACTIVITIES for b in plan.activities)
    for kind in EVENT_TYPES:
        assert engine.life_event(0, "学习", kind).event_type == kind


@pytest.mark.parametrize("sleep", ["23:40", "00:30"])
def test_sleep_boundaries(tmp_path, sleep):
    p = SomaPolicy(weekday_sleep=sleep, weekday_wake="08:10", daily_jitter_minutes=0)
    engine = RhythmEngine(p)
    plan = engine.plan_for("a", "p", "2026-12-24")
    tz = resolve_timezone(plan.timezone)
    now = datetime(2026, 12, 24, 1, tzinfo=tz)
    assert engine.current_activity(now, plan) == "睡眠"
    assert engine.next_transition(now, plan) == (now.replace(hour=8, minute=10), "起床")
    assert engine.current_activity(now.replace(hour=8, minute=10), plan) == "起床"
    assert engine.current_activity(now.replace(hour=13), plan) == "午休"
    assert engine.current_activity(now.replace(hour=13, minute=40), plan) != "午休"
    if sleep == "00:30":
        assert engine.current_activity(now.replace(hour=0, minute=29), plan) == "准备睡觉"
        assert engine.current_activity(now.replace(hour=0, minute=30), plan) == "睡眠"


def test_weekend_and_nap_toggle(tmp_path):
    engine = RhythmEngine(SomaPolicy(daily_jitter_minutes=0, nap_enabled=False))
    plan = engine.plan_for("a", "p", "2026-12-26")
    assert plan.is_weekend and plan.wake_minute == 540 and plan.sleep_minute == 15
    assert all(b.activity != "午休" for b in plan.activities)
    assert plan.activities[0].activity == "睡眠"  # Friday went to bed before midnight.
    assert plan.activities[-1].activity == "准备睡觉"
    now = datetime(2026, 12, 26, 23, 55, tzinfo=resolve_timezone(plan.timezone))
    assert engine.next_transition(now, plan) == (now+timedelta(minutes=20), "睡眠")


def test_zones_dst_and_nonblocking_modes(tmp_path):
    for zone, hours in (("UTC", 0), ("Asia/Shanghai", 8), ("UTC-03:30", -3.5)):
        assert datetime(2026, 1, 1, tzinfo=resolve_timezone(zone)).utcoffset() == timedelta(hours=hours)
    zone = "America/New_York"
    tz = resolve_timezone(zone)
    assert datetime(2026, 7, 1, tzinfo=tz).utcoffset() == timedelta(hours=-4)
    assert datetime(2026, 1, 1, tzinfo=tz).utcoffset() == timedelta(hours=-5)
    hints = set()
    for mode in ("light", "natural"):
        engine = RhythmEngine(SomaPolicy(timezone=zone, weekend_wake="02:30", daily_jitter_minutes=0,
                                          sleep_simulation_mode=mode))
        plan = engine.plan_for("a", "p", "2026-03-08")
        now = datetime(2026, 3, 8, 1, 59, tzinfo=tz)
        transition, activity = engine.next_transition(now, plan)
        assert transition.timestamp()-now.timestamp() == 60 and activity == "早餐"
        hints.add(engine.sleep_hint())
    assert len(hints) == 2
    repeated = datetime(2026, 11, 1, 1, 30, tzinfo=tz)
    assert repeated.replace(fold=1).timestamp()-repeated.timestamp() == 3600
