from dataclasses import replace

import pytest

from qq_voice_bridge.soma import BodyEngine, BodyState, SomaClock, decay_toward


def test_decay_and_backwards(tmp_path):
    assert decay_toward(80, 20, 100, 100) == 50
    assert decay_toward(80, 20, -1, 100) == 80
    assert SomaClock.elapsed(200, 100) == 0
    assert BodyEngine().advance(BodyState(), -10) == BodyState()
    with pytest.raises(ValueError):
        decay_toward(1, 0, 5, 0)


def test_wake_sleep_debt_and_recovery(tmp_path):
    engine = BodyEngine()
    start = BodyState()
    awake = engine.advance(start, 12*3600, activity="工作")
    assert awake.energy < start.energy and awake.fatigue > start.fatigue
    assert awake.sleepiness > start.sleepiness and awake.comfort < start.comfort
    late = engine.advance(start, 12*3600, activity="工作", past_bedtime=True)
    assert late.sleep_debt > awake.sleep_debt
    tired = engine.advance(replace(start, sleep_debt=late.sleep_debt), 12*3600, activity="工作")
    assert tired.fatigue > awake.fatigue and tired.sleepiness > awake.sleepiness
    slept = engine.advance(awake, 8*3600, activity="睡眠")
    assert slept.asleep and slept.energy > awake.energy and slept.fatigue < awake.fatigue
    assert slept.sleep_debt < awake.sleep_debt and slept.sleepiness < awake.sleepiness
    assert slept.social_energy > awake.social_energy and slept.comfort > awake.comfort
    assert slept.stress < awake.stress


def test_meal_hydration_rest_and_flood(tmp_path):
    engine = BodyEngine()
    s = BodyState(hunger=85, thirst=90, stress=80, comfort=35)
    for meal in ("早餐", "午饭", "晚饭"):
        after = engine.advance(s, 1800, activity=meal)
        assert after.hunger < 30 and after.thirst < 40
    rested = engine.advance(s, 3600, activity="休息")
    assert rested.stress < s.stress and rested.comfort > s.comfort
    assert engine.advance(s, 3600, activity="工作").thirst < s.thirst
    body = s
    for i in range(1000):
        body = engine.interact(body, group=True, positive=True, recent_count=i)
    assert 0 < s.social_energy-body.social_energy < 1
    assert body.stress < s.stress and body.comfort > s.comfort


def test_long_advance_stable_and_segmented(tmp_path, monkeypatch):
    engine = BodyEngine()
    calls = 0
    original = engine._segment
    def count(*args):
        nonlocal calls
        calls += 1
        return original(*args)
    monkeypatch.setattr(engine, "_segment", count)
    state = engine.advance(BodyState(updated_at=1700000000), 35*86400)
    assert state.updated_at == 1700000000+35*86400
    assert calls < 2000
    assert 0 <= state.sleep_debt < 24
    assert all(0 < v < 100 for k, v in vars(state).items() if k not in ("asleep", "updated_at", "sleep_debt"))
