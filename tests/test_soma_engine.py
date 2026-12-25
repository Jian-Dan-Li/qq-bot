from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import re
import sqlite3

import pytest

from qq_voice_bridge.soma import (
    BodyState, MindState, RelationState, SomaClock, SomaDecisionRecord, SomaEngine, SomaPolicy,
    SomaRevisionConflictError, SomaScope,
)

S = SomaScope("account", "persona", "private:local")


@pytest.fixture
def runtime(tmp_path):
    time = [1700010000.]
    engine = SomaEngine(tmp_path, clock=SomaClock(lambda: time[0], lambda: time[0]))
    yield engine, time
    engine.stop()


def send(engine, key="msg", scope=S):
    return engine.on_user_input(scope, stable_event_id=key, intent="casual_chat",
                                text="谢谢", source_memory_id="memory")[0]


def commit(engine, gen, key="msg", scope=S, **options):
    return engine.on_delivery_committed(scope, stable_event_id=key, expected_generation=gen, **options)


def test_modes_and_long_off(runtime, tmp_path):
    e, time = runtime
    assert e.health().status == "disabled" and e.tick_once() == 0
    assert send(e) == 0 and not (tmp_path / "soma.db").exists()
    e.set_mode("shadow", expected_revision=0)
    gen = send(e)
    assert not e.build_expression(e.snapshot(S), intent="comfort_seeking").inject
    assert commit(e, gen)
    time[0] += 60
    assert e.tick_once() == 1 and e.health().last_tick_at == time[0]
    old = e.snapshot(S)
    stale = send(e, "stale")
    e.set_mode("off")
    assert not commit(e, stale, "stale")
    time[0] += 365*86400
    e.set_mode("active")
    assert not commit(e, stale, "stale")
    assert e.snapshot(S).body.energy == old.body.energy
    assert e.build_expression(e.snapshot(S), intent="comfort_seeking").inject
    with pytest.raises(SomaRevisionConflictError):
        e.set_mode("off", expected_revision=0)
    assert e.get_policy().mode == "active"


def test_read_only_and_atomic_commit(runtime):
    e, time = runtime
    e.set_mode("active")
    gen = send(e)
    view = e.snapshot(S)
    assert gen == send(e) and view == e.snapshot(S)
    assert e.health().pending_events == 1
    time[0] += 90
    assert e.snapshot(S).revision == view.revision and e.snapshot(S).relation is None
    with pytest.raises(FrozenInstanceError):
        view.body.energy = 0
    assert not commit(e, gen, delivered=False)
    assert not commit(e, gen, delivery_status="uncertain")
    assert not commit(e, gen, delivery_status="failed")
    assert e.health().pending_events == 1
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(lambda _: commit(e, gen), range(30))) == 1
    after = e.snapshot(S)
    assert e.health().pending_events == 0 and after.relation.interaction_count == 1
    with pytest.raises(TypeError):
        after.relation.cooldowns["praise"] = 0
    assert not commit(e, gen, "unknown")
    e.stop()
    e.start()
    assert e.snapshot(S).rhythm_plan == after.rhythm_plan and not commit(e, gen)


def test_resets_and_memory(runtime):
    e, _ = runtime
    e.set_mode("active")
    assert commit(e, send(e))
    gen = send(e, "next")
    before = e.snapshot(S)
    with pytest.raises(SomaRevisionConflictError):
        e.reset_persona_state(*S.persona_key, expected_revision=before.revision+1)
    assert e.reset_relation(*S.persona_key, S.target_key, expected_revision=before.relation.revision)
    assert not commit(e, gen, "next")
    assert e.snapshot(S).relation is None
    gen = send(e, "third")
    e.reset_persona_state(*S.persona_key)
    assert not commit(e, gen, "third")
    gen = send(e, "fourth")
    assert e.invalidate_memory_events(S.account_id, memory_id="memory")
    assert not commit(e, gen, "fourth")
    gen = send(e, "last")
    other = replace(S, chat_key="private:other")
    valid = send(e, "last", other)
    assert e.invalidate_memory_events(S.account_id, chat_key=S.chat_key)
    assert not commit(e, gen, "last")
    assert e.snapshot(S).reset_generation > gen
    assert commit(e, valid, "last", other)
    assert len(e.list_personas(S.account_id)) == 1
    new = e.regenerate_today_rhythm(*S.persona_key)
    assert new.rhythm.seed != before.rhythm_plan.seed and new.rhythm == e.snapshot(S).rhythm_plan


def test_expression(runtime):
    e, _ = runtime
    e.set_mode("active")
    gen = send(e)
    view = replace(e.snapshot(S), body=BodyState(sleepiness=93), relation=RelationState(trust=0, hurt=99))
    for intents, minimum, maximum in [
        ("casual_chat greeting daily_share sharing_daily playful_banter teasing_joke brief_ack short_ack farewell", 50, 120),
        ("emotional_venting comfort_seeking seeking_comfort", 100, 200),
        ("serious_question study_tech", 0, 50),
        ("command summary daily_digest repeat memory_extract", 0, 0),
    ]:
        for intent in intents.split():
            plan = e.build_expression(view, intent=intent, available_voice_emotions=("neutral", "happy"))
            assert minimum <= plan.token_budget <= maximum
            assert plan.estimated_tokens <= plan.token_budget
            assert plan.inject == bool(maximum)
            assert not re.search(r"[a-zA-Z0-9{}\[\]/]|惩罚|羞辱|拒答", plan.guidance)
            assert "local" not in plan.state_fingerprint
            if maximum == 50:
                assert "准确" in plan.guidance and plan.voice_emotion_hint == "neutral"
    for options in (dict(is_raw_mode=True), dict(emotion_enabled=False), dict(task_kind="summary")):
        plan = e.build_expression(view, intent="casual_chat", **options)
        assert not plan.inject and not plan.guidance and not plan.voice_emotion_hint
    calm = replace(view, body=BodyState(), mind=MindState())
    assert not e.build_expression(calm, intent="greeting").inject
    plan = e.build_expression(view, intent="casual_chat", available_voice_emotions=("calm",))
    assert plan.voice_emotion_hint == "calm"
    assert not e.build_expression(view, intent="casual_chat", available_voice_emotions=("happy",)).voice_emotion_hint
    assert commit(e, gen, expression_plan=plan)
    assert e.build_expression(view, intent="casual_chat").skip_reason == "repeated"
    for i in range(3):
        assert commit(e, send(e, str(i)), str(i))
    assert e.build_expression(view, intent="casual_chat").inject
    e.update_policy({"inject_enabled": False})
    assert not e.build_expression(view, intent="emotional_venting").inject


def test_diagnostics_and_failure(runtime, monkeypatch):
    e, _ = runtime
    e.set_mode("active")
    raw = "sensitive/path"
    for i in range(520):
        e.record_decision(SomaDecisionRecord(i, *S.persona_key, "private", intent=raw,
                                            skip_reason=raw, body_impact=raw, voice_hint=raw))
    entries = e.get_recent_decisions(S.account_id, limit=512)
    assert len(entries) == 512 and entries[0].timestamp == 519
    assert raw not in repr(entries) and not e.get_recent_decisions("other")
    gen = send(e)
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError(raw)
    with monkeypatch.context() as m:
        m.setattr(e.store, "save_relation", fail)
        assert not commit(e, gen)
        assert e.health().status == "degraded" and raw not in repr(e.health())
    assert commit(e, gen)
    assert e.tick_once() == 1 and e.health().status == "ok"


def test_corrupt_and_safe_fallback(tmp_path):
    path = tmp_path / "soma.db"
    path.write_bytes(b"invalid database"*120)
    original = path.read_bytes()
    e = SomaEngine(path, policy_provider=lambda: SomaPolicy(mode="active"))
    assert e.health().status == "corrupt"
    assert not e.build_expression(e.snapshot(S), intent="comfort_seeking").inject
    assert send(e) == 0 and not commit(e, 0)
    assert not e.list_personas(S.account_id) and not e.list_relations(*S.persona_key)
    e.stop()
    assert path.read_bytes() == original


def test_group_flood_limit_persists_across_restart(runtime):
    e, time = runtime
    e.set_mode("active")
    group = SomaScope("a", "p", "group:g", "member", "group")
    initial = e.snapshot(group).body.social_energy
    for i in range(40):
        if i == 5:
            e.stop()
            e.start()
        scope = replace(group, sender_id=str(i))
        assert commit(e, send(e, str(i), scope), str(i), scope)
    final = e.snapshot(group).body.social_energy
    assert 0 < initial-final < 1
    time[0] -= 3600
    e.tick_once()
    assert e.snapshot(group).body.social_energy == final
