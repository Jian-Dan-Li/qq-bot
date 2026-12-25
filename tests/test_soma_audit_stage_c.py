"""Stage C1 Soma audit regression tests (S16 relationship curve & S17 expression mapping).

All database and sandbox paths are confined to ``tmp_path``.
"""
from __future__ import annotations

import re
from dataclasses import replace

import pytest

from qq_voice_bridge.soma import (
    EMOTIONS, EXPRESSION_FACTORS, RELATION_STAGES, BodyState, HeartEngine, MindState,
    RelationState, RhythmPlan, SomaClock, SomaEngine, SomaExpressionBuilder,
    SomaExpressionPlan, SomaHealth, SomaPolicy, SomaScope, SomaSnapshot,
    relation_score, relation_stage,
)

FORBIDDEN_GUIDANCE = re.compile(
    r"[A-Za-z0-9{}\[\]/_.]|抱抱|摸摸头|亲亲|宝贝|想你|爱你|依赖|嫉妒|占有|"
    r"惩罚|羞辱|拒答|必须|只属于|别离开|closeness|trust|familiarity|stability|"
    r"curiosity|expression_need|social_energy|sleepiness|fatigue|sleep_debt|hurt|tension"
)
FORBIDDEN_COERCION = ("恋爱", "暧昧", "占有", "嫉妒", "依赖", "强迫", "必须", "惩罚", "羞辱")


def _relation(score):
    """A relation whose effective progression score is exactly ``score``."""
    return RelationState(familiarity=score, closeness=score, trust=50 + score / 2)


def _snapshot(*, body=None, mind=None, relation=None, mode="active", policy=None):
    return SomaSnapshot(
        mode=mode,
        health=SomaHealth(status="ok", mode=mode),
        scope=SomaScope("10001", "default", "private:20002"),
        now_ts=1700000000.0,
        timezone="Asia/Shanghai",
        body=body if body is not None else BodyState(),
        mind=mind if mind is not None else MindState(),
        rhythm_plan=RhythmPlan("2026-01-01", "Asia/Shanghai", False, 450, 1410,
                               True, 780, 820),
        current_activity="休息",
        next_transition_at=1700003600.0,
        next_activity="工作",
        relation=relation,
    )


def _plan(snapshot, intent="casual_chat", *, policy=None, **kwargs):
    return SomaExpressionBuilder(policy or SomaPolicy(mode=snapshot.mode)).build(
        snapshot, intent=intent, **kwargs)


def _factors(plan):
    return plan.factors.split(",") if plan.factors else []


# --------------------------------------------------------------------- S16
def test_s16_relation_stage_boundaries_and_damping():
    expected = (
        (0, "acquaintance", "初识", "刚建立联系，交流礼貌克制"),
        (10, "warming", "逐渐熟悉", "已有多次交流，语气更放松"),
        (25, "casual", "自然随意", "日常对话自然流畅，可适度幽默"),
        (45, "close", "比较亲近", "熟悉彼此习惯，沟通轻松有温度"),
        (65, "familiar", "高度熟悉", "默契度高，回应更贴心简练"),
        (85, "bonded", "长期稳定亲近", "长期稳定信任，从容自然"),
    )
    assert tuple(code for code, _, _ in RELATION_STAGES) == tuple(e[1] for e in expected)
    for index, (boundary, code, label, description) in enumerate(expected):
        assert relation_stage(_relation(boundary)) == (code, label, description)
        assert relation_score(_relation(boundary)) == pytest.approx(boundary)
        if index:
            assert relation_stage(_relation(boundary - 0.001))[0] == expected[index - 1][1]
    assert relation_stage(_relation(100)) == ("bonded", "长期稳定亲近", "长期稳定信任，从容自然")
    assert relation_stage(None) == ("acquaintance", "初识", "刚建立联系，交流礼貌克制")

    for _, label, description in RELATION_STAGES:
        assert not any(word in label + description for word in FORBIDDEN_COERCION)

    # Tension / hurt gently damp the composite score without erasing earned progression.
    calm = _relation(90)
    strained = replace(calm, tension=80, hurt=40)
    assert relation_score(calm) == pytest.approx(90)
    assert 0.75 * 90 <= relation_score(strained) < relation_score(calm)
    assert relation_stage(strained)[0] == "familiar"

    # Inactivity never deducts trust (nor any other score).
    decayed = HeartEngine.decay(replace(calm, comfort=90, tension=30, hurt=20), 1700000000 + 365*86400)
    assert decayed.trust == calm.trust
    assert decayed.familiarity == calm.familiarity and decayed.closeness == calm.closeness


def _simulate(days, per_day):
    """Deterministic steady daily chatting; return per-day snapshots of relation state."""
    heart = HeartEngine()
    state = RelationState()
    now = 1700000000.0
    checkpoints = {}
    for day in range(1, days + 1):
        for slot in range(per_day):
            category = "praise" if slot % 10 == 0 else "normal_chat"
            state = heart.apply(state, category, now)
            # Cooldown blocks a second score event for the same category within 120 seconds.
            assert heart.apply(state, category, now + 30) == state
            assert state.daily_gain <= heart.daily_cap + 1e-9
            now += 86400.0 / per_day
        assert state.trust >= 50 and state.daily_gain <= heart.daily_cap + 1e-9
        checkpoints[day] = state
    return checkpoints


def test_s16_deterministic_progression_curves():
    low = _simulate(90, 10)
    medium = _simulate(90, 40)
    assert low == _simulate(90, 10) and medium == _simulate(90, 40)

    # Anti-spam daily cap is intact at both frequencies.
    assert all(s.daily_gain <= 4.0 + 1e-9 for s in (*low.values(), *medium.values()))
    assert medium[1].daily_gain > low[1].daily_gain

    # Trust never decays for inactivity: any stored state keeps its trust after a long idle gap.
    for state in (low[7], low[30], low[90], medium[7], medium[30], medium[90]):
        assert HeartEngine.decay(state, 1700000000 + 10 * 365 * 86400).trust == state.trust
        assert state.interaction_count > 0 and 0 <= relation_score(state) <= 100
        assert not any(word in "".join(relation_stage(state)) for word in FORBIDDEN_COERCION)

    # Low (10/day): warming within a week, casual within a month, familiar only after months.
    assert relation_stage(low[7])[0] == "warming"
    assert relation_stage(low[30])[0] == "casual"
    assert relation_stage(low[90])[0] == "familiar"
    # Medium (40/day): casual within weeks, familiar around a month, bonded after months.
    assert relation_stage(medium[7])[0] == "casual"
    assert relation_stage(medium[30])[0] == "familiar"
    assert relation_stage(medium[90])[0] == "bonded"

    for day in (7, 30, 90):
        assert relation_score(medium[day]) > relation_score(low[day])
        assert medium[day].familiarity > low[day].familiarity
        assert medium[day].trust > low[day].trust
        assert medium[day].closeness > low[day].closeness
        assert medium[day].comfort > 60 and low[day].comfort > 60
    # Diminishing returns: later growth is slower than early growth at the same frequency.
    early_rate = (relation_score(medium[7]) - relation_score(RelationState())) / 7
    late_rate = (relation_score(medium[30]) - relation_score(medium[7])) / 23
    assert late_rate < early_rate


# --------------------------------------------------------------------- S17
def test_s17_relation_stage_gradient_and_factors():
    policy = SomaPolicy(mode="active")
    voices = ("neutral", "gentle", "happy", "calm", "平静")
    observed = {}
    for score, code, label, _ in (
        (5, "acquaintance", "初识", ""),
        (15, "warming", "逐渐熟悉", ""),
        (35, "casual", "自然随意", ""),
        (55, "close", "比较亲近", ""),
        (75, "familiar", "高度熟悉", ""),
        (95, "bonded", "长期稳定亲近", ""),
    ):
        snap = _snapshot(relation=_relation(score))
        plan = _plan(snap, policy=policy, available_voice_emotions=voices)
        tags = _factors(plan)
        assert tags and all(t in EXPRESSION_FACTORS for t in tags)
        assert tags[-1] == "relation_" + code
        assert code in plan.state_fingerprint
        observed[code] = (plan.guidance, plan.expression_tendency, plan.relation_summary,
                          plan.skip_reason, plan.voice_emotion_hint)
        assert not FORBIDDEN_GUIDANCE.search(plan.guidance)
        assert plan.inject == (plan.voice_emotion_hint in voices)

    # Not a single >=65 cliff: three distinct progressive guidance/tendency bands,
    # and low/medium stages are visibly different in guidance or salience.
    assert len({observed[code][:3] for code in ("casual", "close", "familiar", "bonded")}) == 4
    assert observed["casual"][:4] != observed["warming"][:4]
    assert observed["warming"][3] == "low_salience" and observed["acquaintance"][3] == "low_salience"
    assert observed["casual"][2] == "casual" and observed["close"][2] == "close"
    assert observed["familiar"][2] == "familiar" and observed["bonded"][2] == "bonded"
    assert observed["acquaintance"][4] != observed["bonded"][4] or observed["acquaintance"][1] != observed["bonded"][1]

    # Trust, familiarity and hurt/tension modulate the relation salience smoothly.
    strained = replace(_relation(95), tension=55, hurt=40)
    relaxed = replace(_relation(95), trust=98, familiarity=98, tension=0, hurt=0)
    strained_plan = _plan(_snapshot(relation=strained))
    relaxed_plan = _plan(_snapshot(relation=relaxed))
    assert strained_plan.expression_tendency == "restrained"
    assert relaxed_plan.expression_tendency == "warm"
    assert strained_plan.guidance != relaxed_plan.guidance
    assert "reserved" in _factors(strained_plan)


def test_s17_multi_factor_priority_cascade():
    tired_body = BodyState(sleepiness=92, fatigue=85, social_energy=20, comfort=45)
    low_social_body = BodyState(social_energy=18)
    high = _relation(95)
    curious_mind = MindState(curiosity=92, stability=80, security=80, expression_need=45)
    mood_mind = MindState(primary_emotion="开心", intensity=.85, stability=80, security=80)
    concise_mind = MindState(expression_need=12, stability=80, security=80)
    fragile_mind = MindState(stability=30, security=35, intensity=.45)
    all_available = ("neutral", "calm", "gentle", "caring", "happy", "平静", "温柔")

    # (1) Serious / tech accuracy beats caring, fatigue, mood, curiosity and relation stage.
    serious = _plan(_snapshot(body=tired_body, mind=fragile_mind, relation=replace(high, hurt=50)),
                    "serious_question", available_voice_emotions=all_available)
    assert "准确完整" in serious.guidance and serious.expression_tendency == "clear"
    assert serious.voice_emotion_hint == "neutral"
    assert serious.body_summary == "" and serious.relation_summary == ""
    assert _factors(serious)[0] == "serious_tech"
    assert "sleepy" in _factors(serious)

    # (2) Caring beats fatigue, low social energy, curiosity and bonded relation.
    caring = _plan(_snapshot(body=tired_body, mind=curious_mind, relation=high),
                   "emotional_venting", available_voice_emotions=all_available)
    assert "先理解对方说出的感受" in caring.guidance
    assert caring.expression_tendency == "caring"
    assert caring.body_summary == "" and caring.relation_summary == ""
    assert _factors(caring)[0] == "caring" and "sleepy" in _factors(caring)
    assert "low_social_energy" in _factors(caring)

    # (3) Physical fatigue / sleepiness and low social energy beat mood, curiosity and relation.
    fatigue = _plan(_snapshot(body=tired_body, mind=mood_mind, relation=high),
                    available_voice_emotions=all_available)
    assert fatigue.body_summary == "sleepy"
    assert fatigue.expression_tendency == "gentle"
    assert "措辞简洁平和" in fatigue.guidance and "完整回应" in fatigue.guidance
    assert _factors(fatigue)[:2] == ["sleepy", "low_social_energy"]
    assert "mood" in _factors(fatigue)

    social = _plan(_snapshot(body=low_social_body, mind=curious_mind, relation=high),
                   available_voice_emotions=all_available)
    assert social.expression_tendency == "brief"
    assert social.body_summary == ""
    assert "简洁平和" in social.guidance and _factors(social)[0] == "low_social_energy"

    hungry = _plan(_snapshot(body=BodyState(hunger=96), mind=curious_mind, relation=high))
    assert hungry.body_summary == "hungry" and hungry.expression_tendency == "brief"
    assert _factors(hungry)[0] == "hungry"

    # (4) Primary mood, stability, curiosity, expression/social need beat relation stage.
    fragile = _plan(_snapshot(mind=fragile_mind, relation=replace(high, tension=45, hurt=35)))
    assert fragile.expression_tendency == "restrained" and "克制" in fragile.guidance
    assert "low_stability" in _factors(fragile) and "reserved" in _factors(fragile)

    curious = _plan(_snapshot(mind=curious_mind, relation=high))
    assert curious.expression_tendency == "expressive" and "小问题" in curious.guidance
    assert _factors(curious)[0] == "curious"

    concise = _plan(_snapshot(mind=concise_mind, relation=high))
    assert concise.expression_tendency == "brief" and "简练" in concise.guidance
    assert _factors(concise)[0] == "concise"

    mood = _plan(_snapshot(mind=mood_mind, relation=high))
    assert mood.expression_tendency == "expressive" and "轻快" in mood.guidance
    assert _factors(mood)[0] == "mood"

    # (5) Relation stage alone provides a subtle, non-cliff gradient.
    bond_only = _plan(_snapshot(relation=high))
    assert bond_only.expression_tendency == "warm" and bond_only.relation_summary == "bonded"


def test_s17_expression_influence_is_smooth_scale():
    moderate = _snapshot(mind=MindState(primary_emotion="开心", intensity=.40),
                         relation=_relation(75))
    def policy(influence):
        return SomaPolicy(mode="active", expression_influence=influence)

    assert _plan(moderate, policy=policy(0.0)).skip_reason == "low_salience"
    assert _plan(moderate, policy=policy(.1)).skip_reason == "low_salience"
    assert _plan(moderate, policy=policy(.7)).inject is True
    assert _plan(moderate, policy=policy(1.0)).inject is True

    # Low but positive influence still allows strong physical / caring signals (no kill-switch).
    tired = _snapshot(body=BodyState(sleepiness=95))
    assert _plan(tired, policy=policy(.1)).inject is True
    assert _plan(_snapshot(), "emotional_venting", policy=policy(.1)).inject is True
    assert _plan(_snapshot(), "emotional_venting", policy=policy(0.0)).inject is False


def test_s17_clean_guidance_voice_coverage_and_factors():
    all_voices = ("neutral", "calm", "gentle", "caring", "happy", "excited", "平静", "温柔")
    for emotion in EMOTIONS:
        mind = MindState(primary_emotion=emotion, intensity=.9)
        plan = _plan(_snapshot(mind=mind, relation=_relation(55)),
                     available_voice_emotions=all_voices)
        assert plan.inject and not FORBIDDEN_GUIDANCE.search(plan.guidance)
        assert plan.voice_emotion_hint in all_voices
        assert plan.estimated_tokens <= plan.token_budget
        assert plan.estimated_tokens == len(plan.guidance) * 2
        assert _factors(plan) and all(tag in EXPRESSION_FACTORS for tag in _factors(plan))

    for intent in ("serious_question", "study_tech", "emotional_venting", "comfort_seeking",
                   "seeking_comfort", "casual_chat", "greeting", "farewell"):
        plan = _plan(_snapshot(body=BodyState(sleepiness=95, hunger=96, social_energy=10),
                               mind=MindState(stability=25, security=25, curiosity=95,
                                              expression_need=10, intensity=.9),
                               relation=replace(_relation(95), tension=60, hurt=60)),
                     intent, available_voice_emotions=all_voices)
        assert not FORBIDDEN_GUIDANCE.search(plan.guidance)
        assert plan.voice_emotion_hint in all_voices
        assert plan.estimated_tokens <= plan.token_budget
        tags = _factors(plan)
        assert tags and len(tags) <= 6 and all(tag in EXPRESSION_FACTORS for tag in tags)
        assert len(tags) == len(set(tags))
        assert ",".join(tags) == plan.factors


def test_s17_repeat_suppression_compares_fingerprint():
    snap = _snapshot(relation=_relation(75))
    plan = _plan(snap)
    assert plan.inject and plan.state_fingerprint
    # The prior plan has the SAME fingerprint but DIFFERENT guidance: the old
    # ``prior == fingerprint`` check would fail to suppress this.
    prior = SomaExpressionPlan(inject=True, guidance="完全不同的旧指引",
                               state_fingerprint=plan.state_fingerprint,
                               expression_tendency="warm")
    repeated = _plan(snap, recent_history=(None, prior))
    assert repeated.skip_reason == "repeated"
    assert repeated.inject is False and repeated.guidance == ""
    assert repeated.factors == plan.factors

    # A different fingerprint with identical guidance is also suppressed.
    prior_other = SomaExpressionPlan(inject=True, guidance=plan.guidance,
                                     state_fingerprint="other-fingerprint")
    assert _plan(snap, recent_history=(prior_other,)).skip_reason == "repeated"
    # Neither fingerprint nor guidance matches -> injection proceeds.
    fresh = SomaExpressionPlan(inject=True, guidance="另一条指引",
                               state_fingerprint="other-fingerprint")
    assert _plan(snap, recent_history=(fresh,)).inject is True


def test_s17_shadow_mode_computes_candidate_and_factors(tmp_path):
    time = [1700000000.0]
    engine = SomaEngine(tmp_path / "shadow.db", policy=SomaPolicy(mode="shadow"),
                        clock=SomaClock(lambda: time[0], lambda: time[0]))
    scope = SomaScope("10001", "default", "private:20002")
    try:
        gen, _ = engine.on_user_input(
            scope, stable_event_id="c1-shadow", source_memory_id="c1-shadow",
            text="今天真的很难过，能安慰我一下吗", intent="emotional_venting",
        )
        snap = engine.snapshot(scope)
        assert snap.mode == "shadow"
        plan = engine.build_expression(
            snap, intent="emotional_venting", available_voice_emotions=("gentle", "happy"),
        )
        assert plan.inject is False and plan.guidance == "" and plan.estimated_tokens == 0
        assert plan.would_inject is True and plan.would_use_voice_hint == "gentle"
        assert plan.would_expression_tendency == "caring"
        assert plan.would_body_summary == "" and plan.would_relation_summary == ""
        assert plan.estimated_candidate_tokens == len(plan.candidate_guidance) * 2 > 0
        assert plan.actual_injected is False and plan.actual_tokens == 0
        assert plan.skip_reason == "shadow"
        assert _factors(plan) and all(tag in EXPRESSION_FACTORS for tag in _factors(plan))
        assert not FORBIDDEN_GUIDANCE.search(plan.candidate_guidance)

        assert engine.on_delivery_committed(
            scope, stable_event_id="c1-shadow", expected_generation=gen,
            delivery_status="partial", intent="emotional_venting", expression_plan=plan,
        )
        record, = engine.get_recent_decisions("10001")
        assert record.mode == "shadow" and record.delivery_result == "partial"
        assert record.would_inject is True and record.injected is False
        assert record.would_expression_tendency == "caring"
        assert record.factors == plan.factors and record.factors
        assert record.actual_injected is False and record.actual_tokens == 0
    finally:
        engine.stop()
