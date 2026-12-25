from dataclasses import replace

from qq_voice_bridge.soma import (
    EMOTIONS, BodyState, ChatMood, MindEngine, MindState, SomaClock, SomaEngine, SomaPolicy, SomaScope,
)


def test_every_emotion_is_reachable(tmp_path):
    model = MindEngine()
    states = [
        MindState(), MindState(valence=60, arousal=50), MindState(valence=80, arousal=95),
        MindState(valence=40, arousal=20), MindState(valence=-60, arousal=15),
        MindState(arousal=80, security=10), MindState(valence=-80, arousal=95),
        MindState(valence=-65, security=10, arousal=45), MindState(arousal=10, curiosity=5),
    ]
    emotions = [model.derive(s) for s in states] + [model.derive(MindState(), tired=95)]
    assert tuple(m.primary_emotion for m in emotions) == EMOTIONS
    assert all(0 <= m.intensity <= 1 for m in emotions)
    assert any(m.secondary_emotion for m in emotions)


def test_inertia_and_body_coupling(tmp_path):
    model = MindEngine()
    s = MindState(80, 85, 15, 20, 20, 90, 100)
    short = model.advance(s, BodyState(), 60)
    long = model.advance(s, BodyState(), 86400)
    for name in ("valence", "arousal", "stability", "curiosity", "security", "social_need", "expression_need"):
        assert abs(getattr(short, name)-getattr(s, name)) < abs(getattr(long, name)-getattr(s, name))
    night = model.advance(s, BodyState(fatigue=95, sleepiness=90, stress=70, comfort=30,
                                       social_energy=10), 86400, activity="睡眠")
    assert night.primary_emotion == "疲倦" and night.valence < long.valence
    assert night.security < long.security and night.social_need < long.social_need
    assert night.expression_need < long.expression_need


def test_venting_and_local_isolation(tmp_path):
    engine = SomaEngine(tmp_path, policy=SomaPolicy(mode="active"), clock=SomaClock(lambda: 1700010000))
    a = SomaScope("account", "p", "private:a")
    b = replace(a, chat_key="private:b")
    group = replace(a, chat_key="group:g", sender_id="a", chat_type="group")
    before = engine.snapshot(b)
    for intent in ("emotional_venting", "comfort_seeking", "seeking_comfort"):
        engine.on_user_input(a, text="我好难过", intent=intent, stable_event_id=intent)
    view = engine.snapshot(a)
    assert view.mind.security > before.mind.security
    assert view.mind.primary_emotion not in ("生气", "委屈")
    assert engine.snapshot(b).mind == engine.snapshot(group).mind == before.mind
    assert engine.snapshot(group).chat_mood is None
    assert MindEngine().decay_local(view.chat_mood, view.now_ts+86400).tension_offset > -.01
    assert engine.store.get_chat(a) != ChatMood()
    engine.stop()
