from dataclasses import replace

from qq_voice_bridge.soma import (
    CATEGORIES, HeartEngine, RelationState, SomaClock, SomaEngine, SomaPolicy, SomaScope,
)


def test_categories_and_guards(tmp_path):
    classify = HeartEngine.classify
    examples = ("你好", "聊聊天", "谢谢", "很有帮助", "你真棒", "好好休息", "对不起",
                "你说错了", "我不喜欢你", "别说了", "再见")
    assert tuple(map(classify, examples)) == CATEGORIES
    for text in ("引用你真笨", "「你真笨」", '"你真笨"', "转发你真笨", "不是骂你",
                 "别误会", "你真笨哈哈", "开玩笑", "doge", "狗头", "我好菜", "我真笨",
                 "这段代码怎么写", "/reset", "+1"):
        assert not classify(text)
    for intent in ("command", "summary", "repeat", "study_tech", "serious_question", "teasing_joke"):
        assert not classify("你真笨", intent)
    for flags in (dict(is_quoted=True), dict(is_forwarded=True), dict(is_bot_text=True),
                  dict(directed_at_bot=False), dict(task_kind="daily_digest")):
        assert not classify("你真笨", **flags)
    assert classify("别人说你真笨") == "normal_chat"


def test_cap_decay_repair(tmp_path):
    model = HeartEngine()
    first = model.apply(RelationState(), "praise", 0)
    for i in range(100):
        assert model.apply(first, "praise", i) == first
    state = first
    for i in range(1, 100):
        state = model.apply(state, "praise", i*130)
    assert state.familiarity == state.daily_gain == model.daily_cap
    assert model.apply(state, "praise", 86401).familiarity > state.familiarity
    hurt = model.apply(state, "negative_feedback", 20000)
    fixed = model.apply(hurt, "apology", 20001)
    assert fixed.hurt < hurt.hurt and fixed.tension < hurt.tension
    late = model.decay(hurt, 1000000)
    assert late.trust == hurt.trust and late.hurt < .001 and late.tension < .001
    assert abs(late.comfort-60) < .001


def test_isolation_and_idempotency(tmp_path):
    engine = SomaEngine(tmp_path, clock=SomaClock(lambda: 1700000000), policy=SomaPolicy(mode="active"))
    s = SomaScope("a", "p", "group:g", "one", "group")
    scopes = [s, replace(s, account_id="b"), replace(s, persona_id="q"), replace(s, sender_id="two"),
              replace(s, chat_key="group:h"), SomaScope("a", "p", "private:one")]
    for scope in scopes:
        assert engine.snapshot(scope).relation is None
        gen, _ = engine.on_user_input(scope, stable_event_id="same", text="你好", intent="greeting")
        assert engine.on_delivery_committed(scope, stable_event_id="same", expected_generation=gen)
        assert not engine.on_delivery_committed(scope, stable_event_id="same", expected_generation=gen)
        r = engine.snapshot(scope).relation
        assert r.interaction_count == 1 and r.target_key == scope.target_key
        assert r.target_label != r.target_key
    assert len(engine.list_relations("a", "p", chat_type="group")) == 3
    assert len(engine.list_relations("a", "p", search="two")) == 1
    assert len(engine.list_relations("a", "p", page=2, page_size=2)) == 2
    assert engine.clear_relations("a", "p", chat_type="group") == 3
    assert engine.snapshot(scopes[-1]).relation
    assert engine.snapshot(scopes[1]).relation
    engine.stop()
