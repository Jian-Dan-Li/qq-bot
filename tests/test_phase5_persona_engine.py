from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from qq_voice_bridge import settings as settings_module
from qq_voice_bridge._llm_budget import BudgetLedger, UsageReport
from qq_voice_bridge._llm_context import ContextBuilder, ContextInput
from qq_voice_bridge._llm_prompts import (
    build_bilingual_ja_system_prompt,
    build_spoken_system_prompt,
    sanitize_spoken_text,
    split_natural_bubbles,
)
from qq_voice_bridge._llm_router import CallContext
from qq_voice_bridge._llm_runtime import LLMRuntime
from qq_voice_bridge._persona_engine import (
    DialogueDecision,
    DialogueDecisionLog,
    DialogueEngine,
    DialogueIntent,
    EmotionStateStore,
    ExpressionHistoryStore,
    MEMORY_GUIDANCE,
    PERSONA_CONSISTENCY_RULES,
    classify_dialogue_intent,
    dialogue_policy_defaults,
    merge_dialogue_policy,
    validate_dialogue_policy,
)
from qq_voice_bridge.agy_client import AgyCliClient
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.models import ChatMessage
from qq_voice_bridge.settings import AccountSettingsStore


# --- 1. Dialogue policy defaults, validation, merge, and settings persistence ---


def test_dialogue_policy_defaults_and_merge() -> None:
    defaults = dialogue_policy_defaults()
    assert defaults == {
        "mode": "natural",
        "conciseness": "balanced",
        "emotion_enabled": True,
        "emotion_intensity": "normal",
        "multi_bubble_preference": "auto",
        "sticker_frequency": "normal",
    }
    assert validate_dialogue_policy({"mode": "raw"}) == {"mode": "raw"}
    merged = merge_dialogue_policy(
        {"mode": "raw", "emotion_enabled": False},
        {"conciseness": "detailed", "sticker_frequency": "high"},
    )
    assert merged["mode"] == "raw"
    assert merged["emotion_enabled"] is False
    assert merged["conciseness"] == "detailed"
    assert merged["sticker_frequency"] == "high"
    assert merged["emotion_intensity"] == "normal"
    assert merge_dialogue_policy(None, {"mode": "natural"})["mode"] == "natural"


@pytest.mark.parametrize(
    "patch",
    [
        None,
        [],
        "natural",
        {"unknown": True},
        {"mode": True},
        {"mode": "invalid"},
        {"conciseness": "verbose"},
        {"emotion_enabled": 1},
        {"emotion_enabled": "true"},
        {"emotion_intensity": "extreme"},
        {"multi_bubble_preference": "many"},
        {"sticker_frequency": "always"},
        {"mode": "raw", "extra": 1},
    ],
)
def test_validate_dialogue_policy_rejects_invalid_values(patch: object) -> None:
    with pytest.raises(ValueError):
        validate_dialogue_policy(patch)


def test_settings_dialogue_policy_roundtrip_and_legacy_compatibility(tmp_path: Path) -> None:
    path = tmp_path / "account_modes.json"
    path.write_text('{"account_modes": {"123": "voice"}}', encoding="utf-8")
    store = AccountSettingsStore(path)
    assert store.get_dialogue_policy() == dialogue_policy_defaults()
    assert store.get_mode("123") == "voice"

    updated = store.set_dialogue_policy({"mode": "raw", "conciseness": "detailed"})
    assert updated["mode"] == "raw" and updated["conciseness"] == "detailed"
    assert updated["emotion_enabled"] is True
    assert store.set_dialogue_policy({"emotion_enabled": False})["mode"] == "raw"
    assert store.get_dialogue_policy()["emotion_enabled"] is False

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["account_modes"] == {"123": "voice"}
    assert payload["dialogue_policy"] == {
        "mode": "raw", "conciseness": "detailed", "emotion_enabled": False,
    }
    reloaded = AccountSettingsStore(path)
    assert reloaded.get_dialogue_policy()["mode"] == "raw"
    assert reloaded.get_dialogue_policy()["conciseness"] == "detailed"
    assert reloaded.get_dialogue_policy()["emotion_enabled"] is False
    assert reloaded.get_mode("123") == "voice"

    # Unrelated settings writes keep the dialogue policy intact.
    reloaded.set_persona("kept persona")
    assert AccountSettingsStore(path).get_dialogue_policy()["mode"] == "raw"


@pytest.mark.parametrize(
    "invalid",
    [
        {"mode": True},
        {"emotion_enabled": 1},
        {"emotion_enabled": "false"},
        {"conciseness": "huge"},
        {"sticker_frequency": "off", "unknown": 1},
        "not-a-policy",
    ],
)
def test_settings_dialogue_policy_rejects_invalid_without_writing(
    tmp_path: Path, invalid: Any,
) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path)
    store.set_dialogue_policy({"mode": "raw"})
    before = path.read_bytes()
    with pytest.raises(ValueError):
        store.set_dialogue_policy(invalid)
    assert path.read_bytes() == before
    assert store.get_dialogue_policy()["mode"] == "raw"


def test_settings_dialogue_policy_reset_and_atomic_failure(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "account_modes.json"
    store = AccountSettingsStore(path)
    store.set_dialogue_policy({"mode": "raw", "sticker_frequency": "off"})
    assert "dialogue_policy" in json.loads(path.read_text(encoding="utf-8"))

    assert store.set_dialogue_policy("reset") == dialogue_policy_defaults()
    assert "dialogue_policy" not in json.loads(path.read_text(encoding="utf-8"))
    assert AccountSettingsStore(path).get_dialogue_policy() == dialogue_policy_defaults()

    store.set_dialogue_policy({"mode": "raw"})
    assert store.set_dialogue_policy(reset=True) == dialogue_policy_defaults()
    store.set_dialogue_policy({"mode": "raw"})
    assert store.reset_dialogue_policy() == dialogue_policy_defaults()
    store.set_dialogue_policy({"mode": "raw"})
    assert store.set_dialogue_policy(None) == dialogue_policy_defaults()
    store.set_dialogue_policy({"mode": "raw"})
    assert store.set_dialogue_policy({}) == dialogue_policy_defaults()
    store.set_dialogue_policy({"mode": "raw"})
    assert store.set_dialogue_policy({"reset": True}) == dialogue_policy_defaults()

    store.set_dialogue_policy({"mode": "raw"})
    saved = path.read_bytes()

    def fail(_payload: dict[str, Any]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store, "_write_atomic", fail)
    with pytest.raises(OSError):
        store.set_dialogue_policy({"conciseness": "concise"})
    assert store.get_dialogue_policy()["mode"] == "raw"
    assert store.get_dialogue_policy()["conciseness"] == "balanced"
    assert path.read_bytes() == saved


def test_settings_corrupt_dialogue_policy_blocks_writes(tmp_path: Path, caplog) -> None:
    path = tmp_path / "account_modes.json"
    raw = json.dumps({
        "account_modes": {"123": "voice"},
        "dialogue_policy": {"mode": "raw", "unknown": True},
    })
    path.write_text(raw, encoding="utf-8")
    store = AccountSettingsStore(path)
    assert "Invalid dialogue policy" in caplog.text
    assert store.get_dialogue_policy() == dialogue_policy_defaults()
    with pytest.raises(OSError):
        store.set_persona("new")
    assert path.read_text(encoding="utf-8") == raw


# --- 2. Zero-extra-LLM 10-intent classifier ---


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("在干嘛呀", "casual_chat"),
        ("你好呀", "greeting"),
        ("今天下班去吃了火锅", "sharing_daily"),
        ("好难过，想哭", "emotional_venting"),
        ("能安慰我一下吗", "seeking_comfort"),
        ("哈哈哈笑死我了", "teasing_joke"),
        ("这个方案有什么风险？", "serious_question"),
        ("Python 报错了怎么调试", "study_tech"),
        ("嗯嗯", "short_ack"),
        ("晚安", "farewell"),
    ],
)
def test_classify_dialogue_intent_covers_ten_intents(message: str, expected: str) -> None:
    result = classify_dialogue_intent(message)
    assert result.intent == expected
    assert result.length_tier in {"very_short", "short", "medium", "detailed"}


def test_classify_dialogue_intent_follow_up_topic_shift_and_length_tiers() -> None:
    history = (
        ChatMessage("user", "Python 这段代码报错了怎么调试"),
        ChatMessage("assistant", "先看报错堆栈。"),
    )
    follow = classify_dialogue_intent("然后呢", history)
    assert follow.is_follow_up is True
    assert follow.intent == "study_tech"
    assert follow.is_serious is True
    assert follow.length_tier == "detailed"

    shifted = classify_dialogue_intent("换个话题，今天去公园散步了", history)
    assert shifted.topic_shift is True
    assert shifted.intent == "sharing_daily"
    assert shifted.is_follow_up is False

    short_ack = classify_dialogue_intent("好的")
    assert short_ack.intent == "short_ack"
    assert short_ack.length_tier == "very_short"

    casual = classify_dialogue_intent("随便聊聊" * 20)
    assert casual.intent == "casual_chat"
    assert casual.length_tier == "medium"
    concise = classify_dialogue_intent("随便聊聊" * 20, conciseness="concise")
    assert concise.length_tier == "short"
    detailed = classify_dialogue_intent("随便聊聊" * 20, conciseness="detailed")
    assert detailed.length_tier == "detailed"

    serious_short = classify_dialogue_intent("为什么", conciseness="concise")
    assert serious_short.intent == "serious_question"
    assert serious_short.is_serious is True
    assert serious_short.length_tier in {"medium", "detailed"}

    group_prefixed = classify_dialogue_intent("[群友#1234]: 你好呀")
    assert group_prefixed.intent == "greeting"


# --- 3. Short-term decaying emotion state ---


def test_emotion_state_isolated_bounded_decays_and_disables() -> None:
    now = [0.0]
    store = EmotionStateStore(clock=lambda: now[0])
    venting = classify_dialogue_intent("好难过，想哭")
    study = classify_dialogue_intent("Python 报错了怎么调试")
    joke = classify_dialogue_intent("哈哈哈笑死我了")
    daily = classify_dialogue_intent("今天去公园散步了")
    surprised = classify_dialogue_intent("哇居然是这样")

    assert store.get("a", "c1") == "calm"
    assert store.update("a", "c1", venting) == "caring"
    assert store.get("a", "c1") == "caring"
    assert store.get("a", "c2") == "calm"
    assert store.get("b", "c1") == "calm"
    assert store.update("a", "c2", study) == "serious"
    assert store.update("a", "c2", joke) == "happy"
    assert store.update("a", "c3", daily) == "curious"
    assert store.update("a", "c4", surprised, message="哇居然是这样") == "surprised"

    # LRU bound: inserting a third key evicts the least recently used entry.
    lru = EmotionStateStore(clock=lambda: now[0], max_entries=2)
    assert lru.update("a", "c1", venting) == "caring"
    assert lru.update("a", "c2", study) == "serious"
    assert lru.get("a", "c1") == "caring"
    assert lru.update("a", "c3", venting) == "caring"
    assert lru.get("a", "c1") == "caring"
    assert lru.get("a", "c2") == "calm"

    # Disabled by policy or raw mode, cleanly returning calm and dropping state.
    assert store.update("a", "c1", venting, enabled=False) == "calm"
    assert store.get("a", "c1") == "calm"
    assert store.update("a", "c1", venting) == "caring"
    assert store.update("a", "c1", venting, mode="raw") == "calm"
    assert store.get("a", "c1") == "calm"

    # Decay back to calm after half-life and expire after TTL.
    assert store.update("a", "c1", venting) == "caring"
    now[0] += 600.0
    assert store.get("a", "c1") == "calm"
    assert store.update("a", "c1", venting) == "caring"
    now[0] += 1800.0
    assert store.get("a", "c1") == "calm"


def test_emotion_state_smooth_transition_and_invalid_limits() -> None:
    store = EmotionStateStore(clock=lambda: 0.0)
    venting = classify_dialogue_intent("好难过，想哭")
    casual = classify_dialogue_intent("在干嘛呀")
    assert store.update("a", "c", venting) == "caring"
    assert store.update("a", "c", venting) == "caring"
    # A single neutral turn decays but keeps a strong recent state instead of snapping abruptly.
    assert store.update("a", "c", casual) == "caring"

    for kwargs in (
        {"max_entries": 0},
        {"max_entries": True},
        {"ttl_sec": 0},
        {"ttl_sec": -1},
        {"ttl_sec": float("nan")},
        {"ttl_sec": float("inf")},
        {"decay_half_life_sec": 0},
        {"decay_half_life_sec": -5},
        {"decay_half_life_sec": float("nan")},
        {"decay_half_life_sec": True},
    ):
        with pytest.raises(ValueError):
            EmotionStateStore(**kwargs)


def test_emotion_guidance_has_hard_boundaries() -> None:
    assert "心理诊断" in PERSONA_CONSISTENCY_RULES
    assert "内疚" in PERSONA_CONSISTENCY_RULES and "占有" in PERSONA_CONSISTENCY_RULES
    intent = classify_dialogue_intent("好难过，想哭")
    decision = DialogueDecision("natural", intent, "caring", "auto", "normal", ())
    guidance = decision.guidance(emotion_intensity="subtle")
    assert "理解" in guidance and "说教" in guidance
    assert "温和关切" in guidance


# --- 4. Repetition & diversity guard + sanitized decision telemetry ---


def test_expression_history_detects_mechanical_repetition_and_ignores_serious_openings() -> None:
    now = [0.0]
    store = ExpressionHistoryStore(clock=lambda: now[0])

    # Repeated opening / template phrase.
    store.record("a", "c", "当然可以，我来帮你看看这个问题。")
    store.record("a", "c", "当然可以，这个也可以一起处理。")
    flags = store.flags("a", "c", "再帮我看看")
    assert "opening" in flags and "template" in flags

    # Trailing rhetorical question.
    store.record("a", "c", "这个方案还行吧，你觉得呢？")
    store.record("a", "c", "那个想法也不错，你觉得呢？")
    assert "ending" in store.flags("a", "c", "还有别的吗")

    # Repeated self-intro maps to template guidance.
    store.record("a", "c", "今天天气不错。我是小星喵，请多关照。")
    store.record("a", "c", "晚上好呀。我是小星喵，多多指教。")
    assert "template" in store.flags("a", "c", "你好")

    # Repeated already-answered question.
    store.record("a", "c", "先下载再运行。", user_message="这个怎么安装？")
    assert "answered_question" in store.flags("a", "c", "这个怎么安装？")
    assert "answered_question" not in store.flags("a", "c", "今天吃什么？")

    # Sticker category repetition.
    store.record("a", "c", "", sticker_category="happy")
    store.record("a", "c", "", sticker_category="happy")
    assert "sticker_category" in store.flags("a", "c", "hi", sticker_categories=("happy",))
    assert "sticker_category" in store.flags("a", "c", "hi")

    # Serious factual repetition suppresses mechanical opening/ending hints.
    serious_store = ExpressionHistoryStore(clock=lambda: now[0])
    serious_store.record("a", "c", "先检查依赖版本，再运行测试。")
    serious_store.record("a", "c", "先检查依赖版本，再查看日志。")
    serious_flags = serious_store.flags("a", "c", "接下来怎么做", serious=True)
    assert "opening" not in serious_flags and "ending" not in serious_flags
    assert "opening" in serious_store.flags("a", "c", "接下来怎么做", serious=False)

    # TTL expiry and bounded ring behavior.
    assert store.flags("a", "c", "hi")
    now[0] += 3600.0
    assert store.flags("a", "c", "hi") == ()

    ring = ExpressionHistoryStore(clock=lambda: now[0])
    for index in range(8):
        ring.record("a", "c", f"开场{index}，内容{index}。")
    # The 9th turn evicts the oldest opening, so repeating it is not a duplicate.
    ring.record("a", "c", "开场0，内容0。")
    ring_flags = ring.flags("a", "c", "继续")
    assert "opening" not in ring_flags
    assert len(ring._entries[("a", "c")][1][0]) <= 8
    assert len(ring._entries[("a", "c")][1][1]) <= 4


def test_dialogue_decision_guidance_and_telemetry_log() -> None:
    intent = classify_dialogue_intent("Python 这段代码报错了怎么调试")
    decision = DialogueDecision(
        "natural", intent, "serious", "single", "low", ("opening", "template", "unknown"),
    )
    guidance = decision.guidance(emotion_intensity="expressive")
    assert "准确、完整" in guidance
    assert "换一种自然开头" in guidance
    assert "省去反复出现的套话" in guidance
    assert "组织成一条连贯消息" in guidance
    assert "只在明显增色时附表情标记" in guidance
    assert "unknown" not in guidance

    raw = replace(decision, mode="raw")
    assert raw.guidance() == ""
    assert decision.guidance()  # default intensity still works

    log = DialogueDecisionLog(clock=lambda: 123.0)
    for _ in range(70):
        log.record(
            decision, chat_type="private", memory_injected=True,
        )
    entries = log.snapshot()
    assert len(entries) == 60 and len(log) == 60
    entry = entries[-1]
    assert set(entry) == {
        "timestamp", "chat_type", "mode", "intent", "emotion", "length_tier",
        "memory_mode", "bubble_plan", "sticker_gate", "anti_repeat_flags",
    }
    assert entry["timestamp"] == 123.0
    assert entry["chat_type"] == "private"
    assert entry["mode"] == "natural"
    assert entry["intent"] == "study_tech"
    assert entry["emotion"] == "serious"
    assert entry["length_tier"] == "medium"
    assert entry["memory_mode"] == "injected"
    assert entry["bubble_plan"] == "single"
    assert entry["sticker_gate"] == "low"
    assert entry["anti_repeat_flags"] == ("opening", "template")
    assert all(isinstance(value, (str, float, tuple)) for value in entry.values())

    # Unknown/invalid metadata is sanitized to safe enum fallbacks, never raw text.
    bad = DialogueDecision("raw", intent, "furious", "weird", "loud", ("secret raw text",))
    log.record(bad, chat_type="channel-secret", memory_injected=False)
    sanitized = log.snapshot()[-1]
    assert sanitized["chat_type"] == "unknown"
    assert sanitized["emotion"] == "calm"
    assert sanitized["bubble_plan"] == "auto"
    assert sanitized["sticker_gate"] == "off"
    assert sanitized["anti_repeat_flags"] == ()
    assert "secret" not in json.dumps(sanitized, ensure_ascii=False)


def test_dialogue_engine_plan_and_record_reply() -> None:
    engine = DialogueEngine(clock=lambda: 0.0, wall_clock=lambda: 1.0)
    intent = classify_dialogue_intent("好难过，想哭")
    decision = engine.plan(
        account_id="a", chat_key="private:1", message="好难过，想哭",
        policy={"conciseness": "concise"}, chat_type="private", memory_injected=True,
    )
    assert decision.intent == intent
    assert decision.emotion == "caring"
    assert decision.mode == "natural"
    assert engine.emotion_store.get("a", "private:1") == "caring"
    assert engine.decision_log.snapshot()[-1]["memory_mode"] == "injected"

    engine.record_reply("a", "private:1", "当然可以，我来陪你聊聊。", user_message="好难过")
    engine.record_reply("a", "private:1", "当然可以，我在这里听你说。", user_message="好难过")
    flags = engine.expression_store.flags("a", "private:1", "还在吗")
    assert "opening" in flags and "template" in flags

    raw = engine.plan(
        account_id="a", chat_key="private:1", message="好难过，想哭",
        policy={"mode": "raw"}, record=False,
    )
    assert raw.guidance() == ""
    assert engine.emotion_store.get("a", "private:1") == "calm"


# --- 5. Modular cache-friendly persona prompting, context, and output sanitizers ---


def test_prompt_builders_keep_existing_output_and_insert_anchor() -> None:
    plain = build_spoken_system_prompt(100, "人格")
    assert plain.startswith("人格\n\n【回复要求】")
    assert PERSONA_CONSISTENCY_RULES not in plain
    anchored = build_spoken_system_prompt(100, "人格", persona_anchor=PERSONA_CONSISTENCY_RULES)
    assert anchored.startswith(f"人格\n\n{PERSONA_CONSISTENCY_RULES}\n\n【回复要求】")

    bilingual = build_bilingual_ja_system_prompt(100, "人格")
    assert bilingual.startswith("人格\n\n【双语回复要求】")
    anchored_bi = build_bilingual_ja_system_prompt(
        100, "人格", voice_emotions=["normal", "soft"], persona_anchor=PERSONA_CONSISTENCY_RULES,
    )
    assert anchored_bi.startswith(f"人格\n\n{PERSONA_CONSISTENCY_RULES}\n\n【双语回复要求】")


def test_context_builder_injects_dynamic_guidance_and_memory_hint_conditionally() -> None:
    builder = ContextBuilder()
    baseline = builder.build(ContextInput("当前问题", "稳定人格", "规则"), max_chars=2000)
    assert baseline.stable_prefix == "稳定人格\n\n规则"
    assert baseline.dynamic_input == "当前问题"
    assert baseline.dialogue_guidance == ""

    guided = builder.build(
        ContextInput("当前问题", "稳定人格", "规则", dialogue_guidance="简短回应。"),
        max_chars=2000,
    )
    assert guided.stable_prefix == f"稳定人格\n\n{PERSONA_CONSISTENCY_RULES}\n\n规则"
    assert "【本轮表达指引】" in guided.dynamic_input
    assert "简短回应。" in guided.dynamic_input
    assert MEMORY_GUIDANCE not in guided.dynamic_input
    assert guided.dialogue_guidance == "简短回应。"
    assert guided.dynamic_input.endswith("当前问题")

    with_memory = builder.build(
        ContextInput(
            "今天想喝点什么", "稳定人格", "规则",
            dialogue_guidance="简短回应。",
            memory_items=({"id": 1, "revision": 1, "content": "用户喜欢喝拿铁咖啡"},),
        ),
        max_chars=2000,
    )
    assert with_memory.memory_count == 1
    assert MEMORY_GUIDANCE in with_memory.dynamic_input
    assert "拿铁咖啡" in with_memory.leading_context
    assert MEMORY_GUIDANCE not in with_memory.stable_prefix

    # Without dialogue guidance the existing prompt output stays byte-for-byte compatible.
    no_guidance_with_memory = builder.build(
        ContextInput(
            "今天想喝点什么", "稳定人格", "规则",
            memory_items=({"id": 1, "revision": 1, "content": "用户喜欢喝拿铁咖啡"},),
        ),
        max_chars=2000,
    )
    assert no_guidance_with_memory.dynamic_input == "今天想喝点什么"
    assert MEMORY_GUIDANCE not in no_guidance_with_memory.dynamic_input


def test_sanitize_spoken_text_casual_and_preserve_structure_modes() -> None:
    assert sanitize_spoken_text("（叹气）**你好**呀\n```py\nprint(1)\n```", 100) == "你好呀"
    structured = (
        "步骤如下：\n"
        "1. 先安装依赖 `pip install numpy`\n"
        "```python\n"
        "for i in range(3):\n"
        "    print(i)\n"
        "```\n"
        "公式 x_i^2 与 f(x) 都要保留，a*b 也不能删。"
    )
    cleaned = sanitize_spoken_text(structured, 120, preserve_structure=True)
    assert "\n" in cleaned
    assert "1. 先安装依赖 pip install numpy" in cleaned
    assert "for i in range(3):" in cleaned
    assert "    print(i)" in cleaned
    assert "x_i^2" in cleaned and "f(x)" in cleaned and "a*b" in cleaned
    assert "（叹气）" not in sanitize_spoken_text("（叹气）(x+1)", 100, preserve_structure=True)
    assert "(x+1)" in sanitize_spoken_text("（叹气）(x+1)", 100, preserve_structure=True)
    assert sanitize_spoken_text("", 100, preserve_structure=True) == ""

    truncated = sanitize_spoken_text("第一行内容。\n" + "第二行很长。" * 100, 20, preserve_structure=True)
    assert len(truncated) <= 220
    assert truncated.endswith("…")


def test_split_natural_bubbles_preference_and_structure_guards() -> None:
    natural = "哈哈你这也太离谱了吧！刚吃完饭就喊饿，胃口真好呀。那今晚打算点什么宵夜？"
    assert len(split_natural_bubbles(natural, max_parts=3)) == 3
    assert split_natural_bubbles(natural, preference="single") == [natural]
    assert split_natural_bubbles(natural, preserve_structure=True) == [natural]
    assert split_natural_bubbles("第一句挺不错的。第二句也挺好的。", preference="conversational") == [
        "第一句挺不错的。", "第二句也挺好的。",
    ]
    assert split_natural_bubbles(natural, preference="unknown") == split_natural_bubbles(natural)

    code_msg = "看这段代码：\n```python\nprint(1)\n```\n先跑一下试试吧！"
    assert split_natural_bubbles(code_msg) == [code_msg]
    latex_msg = "这个公式 $E=mc^2$ 很重要。你记住了吗？我们明天再复习一遍吧！"
    assert split_natural_bubbles(latex_msg) == [latex_msg]
    formula_msg = "注意 x_i^2 的含义很重要。你记住了吗？我们明天再复习一遍吧！"
    assert split_natural_bubbles(formula_msg) == [formula_msg]
    url_msg = "我刚查了一下文档，这里写得很清楚。详情看 https://example.com/a/b 吧！"
    assert split_natural_bubbles(url_msg) == [url_msg]
    list_msg = "今天安排如下：\n1. 先写完代码并跑一遍全量单测。\n2. 晚上记得早点休息别熬夜。"
    assert split_natural_bubbles(list_msg) == [list_msg]


# --- 6. Runtime and AGY wiring ---


class _FakeCloud:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def complete_with_meta(self, system: str, prompt: str, **kwargs: Any):
        self.calls.append((system, prompt, kwargs))
        return self.reply, UsageReport(10, 5, source="actual")

    async def close(self) -> None:
        return None


def _runtime_fixture(tmp_path: Path, reply: str):
    config = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "settings.json",
        memory_file=tmp_path / "memory.json",
        long_memory_file=tmp_path / "long.db",
        llm_budget_file=tmp_path / "budget.db",
        max_reply_chars=120,
    )
    settings = AccountSettingsStore(config.settings_file)
    ledger = BudgetLedger(config.llm_budget_file)
    cloud = _FakeCloud(reply)
    runtime = LLMRuntime(config, settings, ledger=ledger, cloud_factory=lambda _: cloud)
    return runtime, settings, ledger, cloud


@pytest.mark.asyncio
async def test_runtime_injects_stable_anchor_and_dynamic_guidance_with_cache_stability(
    tmp_path: Path,
) -> None:
    runtime, settings, ledger, cloud = _runtime_fixture(tmp_path, "嗯嗯，我在听呢。")
    try:
        call_ctx = CallContext(
            account_id="10001", chat_type="private", chat_target="20001",
            sender_id="20001", purpose="chat",
        )
        context = ContextInput(
            "好难过，想哭", "稳定人格", "规则",
            account_id="10001", chat_key="private:20001",
        )
        result = await runtime.generate_conversation(call_ctx, context)
        assert result.text == "嗯嗯，我在听呢。"
        system, prompt, _ = cloud.calls[-1]
        assert system.startswith("稳定人格\n\n")
        assert PERSONA_CONSISTENCY_RULES in system
        assert "先理解对方明确说出的感受" in prompt
        assert "温和关切" in prompt
        assert PERSONA_CONSISTENCY_RULES not in prompt
        assert runtime.dialogue_engine.emotion_store.get("10001", "private:20001") == "caring"
        entry = runtime.dialogue_engine.decision_log.snapshot()[-1]
        assert entry["intent"] == "emotional_venting"
        assert entry["emotion"] == "caring"
        assert entry["memory_mode"] == "none"

        # Second turn reuses the same stable prefix even though dynamic guidance changes.
        await runtime.generate_conversation(
            call_ctx, replace(context, prompt="Python 这段代码报错了怎么调试"),
        )
        system2, prompt2, _ = cloud.calls[-1]
        assert system2 == system
        assert "准确、完整" in prompt2
        assert runtime.dialogue_engine.decision_log.snapshot()[-1]["intent"] == "study_tech"
    finally:
        await runtime.close()
        ledger.close()


@pytest.mark.asyncio
async def test_runtime_raw_mode_preserves_legacy_prompt_and_memory_hint_gating(
    tmp_path: Path,
) -> None:
    runtime, settings, ledger, cloud = _runtime_fixture(tmp_path, "好的。")
    try:
        call_ctx = CallContext(
            account_id="10001", chat_type="private", chat_target="20001",
            sender_id="20001", purpose="chat",
        )
        memory_items = ({"id": 1, "revision": 1, "content": "用户喜欢喝拿铁咖啡"},)
        context = ContextInput(
            "今天想喝点什么", "稳定人格", "规则",
            account_id="10001", chat_key="private:20001",
            memory_items=memory_items,
        )
        await runtime.generate_conversation(call_ctx, context)
        system, prompt, _ = cloud.calls[-1]
        assert PERSONA_CONSISTENCY_RULES in system
        assert MEMORY_GUIDANCE in prompt
        assert runtime.dialogue_engine.decision_log.snapshot()[-1]["memory_mode"] == "injected"

        settings.set_dialogue_policy({"mode": "raw"})
        await runtime.generate_conversation(call_ctx, context)
        raw_system, raw_prompt, _ = cloud.calls[-1]
        assert PERSONA_CONSISTENCY_RULES not in raw_system
        assert "【本轮表达指引】" not in raw_prompt
        assert MEMORY_GUIDANCE not in raw_prompt
        assert runtime.dialogue_engine.emotion_store.get("10001", "private:20001") == "calm"
        assert runtime.dialogue_engine.decision_log.snapshot()[-1]["mode"] == "raw"
    finally:
        await runtime.close()
        ledger.close()


@pytest.mark.asyncio
async def test_runtime_anti_repeat_hints_and_structured_technical_sanitization(
    tmp_path: Path,
) -> None:
    technical = (
        "步骤如下：\n"
        "1. 先检查依赖版本\n"
        "```python\n"
        "for i in range(3):\n"
        "    print(i)\n"
        "```\n"
        "公式 x_i^2 与 f(x) 保持原样。"
    )
    runtime, _settings, ledger, cloud = _runtime_fixture(tmp_path, technical)
    try:
        call_ctx = CallContext(
            account_id="10001", chat_type="private", chat_target="20001",
            sender_id="20001", purpose="chat",
        )
        runtime.dialogue_engine.record_reply(
            "10001", "private:20001", "我觉得这样安排挺好的，先吃饭吧。", user_message="随便聊聊",
        )
        runtime.dialogue_engine.record_reply(
            "10001", "private:20001", "我觉得这样安排挺好的，再看电影吧。", user_message="随便聊聊",
        )
        casual_context = ContextInput(
            "随便聊聊吧", "稳定人格", "规则",
            account_id="10001", chat_key="private:20001",
        )
        await runtime.generate_conversation(call_ctx, casual_context)
        _, casual_prompt, _ = cloud.calls[-1]
        assert "换一种自然开头" in casual_prompt

        context = ContextInput(
            "Python 这段代码报错了怎么调试", "稳定人格", "规则",
            account_id="10001", chat_key="private:20001",
        )
        result = await runtime.generate_conversation(call_ctx, context)
        _, prompt, _ = cloud.calls[-1]
        # Serious technical answers suppress mechanical opening hints but keep factual structure.
        assert "换一种自然开头" not in prompt
        assert "\n" in result.text
        assert "for i in range(3):" in result.text
        assert "    print(i)" in result.text
        assert "x_i^2" in result.text and "f(x)" in result.text
        assert runtime.dialogue_engine.expression_store.flags(
            "10001", "private:20001", "还在吗",
        )
    finally:
        await runtime.close()
        ledger.close()


@pytest.mark.asyncio
async def test_agy_direct_methods_apply_policy_anchor_guidance_and_structured_output(
    tmp_path: Path, monkeypatch,
) -> None:
    config = BridgeConfig(agy_bin_path="fake", max_reply_chars=120)
    settings = AccountSettingsStore(tmp_path / "settings.json")
    client = AgyCliClient(config, settings=settings)
    captured: dict[str, Any] = {}

    async def fake_turn(**kwargs: Any) -> str:
        captured.clear()
        captured.update(kwargs)
        return (
            "步骤如下：\n"
            "```python\n"
            "for i in range(3):\n"
            "    print(i)\n"
            "```\n"
            "公式 x_i^2 保留。"
        )

    monkeypatch.setattr(client, "_execute_session_turn", fake_turn)
    reply, sticker = await client.generate_reply_with_sticker(
        "Python 这段代码报错了怎么调试", account_id="10001", chat_key="private:20001",
        long_memory_block="【长期记忆】用户喜欢火锅",
    )
    assert sticker is None
    assert PERSONA_CONSISTENCY_RULES in captured["system_prompt"]
    assert "准确、完整" in captured["dialogue_guidance"]
    assert "\n" in reply and "    print(i)" in reply and "x_i^2" in reply
    assert client.dialogue_engine.decision_log.snapshot()[-1]["memory_mode"] == "injected"
    assert len(client.dialogue_engine.expression_store._entries[("10001", "private:20001")][1][0]) == 1
    client.dialogue_engine.record_reply(
        "10001", "private:20001", "步骤如下，先看日志。", user_message="继续",
    )
    client.dialogue_engine.record_reply(
        "10001", "private:20001", "步骤如下，再看堆栈。", user_message="继续",
    )
    assert "opening" in client.dialogue_engine.expression_store.flags(
        "10001", "private:20001", "还在吗",
    )

    # The composed turn prompt keeps guidance in the per-turn block and memory hint only with memory.
    prompt = client._compose_turn_prompt(
        is_fresh_session=True, system_prompt="SYS", user_prompt="HI",
        history=(), long_memory_block="MEM", staged_images=(),
        dialogue_guidance="GUIDE",
    )
    assert "【本轮表达指引】\nGUIDE" in prompt
    assert MEMORY_GUIDANCE in prompt
    assert "【对方最新消息】\nHI" in prompt
    no_memory = client._compose_turn_prompt(
        is_fresh_session=False, system_prompt="SYS", user_prompt="HI",
        history=(), long_memory_block="", staged_images=(),
        dialogue_guidance="GUIDE",
    )
    assert "【本轮回复格式提醒】\nSYS" in no_memory
    assert MEMORY_GUIDANCE not in no_memory

    # Raw policy removes both anchor and dynamic guidance.
    settings.set_dialogue_policy({"mode": "raw"})
    captured.clear()

    async def fake_raw_turn(**kwargs: Any) -> str:
        captured.clear()
        captured.update(kwargs)
        return "好的。"

    monkeypatch.setattr(client, "_execute_session_turn", fake_raw_turn)
    reply_raw, _ = await client.generate_reply_with_sticker(
        "你好", account_id="10001", chat_key="private:20001",
    )
    assert reply_raw == "好的。"
    assert PERSONA_CONSISTENCY_RULES not in captured["system_prompt"]
    assert captured["dialogue_guidance"] == ""
    assert client.dialogue_engine.decision_log.snapshot()[-1]["mode"] == "raw"
