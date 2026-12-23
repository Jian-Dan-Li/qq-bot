from __future__ import annotations

import pytest

from qq_voice_bridge._memory_intelligence import (
    analyze_utterance,
    expand_query_terms,
    is_follow_up_query,
    memory_query_slots,
    should_recall_memory,
)
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.handlers import MessageHandler
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.models import CommandTask, SessionState


SCOPE = ("a", "private:u")
SESSION = SessionState(
    connected=True,
    authorized=True,
    account_id="10001",
    nickname="TestBot",
    connection_id="c1",
)


def save(store: LongTermMemoryStore, text: str, **extras):
    assertion = analyze_utterance(text, speaker_id="u")
    assert assertion is not None
    return store.add_fact(
        *SCOPE,
        assertion.content,
        kind=assertion.kind,
        slot=assertion.slot,
        polarity=assertion.polarity,
        subject_id=assertion.subject_id,
        is_correction=assertion.is_correction,
        **extras,
    )


def _group_event(user_id: int, message_id: str, segments: list[dict]) -> dict:
    return {
        "post_type": "message",
        "message_type": "group",
        "self_id": 10001,
        "group_id": 88888,
        "user_id": user_id,
        "message_id": message_id,
        "message": segments,
    }


def _text(value: str) -> dict:
    return {"type": "text", "data": {"text": value}}


def _at(qq: str, name: str = "") -> dict:
    data = {"qq": qq}
    if name:
        data["name"] = name
    return {"type": "at", "data": data}


def test_colloquial_memory_synonyms_and_location_slots(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")

    cat = save(store, "我喜欢猫")
    assert store.recall_facts(*SCOPE, "喵咪") == [cat]
    assert store.recall_facts(*SCOPE, "小猫") == [cat]

    assert {"住在", "居住地", "住址", "落户"} <= expand_query_terms({"定居"})
    assert {"住在", "居住地", "住址", "定居"} <= expand_query_terms({"落户"})
    assert memory_query_slots("我定居成都了") == ("location",)
    assert memory_query_slots("已经落户上海") == ("location",)
    home = save(store, "我住在杭州")
    assert store.recall_facts(*SCOPE, "你现在定居在哪") == [home]
    assert store.recall_facts(*SCOPE, "落户到哪了") == [home]

    music = save(store, "我喜欢听歌")
    for query in ("放点歌", "放歌", "听什么歌", "歌单"):
        assert music.id in {fact.id for fact in store.recall_facts(*SCOPE, query)}, query

    sleep = save(store, "我喜欢早睡")
    for query in ("作息", "睡眠"):
        assert sleep.id in {fact.id for fact in store.recall_facts(*SCOPE, query)}, query


def test_coffee_synonyms_stay_distinct_from_generic_drinks(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    coffee = save(store, "我喜欢喝咖啡")
    tea = save(store, "我喜欢喝奶茶")

    assert store.recall_facts(*SCOPE, "早咖") == [coffee]
    assert store.recall_facts(*SCOPE, "提神饮品") == [coffee]
    assert store.recall_facts(*SCOPE, "咖啡") == [coffee]
    assert store.recall_facts(*SCOPE, "奶茶") == [tea]
    assert store.recall_facts(*SCOPE, "饮品") == [tea]


def test_generic_connectors_do_not_trigger_false_recall(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    commute = store.add_fact(
        *SCOPE, "我通勤路上爱听轻音乐", kind="preference", slot="hobby", subject_id="u",
    )

    for query in ("路上", "刚才", "今天", "外面", "今天外面", "刚才路上"):
        assert not should_recall_memory(query), query
    assert not store.recall_facts(*SCOPE, "刚才路上有点堵车")
    assert not store.recall_facts(*SCOPE, "刚才路上有点堵车", apply_topic_gate=True)

    for query in ("通勤路上听什么", "地铁上听歌", "轻音乐"):
        assert commute.id in {fact.id for fact in store.recall_facts(*SCOPE, query)}, query


def test_follow_up_ellipsis_and_topic_shift_gating(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    latte = save(store, "我喜欢喝拿铁")
    context = "我刚才说我平时喜欢喝拿铁"

    for query in (
        "然后呢", "后来呢", "那个呢", "那次呢",
        "具体说说", "接着说", "为什么呢", "后来怎么样",
    ):
        assert is_follow_up_query(query), query
        assert should_recall_memory(query, recent_context=context), query
        assert not should_recall_memory(query), query
        assert not should_recall_memory(query, recent_context="哈哈哈"), query

    assert store.recall_facts(
        *SCOPE, "然后呢", recent_context=context, apply_topic_gate=True,
    ) == [latte]
    assert store.recall_facts(
        *SCOPE, "具体说说", recent_context="我喜欢喝拿铁", apply_topic_gate=True,
    ) == [latte]

    for query in ("换个话题吧", "对了", "然后呢", "今天外面"):
        assert not should_recall_memory(
            query, recent_context=context, topic_shift=True,
        ), query
    assert should_recall_memory("拿铁", recent_context=context, topic_shift=True)
    assert store.recall_facts(
        *SCOPE, "换个话题吧", recent_context=context,
        apply_topic_gate=True, topic_shift=True,
    ) == []
    assert store.recall_facts(
        *SCOPE, "拿铁", recent_context=context,
        apply_topic_gate=True, topic_shift=True,
    ) == [latte]


@pytest.mark.asyncio
async def test_member_to_member_at_does_not_hijack_keyword_or_chime():
    queued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        queued.append(task)
        return True

    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
        natural_chat_enabled=True,
        group_cooldown_sec=0.0,
        group_other_cooldown_sec=0.0,
        group_chime_enabled=True,
        group_chime_cooldown_sec=0.0,
        group_chime_prob=1.0,
        group_chime_min_msgs=3,
        bot_trigger_keywords=frozenset({"小星喵"}),
    )
    handler = MessageHandler(cfg, enqueue, random_fn=lambda: 0.0, clock_fn=lambda: 100.0)

    assert not await handler.handle_event(
        _group_event(30003, "m1", [_text("今晚吃什么")]), SESSION,
    )
    assert not await handler.handle_event(
        _group_event(40004, "m2", [_text("火锅还是烧烤")]), SESSION,
    )
    assert handler._group_msgs_since_reply["88888"] == 2

    # Targeted member-to-member @ with an incidental keyword: no keyword trigger, no chime.
    assert not await handler.handle_event(
        _group_event(30003, "m3", [
            _at("40004", "小红"),
            _text(" 小星喵你觉得火锅怎么样"),
        ]),
        SESSION,
    )
    assert queued == []
    assert handler._group_msgs_since_reply["88888"] == 2
    ambient = list(handler._group_ambient["88888"])
    assert any(
        line.startswith("[群友#0003]:")
        and "@群友#0004" in line
        and "小星喵你觉得火锅怎么样" in line
        for line in ambient
    )
    assert all("小红" not in line for line in ambient)
    assert any("小星喵你觉得火锅怎么样" in item[3] for item in handler._group_summary_log["88888"])

    # A normal ambient message reaches min_msgs and chimes in as usual.
    assert await handler.handle_event(
        _group_event(50005, "m4", [_text("那就火锅吧")]), SESSION,
    )
    assert len(queued) == 1 and queued[0].is_chime_in is True

    # @bot + @other still addresses the bot directly.
    assert await handler.handle_event(
        _group_event(30003, "m5", [
            _at("10001"),
            _at("40004", "小红"),
            _text(" 小星喵帮我们评评理"),
        ]),
        SESSION,
    )
    assert len(queued) == 2
    assert queued[1].is_chime_in is False and queued[1].command == "chat"

    # Reply-to-bot + @other still addresses the bot directly.
    handler.record_bot_message_id(
        "bot-1", "你好", account_id="10001", chat_type="group", target_id="88888",
    )
    assert await handler.handle_event(
        _group_event(30003, "m6", [
            {"type": "reply", "data": {"id": "bot-1"}},
            _at("40004", "小红"),
            _text(" 你也来说说"),
        ]),
        SESSION,
    )
    assert len(queued) == 3
    assert queued[2].is_chime_in is False


@pytest.mark.asyncio
async def test_multi_speaker_ambient_and_quoted_speaker_isolation():
    queued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        queued.append(task)
        return True

    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
        natural_chat_enabled=True,
        group_cooldown_sec=0.0,
        group_other_cooldown_sec=0.0,
        group_chime_enabled=True,
        group_chime_cooldown_sec=0.0,
        group_chime_prob=1.0,
        group_chime_min_msgs=3,
    )
    handler = MessageHandler(cfg, enqueue, random_fn=lambda: 0.0, clock_fn=lambda: 200.0)

    assert not await handler.handle_event(
        _group_event(30003, "a1", [_text("我喜欢喝咖啡")]), SESSION,
    )
    assert not await handler.handle_event(
        _group_event(40004, "a2", [_text("我不喝咖啡")]), SESSION,
    )
    assert not await handler.handle_event(
        _group_event(50005, "a3", [_at("40004", "小红"), _text("你今晚来吗")]), SESSION,
    )
    assert queued == []
    assert handler._group_msgs_since_reply["88888"] == 2
    lines = list(handler._group_ambient["88888"])
    assert lines[0] == "[群友#0003]: 我喜欢喝咖啡"
    assert lines[1] == "[群友#0004]: 我不喝咖啡"
    assert lines[2] == "[群友#0005]: @群友#0004 你今晚来吗"

    assert await handler.handle_event(
        _group_event(30003, "a4", [_text("我也想去")]), SESSION,
    )
    assert len(queued) == 1 and queued[0].is_chime_in is True
    assert queued[0].ambient_context[:3] == tuple(lines)
    assert queued[0].ambient_context[-1].startswith("[群友#0003]:")
    assert "我也想去" in queued[0].ambient_context[-1]

    # Speaker B quotes speaker A's cached message: the quote must stay attributed to A.
    assert await handler.handle_event(
        _group_event(40004, "q1", [
            {"type": "reply", "data": {"id": "a1"}},
            _at("10001"),
            _text(" 你觉得他说的对吗"),
        ]),
        SESSION,
    )
    assert len(queued) == 2
    quoted = queued[1].quoted_context
    assert quoted.startswith("（[群友#0004] 引用了 群友#0003")
    assert "我喜欢喝咖啡" in quoted
