from __future__ import annotations

import pytest

from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.handlers import (
    MessageHandler,
    detect_voice_intent,
    extract_text_and_mentions,
    parse_command,
)
from qq_voice_bridge.models import CommandTask, SessionState


def _session(account_id: str = "10001", conn_id: str = "c1", authorized: bool = True) -> SessionState:
    return SessionState(
        connected=True,
        authorized=authorized,
        account_id=account_id,
        nickname="TestBot",
        connection_id=conn_id,
        reason="ok",
    )


def test_extract_text_ignores_non_text_segments() -> None:
    text, mentions = extract_text_and_mentions(
        [
            {"type": "at", "data": {"qq": "10001"}},
            {"type": "image", "data": {"file": "a.png"}},
            {"type": "text", "data": {"text": " 今天晚上吃啥呀 "}},
        ]
    )
    assert text == "今天晚上吃啥呀"
    assert mentions == {"10001"}


def test_parse_commands_and_natural_chat() -> None:
    assert parse_command("/ping") == ("ping", "")
    assert parse_command("/say 你好") == ("say", "你好")
    assert parse_command("/ask 用两句话介绍熊猫") == ("ask", "用两句话介绍熊猫")
    assert parse_command("/clear") == ("clear", "")
    assert parse_command("清空记忆") == ("clear", "")
    assert parse_command("你好呀，今天心情怎么样", natural_chat=True) == ("chat", "你好呀，今天心情怎么样")
    assert parse_command("你好呀", natural_chat=False) is None


def test_detect_voice_intent() -> None:
    assert detect_voice_intent("用语音跟我说声晚安") is True
    assert detect_voice_intent("发条语音听听你的声音") is True
    assert detect_voice_intent("别发语音，我现在开会呢") is False
    assert detect_voice_intent("不要语音，直接打字") is False
    assert detect_voice_intent("今天天气真不错") is False


@pytest.mark.asyncio
async def test_handler_natural_private_group_allowlist_self_filter_and_dedup() -> None:
    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
        natural_chat_enabled=True,
        group_cooldown_sec=0.0,
    )
    queued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        queued.append(task)
        return True

    handler = MessageHandler(cfg, enqueue)
    session = _session()

    # Unauthorized friend is ignored
    assert not await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "private",
            "self_id": 10001,
            "user_id": 99999,
            "message_id": 1,
            "message": [{"type": "text", "data": {"text": "你好呀"}}],
        },
        session,
    )

    # Self message is ignored
    assert not await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "private",
            "self_id": 10001,
            "user_id": 10001,
            "message_id": 2,
            "message": [{"type": "text", "data": {"text": "你好呀"}}],
        },
        session,
    )

    # Allowed friend natural chat accepted without slash command; duplicate skipped across reconnect
    event = {
        "post_type": "message",
        "message_type": "private",
        "self_id": 10001,
        "user_id": 20002,
        "message_id": 42,
        "message": [{"type": "text", "data": {"text": "用语音跟我打个招呼吧"}}],
    }
    assert await handler.handle_event(event, session)
    assert not await handler.handle_event(event, _session(conn_id="c2"))
    assert len(queued) == 1
    assert queued[0].command == "chat"
    assert queued[0].wants_voice is True

    # Group without @bot is ignored
    assert not await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 30003,
            "message_id": 100,
            "message": [{"type": "text", "data": {"text": "大家好"}}],
        },
        session,
    )

    # Group with @bot + natural message accepted with sender nickname
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 30003,
            "sender": {"card": "小明"},
            "message_id": 101,
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 晚上吃什么好？"}},
            ],
        },
        session,
    )
    assert len(queued) == 2
    assert queued[1].chat_type == "group"
    assert queued[1].command == "chat"
    assert queued[1].sender_name == "小明"
    assert queued[1].argument == "晚上吃什么好？"


@pytest.mark.asyncio
async def test_group_other_cooldown_and_owner_only_clear() -> None:
    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
        natural_chat_enabled=True,
        group_cooldown_sec=0.0,
        group_other_cooldown_sec=25.0,
    )
    queued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        queued.append(task)
        return True

    handler = MessageHandler(cfg, enqueue)
    session = _session()

    # Non-VIP member 1 accepted
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 30003,
            "message_id": 201,
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 哈基米你好"}},
            ],
        },
        session,
    )

    # Another non-VIP member within 25s is throttled
    assert not await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 40004,
            "message_id": 202,
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 我也要聊"}},
            ],
        },
        session,
    )

    # Non-VIP cannot clear group memory
    assert not await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 30003,
            "message_id": 203,
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 清空记忆"}},
            ],
        },
        session,
    )

    # VIP (owner in allowed_private_qq) bypasses the 25s other-member cooldown and can clear memory
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 20002,
            "message_id": 204,
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 清空记忆"}},
            ],
        },
        session,
    )
    assert len(queued) == 2
    assert queued[1].command == "clear"


@pytest.mark.asyncio
async def test_group_ambient_chime_in_and_keyword_trigger() -> None:
    now = [1000.0]
    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
        natural_chat_enabled=True,
        group_cooldown_sec=0.0,
        group_other_cooldown_sec=25.0,
        group_chime_enabled=True,
        group_chime_cooldown_sec=300.0,
        group_chime_prob=0.5,
        group_chime_min_msgs=3,
        bot_trigger_keywords=frozenset({"哈基米"}),
    )
    queued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        queued.append(task)
        return True

    handler = MessageHandler(
        cfg,
        enqueue,
        random_fn=lambda: 0.1,  # always hits 0.5 prob once min_msgs + cooldown pass
        clock_fn=lambda: now[0],
    )
    session = _session()

    def _grp(msg_id: int, uid: int, name: str, text: str) -> dict[str, object]:
        return {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": uid,
            "sender": {"card": name},
            "message_id": msg_id,
            "message": [{"type": "text", "data": {"text": text}}],
        }

    # First 2 ambient messages: below min_msgs=3 -> buffered silently
    assert not await handler.handle_event(_grp(301, 30003, "小明", "今天晚上去吃烧烤吗"), session)
    assert not await handler.handle_event(_grp(302, 40004, "小红", "我想吃火锅或者串串"), session)
    assert len(queued) == 0

    # 3rd ambient message hits min_msgs + prob -> triggers chime-in with full ambient context
    assert await handler.handle_event(_grp(303, 50005, "阿强", "那不如去楼下新开那家火锅"), session)
    assert len(queued) == 1
    assert queued[0].is_chime_in is True
    assert len(queued[0].ambient_context) == 3
    assert "[群友#0003]: 今天晚上去吃烧烤吗" in queued[0].ambient_context[0]
    assert "小明" not in queued[0].ambient_context[0]

    # Within 300s cooldown, even 3 more ambient messages do NOT chime in again
    now[0] += 60.0
    assert not await handler.handle_event(_grp(304, 30003, "小明", "那七点半集合吧"), session)
    assert not await handler.handle_event(_grp(305, 40004, "小红", "好的没问题我也来"), session)
    assert not await handler.handle_event(_grp(306, 50005, "阿强", "记得带饮料过来"), session)
    assert len(queued) == 1

    # Saying bot's name without @ triggers normal reply (since 60s > 25s other cooldown)
    assert await handler.handle_event(_grp(307, 30003, "小明", "哈基米你觉得火锅配啥喝"), session)
    assert len(queued) == 2
    assert queued[1].is_chime_in is False
    assert queued[1].command == "chat"


@pytest.mark.asyncio
async def test_group_smart_at_crowd_quote_reply_and_vip_pool() -> None:
    now = [2000.0]
    skips: list[tuple[str, str, str, str]] = []
    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        group_vip_qq=frozenset({"20099"}),
        allowed_group_ids=frozenset({"88888"}),
        natural_chat_enabled=True,
        group_cooldown_sec=3.0,
        group_other_cooldown_sec=25.0,
        group_at_crowd_window_sec=45.0,
        group_at_min_speakers=2,
        group_chime_enabled=False,
    )
    queued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        queued.append(task)
        return True

    handler = MessageHandler(
        cfg,
        enqueue,
        clock_fn=lambda: now[0],
        on_skip=lambda a, c, s, d: skips.append((a, c, s, d)),
    )
    session = _session()

    # 1. Single speaker asks -> quiet group -> should NOT @sender
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 30003,
            "message_id": 401,
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 今天吃啥"}},
            ],
        },
        session,
    )
    assert handler.should_at_in_group("88888", "30003", queued[0].enqueued_monotonic) is False

    # 2. Another group member asks 2s later -> skipped by 25s CD, BUT now group is crowded -> SHOULD @30003!
    now[0] += 2.0
    assert not await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 40004,
            "message_id": 402,
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 推荐个电影"}},
            ],
        },
        session,
    )
    assert len(skips) == 1
    assert "vip=False" in skips[0][3]
    assert handler.should_at_in_group("88888", "30003", queued[0].enqueued_monotonic) is True

    # 3. VIP (from GROUP_VIP_QQ) quotes bot's previous message without @ -> accepted immediately despite 25s other CD!
    handler.record_bot_message_id("bot-msg-77")
    now[0] += 1.0
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 20099,
            "message_id": 403,
            "message": [
                {"type": "reply", "data": {"id": "bot-msg-77"}},
                {"type": "text", "data": {"text": " 那我也想吃烤肉"}},
            ],
        },
        session,
    )
    assert len(queued) == 2
    assert queued[1].sender_id == "20099"



