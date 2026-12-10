from __future__ import annotations

from itertools import count
from pathlib import Path

import pytest

from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.handlers import (
    MessageHandler,
    detect_voice_intent,
    extract_text_and_mentions,
    parse_command,
)
from qq_voice_bridge.models import CommandTask, SessionState
from qq_voice_bridge.settings import AccountSettingsStore


@pytest.fixture
def policy_handler(tmp_path: Path):
    config = BridgeConfig(
        allowed_group_ids=frozenset({"88", "99"}),
        allowed_private_qq=frozenset({"20002"}),
        group_chime_enabled=False,
        group_repeat_enabled=False,
        group_summary_enabled=True,
        group_cooldown_sec=0,
        group_other_cooldown_sec=0,
        poke_enabled=True,
        poke_back_prob=0,
    )
    store = AccountSettingsStore(tmp_path / "modes.json")
    queued, skips = [], []
    clock = [100.0]
    accept = [True]
    ids = count()

    async def enqueue(task: CommandTask) -> bool:
        if accept[0]:
            queued.append(task)
        return accept[0]

    handler = MessageHandler(config, enqueue, settings=store, clock_fn=lambda: clock[0],
                             random_fn=lambda: 0.25, on_skip=lambda *entry: skips.append(entry))

    async def message(group, text, *, direct=False, sender="12", reply=None):
        segments = []
        if direct:
            segments.append({"type": "at", "data": {"qq": "10001"}})
        if reply:
            segments.append({"type": "reply", "data": {"id": reply}})
        segments.append({"type": "text", "data": {"text": text}})
        return await handler.handle_event({
            "post_type": "message", "message_type": "group", "group_id": group,
            "user_id": sender, "message_id": next(ids), "message": segments,
        }, _session())

    async def poke(group=None):
        return await handler.handle_event({
            "post_type": "notice", "notice_type": "notify", "sub_type": "poke",
            "user_id": "20002", "target_id": "10001", "group_id": group,
        }, _session())

    return handler, store, queued, skips, clock, accept, message, poke


@pytest.mark.asyncio
async def test_group_muting_keyword_summary_and_poke_policy(policy_handler) -> None:
    handler, store, queued, skips, _, _, message, poke = policy_handler
    store.set_group_policy("88", {"muted": True})
    assert not await message("88", "哈基米今天好", direct=True)
    assert not await message("88", "/summary")
    assert not await poke("88")
    assert await message("99", "哈基米今天好")
    assert await message("99", "/summary")
    assert await poke("99")
    assert [entry[2] for entry in skips] == ["group_muted"] * 3
    assert handler._group_summary_log["88"][0][3] == "哈基米今天好"

    store.set_group_policy("88", {"keyword_enabled": False, "summary_enabled": False,
                                  "poke_enabled": False})
    assert not await message("88", "哈基米今天好")
    assert not await message("88", "/summary", direct=True)
    assert not await poke("88")
    assert await poke()
    assert queued[-1].chat_type == "private"
    assert await message("88", "哈基米今天好", direct=True)
    handler.record_bot_message_id("bot-1", "你好", account_id="10001", chat_type="group",
                                  target_id="88")
    assert await message("88", "继续聊吧", reply="bot-1")


@pytest.mark.asyncio
async def test_group_chime_threshold_probability_and_cooldown(policy_handler) -> None:
    handler, store, queued, _, clock, accept, message, _ = policy_handler
    fields = {"chime_enabled": True, "chime_min_msgs": 2, "chime_cooldown_sec": 30}
    store.set_group_policy("88", {**fields, "chime_prob": 0.25})
    assert not await message("88", "just talking")
    assert not await message("88", "just talking")
    assert not await message("99", "just talking")
    store.set_group_policy("88", {**fields, "chime_prob": 0.5})
    accept[0] = False
    assert not await message("88", "just talking")
    assert handler._group_msgs_since_reply["88"] == 3
    assert "88" not in handler._group_last_chime
    accept[0] = True
    assert await message("88", "just talking")
    assert queued[-1].is_chime_in
    assert not await message("88", "just talking")
    clock[0] += 29
    assert not await message("88", "just talking")
    clock[0] += 1
    assert await message("88", "just talking")


@pytest.mark.asyncio
@pytest.mark.parametrize(("sender", "field"), [
    ("12", "other_cooldown_sec"), ("20002", "vip_cooldown_sec"),
])
async def test_group_chat_cooldown_commits_only_after_enqueue(policy_handler, sender, field) -> None:
    _, store, _, skips, clock, accept, message, _ = policy_handler
    store.set_group_policy("88", {field: 60})
    accept[0] = False
    assert not await message("88", "hello", direct=True, sender=sender)
    accept[0] = True
    assert await message("88", "hello", direct=True, sender=sender)
    assert not await message("88", "hello", direct=True, sender=sender)
    assert skips[-1][2] == "cooldown"
    assert await message("99", "hello", direct=True, sender=sender)
    clock[0] += 60
    assert await message("88", "hello", direct=True, sender=sender)


@pytest.mark.asyncio
async def test_group_repeat_override_and_poke_queue_rejection(policy_handler) -> None:
    handler, store, queued, skips, _, accept, message, poke = policy_handler
    store.set_group_policy("88", {"repeat_enabled": True, "repeat_cooldown_sec": 60})
    for sender in ("1", "2", "3"):
        assert not await message("99", "repeat this", sender=sender)
    for sender in ("1", "2"):
        assert not await message("88", "repeat this", sender=sender)
    accept[0] = False
    assert not await message("88", "repeat this", sender="3")
    assert "88" not in handler._group_repeat_last_trigger
    assert not await poke("88")
    assert handler._poke_last_trigger == {}
    assert "88" not in handler._group_last_chime
    accept[0] = True
    assert await message("88", "repeat this", sender="4")
    assert queued[-1].command == "repeat"
    for sender in ("1", "2", "3"):
        assert not await message("88", "repeat again", sender=sender)
    assert skips[-1][2] == "repeat_cooldown"
    assert await poke("88")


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
    handler.record_bot_message_id(
        "bot-msg-77", account_id="10001", chat_type="group", target_id="88888"
    )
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


@pytest.mark.asyncio
async def test_group_and_private_poke_replies_cooldown_spam_warning_and_poke_back() -> None:
    from qq_voice_bridge.handlers import POKE_REPLIES, POKE_SPAM_WARNINGS

    queued: list[CommandTask] = []
    skips: list[tuple[str, str, str, str]] = []
    now = [1000.0]

    async def enqueue(task: CommandTask) -> bool:
        queued.append(task)
        return True

    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
        group_cooldown_sec=3.0,
        poke_enabled=True,
        poke_cooldown_sec=15.0,
        poke_back_prob=0.5,
        poke_back_cooldown_sec=60.0,
    )
    handler = MessageHandler(
        cfg,
        enqueue,
        random_fn=lambda: 0.1,
        clock_fn=lambda: now[0],
        on_skip=lambda a, c, s, d: skips.append((a, c, s, d)),
    )
    session = _session()

    # 1. Self-poke or poking someone else -> ignored
    assert not await handler.handle_event(
        {"post_type": "notice", "notice_type": "notify", "sub_type": "poke", "self_id": 10001, "group_id": 88888, "user_id": 10001, "target_id": 10001},
        session,
    )
    assert not await handler.handle_event(
        {"post_type": "notice", "notice_type": "notify", "sub_type": "poke", "self_id": 10001, "group_id": 88888, "user_id": 30003, "target_id": 40004},
        session,
    )
    assert len(queued) == 0

    # 2. Group member pokes bot -> normal tsundere reply + poke_back=True
    assert await handler.handle_event(
        {"post_type": "notice", "notice_type": "notify", "sub_type": "poke", "self_id": 10001, "group_id": 88888, "user_id": 30003, "target_id": 10001},
        session,
    )
    assert len(queued) == 1
    assert queued[0].command == "poke"
    assert queued[0].argument in POKE_REPLIES
    assert queued[0].poke_back is True

    # 3. Same member pokes again within 15s -> 1 playful spam warning (no poke_back)
    now[0] += 2.0
    assert await handler.handle_event(
        {"post_type": "notice", "notice_type": "notify", "sub_type": "poke", "self_id": 10001, "group_id": 88888, "user_id": 30003, "target_id": 10001},
        session,
    )
    assert len(queued) == 2
    assert queued[1].argument in POKE_SPAM_WARNINGS
    assert queued[1].poke_back is False

    # 4. 3rd rapid poke within 15s -> silently skipped & logged
    now[0] += 2.0
    assert not await handler.handle_event(
        {"post_type": "notice", "notice_type": "notify", "sub_type": "poke", "self_id": 10001, "group_id": 88888, "user_id": 30003, "target_id": 10001},
        session,
    )
    assert len(skips) == 1
    assert skips[0][2] == "poke_cooldown"

    # 5. After 15s poke CD expires (but within 60s poke-back CD) -> replies again, poke_back=False
    now[0] += 15.0
    assert await handler.handle_event(
        {"post_type": "notice", "notice_type": "notify", "sub_type": "poke", "self_id": 10001, "group_id": 88888, "user_id": 40004, "target_id": 10001},
        session,
    )
    assert len(queued) == 3
    assert queued[2].argument in POKE_REPLIES
    assert queued[2].poke_back is False

    # 6. Private poke from whitelisted user works too
    assert await handler.handle_event(
        {"post_type": "notice", "notice_type": "notify", "sub_type": "poke", "self_id": 10001, "user_id": 20002, "target_id": 10001},
        session,
    )
    assert len(queued) == 4
    assert queued[3].chat_type == "private"
    assert queued[3].poke_back is True


@pytest.mark.asyncio
async def test_quote_reply_uses_get_msg_across_restarts_and_includes_quoted_text() -> None:
    queued: list[CommandTask] = []
    fetched_ids: list[str] = []

    async def enqueue(task: CommandTask) -> bool:
        queued.append(task)
        return True

    async def fake_get_msg(mid: str) -> dict[str, object] | None:
        fetched_ids.append(mid)
        if mid == "old-bot-msg-1":
            return {
                "message_type": "group",
                "group_id": 88888,
                "user_id": 10001,
                "message": [{"type": "text", "data": {"text": "星光小猫偷鱼吃怎么样"}}],
            }
        if mid == "old-peer-msg-2":
            return {
                "message_type": "group",
                "group_id": 88888,
                "user_id": 40004,
                "sender": {"user_id": 40004, "card": "不应该泄露的昵称"},
                "message": [{"type": "text", "data": {"text": "今晚去吃烤鱼吧"}}],
            }
        return None

    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
        group_other_cooldown_sec=0.0,
    )
    handler = MessageHandler(cfg, enqueue, fetch_message=fake_get_msg)
    session = _session()

    # 1. Group member quotes a bot message sent BEFORE restart (no @) -> get_msg resolves it and triggers!
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 30003,
            "message_id": 501,
            "message": [
                {"type": "reply", "data": {"id": "old-bot-msg-1"}},
                {"type": "text", "data": {"text": "不好听！换一个！"}},
            ],
        },
        session,
    )
    assert len(queued) == 1
    assert fetched_ids == ["old-bot-msg-1"]
    assert "星光小猫偷鱼吃怎么样" in queued[0].quoted_context

    # 2. Group member quotes ANOTHER member's old message AND @bot -> gets anonymized quoted context
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 30003,
            "message_id": 502,
            "message": [
                {"type": "reply", "data": {"id": "old-peer-msg-2"}},
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 你觉得靠谱吗"}},
            ],
        },
        session,
    )
    assert len(queued) == 2
    assert "群友#0004" in queued[1].quoted_context
    assert "今晚去吃烤鱼吧" in queued[1].quoted_context
    assert "不应该泄露的昵称" not in queued[1].quoted_context

    # 3. Quoting a recently seen message (501) hits local cache -> NO extra get_msg call
    before_calls = len(fetched_ids)
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 40004,
            "message_id": 503,
            "message": [
                {"type": "reply", "data": {"id": "501"}},
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 你怎么看他说的"}},
            ],
        },
        session,
    )
    assert len(fetched_ids) == before_calls
    assert "不好听！换一个！" in queued[2].quoted_context

    # 4. Quoting a message + ONLY @bot with no extra text -> triggers and passes quoted text!
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 20002,
            "message_id": 504,
            "message": [
                {"type": "reply", "data": {"id": "501"}},
                {"type": "at", "data": {"qq": "10001"}},
            ],
        },
        session,
    )
    assert len(queued) == 3 + 1
    assert "不好听！换一个！" in queued[3].quoted_context
    assert queued[3].command == "chat"
    assert queued[3].argument != ""


@pytest.mark.asyncio
async def test_inline_other_at_kept_while_leading_quote_at_stripped_and_quoted_image_passed() -> None:
    queued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        queued.append(task)
        return True

    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
        group_cooldown_sec=0.0,
        group_other_cooldown_sec=0.0,
        bot_trigger_keywords=frozenset({"哈基米"}),
        vision_enabled=True,
    )
    handler = MessageHandler(cfg, enqueue)
    session = _session()

    # 1. Peer sends a pure-image message -> NOT triggered, but cached silently!
    assert not await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 30003,
            "message_id": 601,
            "message": [
                {"type": "image", "data": {"url": "https://img.example/map.png", "file_size": "102400"}}
            ],
        },
        session,
    )
    assert len(queued) == 0

    # 2. User quotes that pure-image msg (QQ auto-prepends @30003) + keyword "哈基米评价一下这张图"
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 20002,
            "message_id": 602,
            "message": [
                {"type": "reply", "data": {"id": "601"}},
                {"type": "at", "data": {"qq": "30003", "name": "数学物理方法爆炸了"}},
                {"type": "text", "data": {"text": " 哈基米评价一下这张图"}},
            ],
        },
        session,
    )
    assert len(queued) == 1
    assert queued[0].image_urls == ("https://img.example/map.png",)
    assert "数学物理方法爆炸了" not in queued[0].argument
    assert "哈基米评价一下这张图" in queued[0].argument

    # 3. Inline @other_user inside sentence IS preserved (and truncated <= 24 chars), while @bot is stripped
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 20002,
            "message_id": 603,
            "message": [
                {"type": "at", "data": {"qq": "10001", "name": "哈基米"}},
                {"type": "text", "data": {"text": " 你觉得"}},
                {"type": "at", "data": {"qq": "40004", "name": "超长群名片测试一二三四五六七八九十零一二三四五六七八九"}},
                {"type": "text", "data": {"text": "这个名字怎么样"}},
            ],
        },
        session,
    )
    assert len(queued) == 2
    assert "哈基米" not in queued[1].argument
    assert "@超长群名片测试" in queued[1].argument
    assert "…" in queued[1].argument

    # 4. Private pure-image message triggers vision
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "private",
            "self_id": 10001,
            "user_id": 20002,
            "message_id": 604,
            "message": [
                {"type": "image", "data": {"url": "https://img.example/private.jpg", "file_size": "50000"}}
            ],
        },
        session,
    )
    assert len(queued) == 3
    assert queued[2].image_urls == ("https://img.example/private.jpg",)

    # 5. Non-VIP /say in group is blocked, while VIP /say is allowed
    assert not await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 30003,
            "message_id": 605,
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " /say 怪话"}},
            ],
        },
        session,
    )
    assert await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 10001,
            "group_id": 88888,
            "user_id": 20002,
            "message_id": 606,
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " /say 笨蛋"}},
            ],
        },
        session,
    )
    assert len(queued) == 4
    assert queued[3].command == "say"
    assert queued[3].argument == "笨蛋"



