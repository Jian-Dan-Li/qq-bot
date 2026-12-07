from __future__ import annotations

from typing import Any

import pytest

from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.handlers import (
    POKE_REPLIES,
    FetchGroupHistoryCallback,
    MessageDeduplicator,
    MessageHandler,
    extract_message_content,
    extract_message_parts,
)
from qq_voice_bridge.models import CommandTask, SessionState


SESSION = SessionState(
    connected=True, authorized=True, account_id="10001", nickname="Bot", connection_id="conn-1"
)


def _message(
    sender_id: str,
    message_id: str,
    text: str = "",
    *,
    private: bool = False,
    segments: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    message = list(segments)
    if text:
        message.append({"type": "text", "data": {"text": text}})
    return {
        "post_type": "message",
        "message_type": "private" if private else "group",
        "self_id": "10001",
        "user_id": sender_id,
        "group_id": "88888",
        "message_id": message_id,
        "message": message,
    }


def test_legacy_extractors_keep_mentions_and_quotes_when_filtering_images() -> None:
    segments = [
        {"type": "reply", "data": {"id": "older"}},
        {"type": "at", "data": {"qq": "20002", "name": "群友"}},
        {"type": "text", "data": {"text": " 看这张图 "}},
        {"type": "image", "data": {"url": "https://img.example/large.png", "file_size": "101"}},
        {"type": "image", "data": {"url": "https://img.example/small.png", "file_size": "100"}},
    ]

    assert extract_message_parts(segments) == ("看这张图", {"20002"}, {"older"})
    assert extract_message_content(
        segments, strip_leading_at_qq="20002", include_other_at_names=True, max_image_bytes=100
    ) == ("看这张图", {"20002"}, {"older"}, ["https://img.example/small.png"])


@pytest.mark.asyncio
async def test_private_summary_is_ignored_and_same_id_can_trigger_group_summary() -> None:
    enqueued: list[CommandTask] = []
    history_calls: list[tuple[str, int]] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    async def fetch_history(group_id: str, *, count: int) -> list[dict[str, Any]]:
        history_calls.append((group_id, count))
        return [_message("20003", "earlier", "今晚见")]

    history: FetchGroupHistoryCallback = fetch_history
    handler = MessageHandler(
        BridgeConfig(allowed_private_qq=frozenset({"20002"}), allowed_group_ids=frozenset({"88888"})),
        enqueue,
        MessageDeduplicator(),
        fetch_group_history=history,
        wall_clock_fn=lambda: 1_700_000_000.0,
    )

    assert not await handler.handle_event(_message("20002", "42", "/summary 15", private=True), SESSION)
    assert history_calls == []
    group_summary = _message("20002", "42", "/summary 15")
    assert await handler.handle_event(group_summary, SESSION)
    assert not await handler.handle_event(group_summary, SESSION)
    assert history_calls == [("88888", 15)]
    assert len(enqueued) == 1
    assert enqueued[0].chat_type == "group"
    assert enqueued[0].command == "summary"
    assert enqueued[0].argument == "最近 15 条，共 1 条"
    assert enqueued[0].ambient_context[0].endswith("]: 今晚见")


@pytest.mark.asyncio
async def test_ignored_group_image_can_be_quoted_in_private_chat() -> None:
    enqueued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    handler = MessageHandler(
        BridgeConfig(
            allowed_private_qq=frozenset({"20002"}),
            allowed_group_ids=frozenset({"88888"}),
            vision_enabled=True,
        ),
        enqueue,
    )
    image_url = "https://img.example/plan.png"
    image = _message(
        "20003", "image-1", segments=({"type": "image", "data": {"url": image_url}},)
    )
    assert not await handler.handle_event(image, SESSION)

    quote = _message(
        "20002",
        "quote-1",
        "帮我看看",
        private=True,
        segments=(
            {"type": "reply", "data": {"id": "image-1"}},
            {"type": "at", "data": {"qq": "20003", "name": "群友"}},
        ),
    )
    assert await handler.handle_event(quote, SESSION)
    assert len(enqueued) == 1
    assert enqueued[0].image_urls == (image_url,)
    assert enqueued[0].argument == "帮我看看"
    assert "一张图片" in enqueued[0].quoted_context


@pytest.mark.asyncio
async def test_summary_blocked_by_cooldown_still_breaks_group_repeat_chain() -> None:
    enqueued: list[CommandTask] = []
    skipped: list[str] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    handler = MessageHandler(
        BridgeConfig(
            allowed_group_ids=frozenset({"88888"}),
            group_chime_enabled=False,
            group_summary_cooldown_sec=60.0,
            group_repeat_min_senders=3,
        ),
        enqueue,
        clock_fn=lambda: 1000.0,
        on_skip=lambda account, chat, stage, detail: skipped.append(stage),
    )

    assert await handler.handle_event(_message("20002", "summary-1", "/summary"), SESSION)
    assert not await handler.handle_event(_message("20002", "repeat-1", "确实"), SESSION)
    assert not await handler.handle_event(_message("20003", "repeat-2", "确实"), SESSION)
    assert not await handler.handle_event(_message("20003", "summary-2", "/summary"), SESSION)
    assert not await handler.handle_event(_message("20004", "repeat-3", "确实"), SESSION)
    assert not await handler.handle_event(_message("20002", "repeat-4", "确实"), SESSION)
    assert await handler.handle_event(_message("20003", "repeat-5", "确实"), SESSION)
    assert [(task.command, task.message_id) for task in enqueued] == [
        ("summary", "summary-1"), ("repeat", "repeat-5")
    ]
    assert skipped == ["summary_cooldown"]


@pytest.mark.asyncio
async def test_group_poke_resets_chime_count_and_draws_reply_before_poke_back() -> None:
    enqueued: list[CommandTask] = []
    rolls = iter((0.99, 0.0, 0.0))

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    handler = MessageHandler(
        BridgeConfig(
            allowed_group_ids=frozenset({"88888"}),
            group_chime_min_msgs=2,
            group_chime_cooldown_sec=0.0,
            group_chime_prob=0.5,
            poke_back_prob=0.5,
        ),
        enqueue,
        clock_fn=lambda: 1000.0,
        random_fn=rolls.__next__,
    )

    assert not await handler.handle_event(_message("20002", "ambient-1", "今晚去哪儿"), SESSION)
    assert await handler.handle_event(
        {
            "post_type": "notice", "notice_type": "notify", "sub_type": "poke",
            "self_id": "10001", "group_id": "88888", "user_id": "20003", "target_id": "10001",
        },
        SESSION,
    )
    assert handler.should_at_in_group("88888", "20003")
    assert enqueued[0].argument == POKE_REPLIES[-1]
    assert enqueued[0].poke_back is True
    assert not await handler.handle_event(_message("20002", "ambient-2", "那就去吃面"), SESSION)
    assert await handler.handle_event(_message("20004", "ambient-3", "一起去附近那家"), SESSION)
    assert len(enqueued) == 2
    assert enqueued[1].is_chime_in is True
