from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from enum import Enum
from typing import Any
from unittest.mock import AsyncMock

import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task
from qq_voice_bridge._bilibili import BilibiliVideoSummary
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
from qq_voice_bridge.onebot_client import OneBotWSClient
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker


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
async def test_summary_falls_back_per_invalid_timestamp() -> None:
    enqueued: list[CommandTask] = []
    now = 1_700_000_000.0
    invalid = (float("nan"), float("inf"), float("-inf"), 1e20, 10**500, True)

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    async def fetch_history(_group_id: str, *, count: int) -> list[dict[str, Any]]:
        return [
            dict(_message("20003", f"history-{i}", f"历史发言 {i}"), time=timestamp)
            for i, timestamp in enumerate((*invalid, now - 120))
        ]

    handler = MessageHandler(
        BridgeConfig(allowed_group_ids=frozenset({"88888"}), group_chime_enabled=False),
        enqueue,
        fetch_group_history=fetch_history,
        wall_clock_fn=lambda: now,
    )
    local = dict(_message("20003", "local", "本地发言"), time=float("inf"))
    assert not await handler.handle_event(local, SESSION)
    assert await handler.handle_event(_message("20002", "summary", "/summary 15"), SESSION)

    lines = enqueued[0].ambient_context
    assert lines[0].endswith(f"]: 历史发言 {len(invalid)}")
    assert {line.split("]: ")[1] for line in lines[1:]} == {
        "本地发言", *(f"历史发言 {i}" for i in range(len(invalid))),
    }
    assert len({line.split(" ")[0] for line in lines[1:]}) == 1


@pytest.mark.asyncio
async def test_group_image_cannot_be_quoted_in_private_chat(caplog: pytest.LogCaptureFixture) -> None:
    enqueued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    fetched: list[str] = []

    async def fetch_message(mid: str) -> dict[str, Any]:
        fetched.append(mid)
        return image

    handler = MessageHandler(
        BridgeConfig(
            allowed_private_qq=frozenset({"20002"}),
            allowed_group_ids=frozenset({"88888"}),
            vision_enabled=True,
        ),
        enqueue,
        fetch_message=fetch_message,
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
        segments=({"type": "reply", "data": {"id": "image-1"}},),
    )
    assert await handler.handle_event(quote, SESSION)
    assert len(enqueued) == 1
    assert fetched == ["image-1"]
    assert enqueued[0].image_urls == ()
    assert enqueued[0].argument == "帮我看看"
    assert enqueued[0].quoted_context == ""
    assert any(record.levelname == "WARNING" for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["same", "group", "account"])
async def test_group_quote_cache_is_scoped(scope: str) -> None:
    enqueued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    handler = MessageHandler(
        BridgeConfig(allowed_group_ids=frozenset({"88888", "99999"}), vision_enabled=True),
        enqueue,
    )
    url = "https://img.example/plan.png"
    await handler.handle_event(
        _message("20003", "cached", "路线图", segments=({"type": "image", "data": {"url": url}},)),
        SESSION,
    )
    session = replace(SESSION, account_id="10002") if scope == "account" else SESSION
    quote = _message("20002", "quote", "帮我看看", segments=(
        {"type": "reply", "data": {"id": "cached"}},
        {"type": "at", "data": {"qq": session.account_id}},
    ))
    quote["self_id"] = session.account_id
    if scope == "group":
        quote["group_id"] = "99999"
    assert await handler.handle_event(quote, session)
    assert enqueued[-1].image_urls == ((url,) if scope == "same" else ())
    assert ("路线图" in enqueued[-1].quoted_context) == (scope == "same")


@pytest.mark.asyncio
async def test_bot_receipt_scope_accepts_chat_type_enum() -> None:
    class Chat(Enum):
        GROUP = "group"

    enqueued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    handler = MessageHandler(BridgeConfig(allowed_group_ids=frozenset({"88888", "99999"})), enqueue)
    handler.record_bot_message_id(
        "sent", "同群消息", account_id="10001", chat_type=Chat.GROUP, target_id="88888",
    )
    quote = _message("20002", "quote", "回复", segments=({"type": "reply", "data": {"id": "sent"}},))
    assert not await handler.handle_event(dict(quote, group_id="99999"), SESSION)
    assert await handler.handle_event(quote, SESSION)
    assert "同群消息" in enqueued[-1].quoted_context


@pytest.mark.asyncio
@pytest.mark.parametrize(("ownership", "accepted"), [
    ({"user_id": 20002}, True),
    ({"sender": {"user_id": 20002}, "target_id": 10001}, True),
    ({"user_id": 10001, "target_id": 20002}, True),
    ({"user_id": 10001}, False),
    ({"user_id": 20003}, False),
    ({"user_id": 20002, "target_id": 20003}, False),
    ({"user_id": 20002, "self_id": 10002}, False),
    ({"user_id": 20002, "message_type": None}, False),
])
async def test_private_quote_lookup_checks_ownership(ownership: dict[str, Any], accepted: bool) -> None:
    enqueued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    url = "https://img.example/plan.png"

    async def fetch_message(_mid: str) -> dict[str, Any]:
        return {"message_type": "private", "message": [
            {"type": "text", "data": {"text": "引用原文"}},
            {"type": "image", "data": {"url": url}},
        ], **ownership}

    handler = MessageHandler(
        BridgeConfig(allowed_private_qq=frozenset({"20002"}), vision_enabled=True),
        enqueue,
        fetch_message=fetch_message,
    )
    quote = _message("20002", "quote", "帮我看看", private=True, segments=(
        {"type": "reply", "data": {"id": "old"}},
    ))
    assert await handler.handle_event(quote, SESSION)
    assert enqueued[-1].image_urls == ((url,) if accepted else ())
    assert ("引用原文" in enqueued[-1].quoted_context) == accepted


@pytest.mark.asyncio
@pytest.mark.parametrize(("group_id", "accepted"), [(88888, True), (99999, False), (None, False)])
async def test_group_sticker_receipt_requires_matching_lookup_for_image(
    group_id: int | None, accepted: bool
) -> None:
    enqueued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    url = "https://img.example/sticker.png"

    async def fetch_message(_mid: str) -> dict[str, Any]:
        return {
            "message_type": "group", "group_id": group_id, "user_id": 10001, "self_id": 10001,
            "message": [{"type": "image", "data": {"url": url}}],
        }

    handler = MessageHandler(
        BridgeConfig(allowed_group_ids=frozenset({"88888"}), vision_enabled=True),
        enqueue,
        fetch_message=fetch_message,
    )
    handler.record_bot_message_id("sticker", account_id="10001", chat_type="group", target_id="88888")
    quote = _message("20002", "quote", "你发了什么", segments=(
        {"type": "reply", "data": {"id": "sticker"}},
    ))
    assert await handler.handle_event(quote, SESSION)
    assert enqueued[-1].image_urls == ((url,) if accepted else ())
    assert ("一张图片" in enqueued[-1].quoted_context) == accepted


@pytest.mark.asyncio
async def test_duplicate_event_is_rejected_while_first_quote_lookup_is_pending() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    fetched: list[str] = []

    async def fetch_message(mid: str) -> None:
        fetched.append(mid)
        if len(fetched) == 1:
            started.set()
            await release.wait()

    async def enqueue(_task: CommandTask) -> bool:
        return True

    handler = MessageHandler(
        BridgeConfig(allowed_private_qq=frozenset({"20002"})), enqueue, fetch_message=fetch_message,
    )
    quote = _message("20002", "duplicate", "看这条", private=True, segments=(
        {"type": "reply", "data": {"id": "old"}},
    ))
    first = asyncio.create_task(handler.handle_event(quote, SESSION))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert not await handler.handle_event(quote, SESSION)
    finally:
        release.set()
        await first
    assert fetched == ["old"]


@pytest.mark.asyncio
async def test_group_cooldown_precedes_quote_lookup() -> None:
    fetched: list[str] = []

    async def fetch_message(mid: str) -> None:
        fetched.append(mid)

    async def enqueue(_task: CommandTask) -> bool:
        return True

    handler = MessageHandler(
        BridgeConfig(allowed_group_ids=frozenset({"88888"}), group_other_cooldown_sec=30),
        enqueue, fetch_message=fetch_message, clock_fn=lambda: 10,
    )
    at = {"type": "at", "data": {"qq": "10001"}}
    assert await handler.handle_event(_message("20002", "first", "问个问题", segments=(at,)), SESSION)
    quote = _message("20002", "second", "还想问", segments=(
        at, {"type": "reply", "data": {"id": "old"}},
    ))
    assert not await handler.handle_event(quote, SESSION)
    assert fetched == []


@pytest.mark.asyncio
async def test_quote_lookup_attempts_are_limited_to_two_distinct_ids() -> None:
    fetched: list[str] = []

    async def fetch_message(mid: str) -> None:
        fetched.append(mid)

    async def enqueue(_task: CommandTask) -> bool:
        return True

    handler = MessageHandler(
        BridgeConfig(allowed_private_qq=frozenset({"20002"})), enqueue, fetch_message=fetch_message,
    )
    quote = _message("20002", "quote", "看这些消息", private=True, segments=tuple(
        {"type": "reply", "data": {"id": mid}} for mid in ("z", "z", "b", "a", "c")
    ))
    assert await handler.handle_event(quote, SESSION)
    assert fetched == ["z", "b"]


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


@pytest.mark.asyncio
async def test_quote_orders_only_its_own_chat():
    started, release = asyncio.Event(), asyncio.Event()
    order = []

    async def fetch(mid):
        started.set()
        await release.wait()

    async def enqueue(task):
        order.append(task.message_id)
        return True

    handler = MessageHandler(BridgeConfig(allowed_private_qq=frozenset({"2", "3"})),
                             enqueue, fetch_message=fetch)
    quote = _message("2", "first", "/ping", private=True,
                     segments=({"type": "reply", "data": {"id": "old"}},))
    first = asyncio.create_task(handler.handle_event(quote, SESSION))
    await asyncio.wait_for(started.wait(), 2)
    second = asyncio.create_task(handler.handle_event(_message("2", "second", "/ping", private=True), SESSION))
    await asyncio.sleep(0)
    try:
        await asyncio.wait_for(handler.handle_event(_message("3", "other", "/ping", private=True), SESSION), 2)
        assert order == ["other"]
    finally:
        release.set()
        await asyncio.gather(first, second)
    assert order == ["other", "first", "second"]


@pytest.mark.asyncio
async def test_slow_group_cannot_fill_onebot_event_quota():
    started, release = asyncio.Event(), asyncio.Event()
    order = []

    async def fetch(_mid):
        started.set()
        await release.wait()

    async def enqueue(task):
        order.append(task.message_id)
        return True

    config = BridgeConfig(allowed_private_qq=frozenset({"2"}),
                          allowed_group_ids=frozenset({"88888", "99999"}))
    handler = MessageHandler(config, enqueue, fetch_message=fetch)
    client = OneBotWSClient(config, handler.handle_event)
    client._state = SESSION
    mention = {"type": "at", "data": {"qq": SESSION.account_id}}
    first = _message("2", "first", "/ping", segments=(
        mention, {"type": "reply", "data": {"id": "old"}},
    ))
    client._dispatch_event(first)
    try:
        await asyncio.wait_for(started.wait(), 2)
        for i in range(64):
            client._dispatch_event(_message("2", str(i), "/ping", segments=(mention,)))
        client._dispatch_event(_message("2", "private", "/ping", private=True))
        other = _message("2", "other", "/ping", segments=(mention,))
        client._dispatch_event(dict(other, group_id="99999"))
        await asyncio.sleep(0)
        assert order == ["private", "other"]
        release.set()
        await asyncio.gather(*client._event_tasks)
        assert order[2:] == ["first", *map(str, range(len(order) - 3))]
        assert 3 < len(order) < 64
    finally:
        await client._cancel_event_tasks()
    client._state = replace(SESSION, connection_id="conn-2")
    client._dispatch_event(_message("2", "reconnected", "/ping", segments=(mention,)))
    await asyncio.gather(*client._event_tasks)
    assert order[-1] == "reconnected"


@pytest.mark.asyncio
@pytest.mark.parametrize("direct", [True, False])
async def test_rejected_group_reply_preserves_cooldown_and_chime_count(direct):
    accepted = False

    async def enqueue(_task):
        return accepted

    config = BridgeConfig(allowed_group_ids=frozenset({"88888"}),
                          group_other_cooldown_sec=30, natural_chat_enabled=True,
                          bot_trigger_keywords=frozenset({"trigger"}))
    handler = MessageHandler(config, enqueue, clock_fn=lambda: 123)
    handler._group_msgs_since_reply["88888"] = 4
    segments = ({"type": "at", "data": {"qq": SESSION.account_id}},) if direct else ()
    assert not await handler.handle_event(_message("2", "first", "trigger", segments=segments), SESSION)
    assert handler._group_msgs_since_reply["88888"] == 4
    assert "88888" not in handler._group_last_chime
    assert "88888" not in handler._group_other_last_trigger
    accepted = True
    assert await handler.handle_event(_message("2", "second", "trigger", segments=segments), SESSION)
    assert handler._group_msgs_since_reply["88888"] == 0
    assert handler._group_other_last_trigger["88888"] == handler._group_last_chime["88888"] == 123


@pytest.mark.asyncio
@pytest.mark.parametrize("summary", [True, False])
@pytest.mark.parametrize("outcome", ["reject", "cancel", "error"])
async def test_unsuccessful_enqueue_allows_group_retry(summary, outcome):
    attempts = []

    async def enqueue(task):
        attempts.append(task.command)
        if len(attempts) == 1:
            if outcome == "cancel":
                raise asyncio.CancelledError
            if outcome == "error":
                raise RuntimeError
            return False
        return True

    handler = MessageHandler(BridgeConfig(allowed_group_ids=frozenset({"88888"}),
                             group_repeat_enabled=True, group_repeat_min_senders=2,
                             group_chime_enabled=False), enqueue)
    text = "/summary" if summary else "again"
    if not summary:
        assert not await handler.handle_event(_message("1", "1", text), SESSION)
    first = handler.handle_event(_message("2", "2", text), SESSION)
    if outcome == "reject":
        assert not await first
    else:
        with pytest.raises(asyncio.CancelledError if outcome == "cancel" else RuntimeError):
            await first
    assert await handler.handle_event(_message("3", "3", text), SESSION)
    assert not await handler.handle_event(_message("4", "4", text), SESSION)


@pytest.mark.asyncio
async def test_cancelled_quote_and_waiter_release_chat():
    started = asyncio.Event()

    async def fetch(mid):
        started.set()
        await asyncio.Event().wait()

    async def enqueue(task):
        return True

    handler = MessageHandler(BridgeConfig(allowed_private_qq=frozenset({"2"})),
                             enqueue, fetch_message=fetch)
    quote = _message("2", "first", "/ping", private=True,
                     segments=({"type": "reply", "data": {"id": "old"}},))
    first = asyncio.create_task(handler.handle_event(quote, SESSION))
    await asyncio.wait_for(started.wait(), 2)
    second = asyncio.create_task(handler.handle_event(_message("2", "second", "/ping", private=True), SESSION))
    await asyncio.sleep(0)
    second.cancel()
    first.cancel()
    for task in (first, second):
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await asyncio.wait_for(handler.handle_event(_message("2", "third", "/ping", private=True), SESSION), 2)
    assert not handler._chat_locks


@pytest.mark.asyncio
@pytest.mark.parametrize("self_id", [None, 0, "0", "", "   "])
async def test_missing_or_zero_self_id_falls_back_to_account_id(self_id) -> None:
    enqueued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    handler = MessageHandler(BridgeConfig(allowed_private_qq=frozenset({"20002"})), enqueue)
    message = _message("20002", "fallback", "/ping", private=True)
    message["self_id"] = self_id
    assert await handler.handle_event(message, SESSION)
    assert len(enqueued) == 1


@pytest.mark.asyncio
async def test_mismatched_self_id_is_rejected_with_log(caplog) -> None:
    enqueued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    handler = MessageHandler(BridgeConfig(allowed_private_qq=frozenset({"20002"})), enqueue)
    message = _message("20002", "other-bot", "/ping", private=True)
    message["self_id"] = "99999"
    with caplog.at_level(logging.DEBUG):
        assert not await handler.handle_event(message, SESSION)
    assert not enqueued
    assert any("self_id" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_hot_muted_group_task_cancels_before_bilibili_and_llm(tmp_path) -> None:
    cfg = replace(
        _cfg(tmp_path),
        allowed_group_ids=frozenset({"88888"}),
        group_chime_enabled=False,
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_group_policy("88888", {"muted": True})
    llm = FakeLLM()
    transport = FakeTransport()
    resolver = AsyncMock()
    worker = BridgeWorker(
        cfg, settings, llm, FakeTTS(cfg.outbox_dir), transport, bilibili_resolver=resolver
    )
    try:
        task = replace(
            _task("ask", "https://www.bilibili.com/video/BV1xx411c7mD"),
            chat_type="group",
            target_id="88888",
            sender_id="20003",
        )
        await worker.process_one(task)
        resolver.resolve_from_texts.assert_not_awaited()
        assert llm.calls == []
        assert transport.sent_texts == []
        log = worker.recent_logs()[0]
        assert (log["stage"], log["status"], log["detail"]) == (
            "start", "cancelled", "group_muted"
        )
    finally:
        worker.long_memory.close()


@pytest.mark.asyncio
async def test_hot_mute_during_generation_blocks_delivery(tmp_path) -> None:
    cfg = replace(_cfg(tmp_path), allowed_group_ids=frozenset({"88888"}))
    settings = AccountSettingsStore(cfg.settings_file)
    started, release = asyncio.Event(), asyncio.Event()

    class GatedLLM(FakeLLM):
        async def generate_reply(
            self, prompt, *, history=None, persona=None
        ):
            started.set()
            await release.wait()
            return await super().generate_reply(prompt, history=history, persona=persona)

    transport = FakeTransport()
    worker = BridgeWorker(
        cfg, settings, GatedLLM(reply="答复"), FakeTTS(cfg.outbox_dir), transport
    )
    try:
        task = replace(
            _task("chat", "在吗"),
            chat_type="group",
            target_id="88888",
            sender_id="20003",
        )
        processing = asyncio.create_task(worker.process_one(task))
        await asyncio.wait_for(started.wait(), 2)
        settings.set_group_policy("88888", {"muted": True})
        release.set()
        await processing
        assert transport.sent_texts == []
        log = worker.recent_logs()[0]
        assert (log["stage"], log["status"], log["detail"]) == (
            "pre_delivery_check", "cancelled", "group_muted"
        )
    finally:
        release.set()
        worker.long_memory.close()


@pytest.mark.asyncio
async def test_hot_mute_during_bilibili_lookup_skips_llm_and_send(tmp_path) -> None:
    cfg = replace(_cfg(tmp_path), allowed_group_ids=frozenset({"88888"}))
    settings = AccountSettingsStore(cfg.settings_file)
    started, release = asyncio.Event(), asyncio.Event()

    class GatedResolver:
        async def resolve_from_texts(self, *texts, scope_key=""):
            started.set()
            await release.wait()
            return BilibiliVideoSummary(
                "BV1xx411c7mD", "标题", "up", "生活", 1, 2, 3, 4, 5, 6, 7, "", (), "", ""
            )

    llm = FakeLLM()
    transport = FakeTransport()
    worker = BridgeWorker(
        cfg,
        settings,
        llm,
        FakeTTS(cfg.outbox_dir),
        transport,
        bilibili_resolver=GatedResolver(),
    )
    try:
        task = replace(
            _task("ask", "https://www.bilibili.com/video/BV1xx411c7mD"),
            chat_type="group",
            target_id="88888",
            sender_id="20003",
        )
        processing = asyncio.create_task(worker.process_one(task))
        await asyncio.wait_for(started.wait(), 2)
        settings.set_group_policy("88888", {"muted": True})
        release.set()
        await processing
        assert llm.calls == []
        assert transport.sent_texts == []
        log = worker.recent_logs()[0]
        assert (log["stage"], log["status"], log["detail"]) == (
            "pre_llm_check", "cancelled", "group_muted"
        )
    finally:
        release.set()
        worker.long_memory.close()


@pytest.mark.asyncio
async def test_owner_management_command_still_runs_in_muted_group(tmp_path) -> None:
    cfg = replace(
        _cfg(tmp_path),
        allowed_private_qq=frozenset({"20002"}),
        allowed_group_ids=frozenset({"88888"}),
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_group_policy("88888", {"muted": True})
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, FakeLLM(), FakeTTS(cfg.outbox_dir), transport)
    try:
        task = replace(
            _task("active"),
            chat_type="group",
            target_id="88888",
            sender_id="20002",
        )
        await worker.process_one(task)
        assert settings.resolve_group_policy("88888", cfg).muted is False
        assert transport.sent_texts and "活跃" in transport.sent_texts[-1][2]
    finally:
        worker.long_memory.close()
