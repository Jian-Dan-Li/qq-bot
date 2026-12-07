from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.handlers import MessageHandler
from qq_voice_bridge.models import CommandTask, SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker
from tests.test_worker import FakeLLM, FakeTTS, FakeTransport


def _session() -> SessionState:
    return SessionState(
        connected=True,
        authorized=True,
        account_id="10001",
        nickname="哈基米",
        connection_id="conn-1",
        reason="ok",
    )


def _group_msg(
    sender_id: str,
    text: str,
    msg_id: str,
    *,
    extra_segs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    segs: list[dict[str, Any]] = []
    if text:
        segs.append({"type": "text", "data": {"text": text}})
    if extra_segs:
        segs.extend(extra_segs)
    return {
        "post_type": "message",
        "message_type": "group",
        "self_id": "10001",
        "group_id": "88888",
        "user_id": sender_id,
        "message_id": msg_id,
        "sender": {"user_id": sender_id, "nickname": f"U{sender_id[-2:]}"},
        "message": segs,
    }


@pytest.mark.asyncio
async def test_group_repeat_triggers_once_on_three_distinct_senders_and_respects_rules() -> None:
    cfg = BridgeConfig(
        allowed_group_ids=frozenset({"88888"}),
        group_chime_enabled=False,
        group_repeat_enabled=True,
        group_repeat_min_senders=3,
        group_repeat_cooldown_sec=60.0,
        group_repeat_max_chars=80,
    )
    enqueued: list[CommandTask] = []
    skipped: list[tuple[str, str, str, str]] = []
    now = [1000.0]

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    handler = MessageHandler(
        cfg,
        enqueue=enqueue,
        clock_fn=lambda: now[0],
        on_skip=lambda a, c, s, d: skipped.append((a, c, s, d)),
    )
    sess = _session()

    # 1. Same sender 3 times -> must NOT trigger
    for i in range(3):
        assert await handler.handle_event(_group_msg("20001", "确实", f"s{i}"), sess) is False
    assert enqueued == []

    # 2. 3 distinct senders -> triggers ONCE on 3rd, NOT on 4th
    assert await handler.handle_event(_group_msg("20001", "祝你们幸福", "m1"), sess) is False
    assert await handler.handle_event(_group_msg("20002", "祝你们幸福 ", "m2"), sess) is False
    assert await handler.handle_event(_group_msg("20003", "祝你们幸福", "m3"), sess) is True
    assert await handler.handle_event(_group_msg("20004", "祝你们幸福", "m4"), sess) is False
    assert len(enqueued) == 1
    assert enqueued[0].command == "repeat"
    assert enqueued[0].argument == "祝你们幸福"

    # 3. New chain within 60s cooldown -> skipped cleanly
    now[0] += 10.0
    assert await handler.handle_event(_group_msg("20001", "6", "c1"), sess) is False
    assert await handler.handle_event(_group_msg("20002", "6", "c2"), sess) is False
    assert await handler.handle_event(_group_msg("20003", "6", "c3"), sess) is False
    assert any(s[2] == "repeat_cooldown" for s in skipped)

    # 4. After 60s cooldown, image interruption breaks streak
    now[0] += 60.0
    assert await handler.handle_event(_group_msg("20001", "草", "i1"), sess) is False
    assert await handler.handle_event(_group_msg("20002", "草", "i2"), sess) is False
    # Pure image interrupts
    assert (
        await handler.handle_event(
            _group_msg("20005", "", "img1", extra_segs=[{"type": "image", "data": {"url": "https://img/a.png"}}]),
            sess,
        )
        is False
    )
    assert await handler.handle_event(_group_msg("20003", "草", "i3"), sess) is False
    assert len(enqueued) == 1

    # 5. Message with @mention must NOT repeat
    for idx, uid in enumerate(("20001", "20002", "20003")):
        assert (
            await handler.handle_event(
                _group_msg(uid, "快上线", f"at{idx}", extra_segs=[{"type": "at", "data": {"qq": "99999"}}]),
                sess,
            )
            is False
        )
    assert len(enqueued) == 1

    # 6. Clean new 3-person chain after cooldown -> triggers again
    assert await handler.handle_event(_group_msg("20001", "+1", "n1"), sess) is False
    assert await handler.handle_event(_group_msg("20002", "+1", "n2"), sess) is False
    assert await handler.handle_event(_group_msg("20003", "+1", "n3"), sess) is True
    assert len(enqueued) == 2
    assert enqueued[1].argument == "+1"


@pytest.mark.asyncio
async def test_worker_repeat_sends_pure_text_without_llm_tts_or_memory(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "both", voice_language="ja")
    llm = FakeLLM()
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(
        cfg,
        settings,
        llm,
        tts,
        transport,
        crowd_checker=lambda g, u, t: True,  # Even when crowd_checker is True, repeat must NOT @sender
    )

    task = CommandTask(
        request_id="r1",
        account_id="10001",
        connection_id="conn-1",
        chat_type="group",
        target_id="88888",
        sender_id="20003",
        message_id="m3",
        command="repeat",
        argument="祝你们幸福",
    )
    await worker.process_one(task)

    assert len(llm.calls) == 0
    assert len(llm.bilingual_calls) == 0
    assert len(tts.calls) == 0
    assert transport.sent_voices == []
    assert transport.sent_texts == [("group", "88888", "祝你们幸福")]
    assert transport.sent_at_users == [None]
    assert worker.memory.get_history("10001", "group:88888") == []
    assert any(log["command"] == "复读+1" and log["status"] == "ok" for log in worker.recent_logs())
