from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.handlers import (
    MessageHandler,
    detect_summary_intent,
    parse_summary_scope,
)
from qq_voice_bridge.llm_client import CloudLLMClient
from qq_voice_bridge.models import CommandTask, SessionState
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker, SUMMARY_EMPTY_MESSAGE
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


def _group_event(
    *,
    sender_id: str,
    text: str,
    msg_id: str,
    epoch: float,
    card: str = "",
    at_bot: bool = False,
) -> dict[str, Any]:
    segs: list[dict[str, Any]] = []
    if at_bot:
        segs.append({"type": "at", "data": {"qq": "10001"}})
    segs.append({"type": "text", "data": {"text": text}})
    return {
        "post_type": "message",
        "message_type": "group",
        "self_id": "10001",
        "group_id": "88888",
        "user_id": sender_id,
        "message_id": msg_id,
        "time": int(epoch),
        "sender": {"user_id": sender_id, "card": card or f"群友{sender_id[-2:]}"},
        "message": segs,
    }


def test_parse_summary_scope_and_intent() -> None:
    assert parse_summary_scope("") == (100, None, "最近 100 条")
    assert parse_summary_scope("200") == (200, None, "最近 200 条")
    assert parse_summary_scope("999") == (300, None, "最近 300 条")
    assert parse_summary_scope("2h") == (300, 7200.0, "最近 2 小时")
    assert parse_summary_scope("30分钟") == (300, 1800.0, "最近 30 分钟")

    assert detect_summary_intent("总结一下最近聊了啥") == (True, "")
    assert detect_summary_intent("总结最近2小时") == (True, "2小时")
    assert detect_summary_intent("省流") == (True, "")
    assert detect_summary_intent("总结一下这段代码") == (False, "")


@pytest.mark.asyncio
async def test_group_summary_12h_non_vip_cooldown_and_vip_zero_cooldown() -> None:
    cfg = BridgeConfig(
        allowed_private_qq=frozenset({"99999"}),  # VIP
        allowed_group_ids=frozenset({"88888"}),
        group_summary_cooldown_sec=43200.0,  # 12h
        group_chime_enabled=False,
    )
    enqueued: list[CommandTask] = []
    skipped: list[tuple[str, str, str, str]] = []
    now_mono = [1000.0]
    now_wall = [1_700_000_000.0]

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    async def fake_history(group_id: str, *, count: int = 100) -> list[dict[str, Any]]:
        return [
            _group_event(sender_id="20001", text="今晚去吃火锅吗", msg_id="h1", epoch=now_wall[0] - 600, card="阿明"),
            _group_event(sender_id="10001", text="机器人自己的话应被过滤", msg_id="h2", epoch=now_wall[0] - 500, card="哈基米"),
            _group_event(sender_id="20002", text="好啊七点老地方见", msg_id="h3", epoch=now_wall[0] - 400, card="小红"),
        ]

    handler = MessageHandler(
        cfg,
        enqueue=enqueue,
        clock_fn=lambda: now_mono[0],
        wall_clock_fn=lambda: now_wall[0],
        on_skip=lambda a, c, s, d: skipped.append((a, c, s, d)),
        fetch_group_history=fake_history,
    )
    sess = _session()

    # 1. Non-VIP #1 triggers /总结 -> succeeds and backfills history (filtering bot msg)
    ok1 = await handler.handle_event(
        _group_event(sender_id="20001", text="/总结 50", msg_id="m1", epoch=now_wall[0]),
        sess,
    )
    assert ok1 is True
    assert len(enqueued) == 1
    assert enqueued[0].command == "summary"
    assert len(enqueued[0].ambient_context) == 2
    assert any("阿明" in line and "火锅" in line for line in enqueued[0].ambient_context)
    assert not any("机器人自己的话" in line for line in enqueued[0].ambient_context)

    # 2. Non-VIP #2 triggers 1 hour later -> blocked by 12h cooldown
    now_mono[0] += 3600.0
    ok2 = await handler.handle_event(
        _group_event(sender_id="20002", text="/总结", msg_id="m2", epoch=now_wall[0] + 3600),
        sess,
    )
    assert ok2 is False
    assert any(s[2] == "summary_cooldown" for s in skipped)

    # 3. VIP triggers immediately TWICE -> zero cooldown!
    ok3 = await handler.handle_event(
        _group_event(sender_id="99999", text="总结一下最近聊了啥", msg_id="m3", epoch=now_wall[0] + 3601, at_bot=True),
        sess,
    )
    ok4 = await handler.handle_event(
        _group_event(sender_id="99999", text="/summary 2h", msg_id="m4", epoch=now_wall[0] + 3602),
        sess,
    )
    assert ok3 is True and ok4 is True
    assert len(enqueued) == 3

    # 4. Non-VIP triggers after 12h elapsed -> allowed again
    now_mono[0] += 43200.0
    ok5 = await handler.handle_event(
        _group_event(sender_id="20002", text="/总结", msg_id="m5", epoch=now_wall[0] + 46800),
        sess,
    )
    assert ok5 is True
    assert len(enqueued) == 4


@pytest.mark.asyncio
async def test_llm_summarize_group_chat_is_objective_and_strips_markdown() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "### 今日纪要\n1. **晚餐安排**：阿明提议吃火锅，小红确认今晚七点老地方集合。\n待办/约定：今晚 19:00 老地方吃火锅。"
                                }
                            ]
                        }
                    }
                ]
            },
        )

    cfg = BridgeConfig(
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        gemini_api_key="AIza-test",
        bot_persona="傲娇猫娘哈基米人设",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = CloudLLMClient(cfg, http_client=http_client)
        digest = await client.summarize_group_chat(
            "[20:00 阿明]: 今晚吃火锅吗\n[20:01 小红]: 好啊七点老地方见",
            scope_label="最近 100 条，共 2 条",
        )

    assert "**" not in digest and "###" not in digest
    assert "晚餐安排" in digest
    assert "\n" in digest
    sys_text = captured["systemInstruction"]["parts"][0]["text"]
    assert "傲娇猫娘哈基米人设" not in sys_text
    assert captured["generationConfig"]["temperature"] == 0.3


@pytest.mark.asyncio
async def test_worker_summary_sends_pure_text_without_voice_or_memory(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        outbox_dir=tmp_path / "outbox",
        settings_file=tmp_path / "modes.json",
        memory_file=tmp_path / "memory.json",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "both", voice_language="ja")

    class SumLLM(FakeLLM):
        async def summarize_group_chat(self, transcript: str, *, scope_label: str = "") -> str:
            return "1. 晚餐约定：大家定好今晚七点去吃火锅。"

    llm = SumLLM()
    tts = FakeTTS(cfg.outbox_dir)
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, tts, transport)

    # Empty transcript skips LLM
    empty_task = CommandTask(
        request_id="s0",
        account_id="10001",
        connection_id="conn-1",
        chat_type="group",
        target_id="88888",
        sender_id="99999",
        message_id="ms0",
        command="summary",
        argument="最近 100 条",
        ambient_context=(),
    )
    await worker.process_one(empty_task)
    assert transport.sent_texts[-1][2] == SUMMARY_EMPTY_MESSAGE
    assert transport.sent_voices == []

    # Normal summary sends pure text with header, zero voice, zero memory write
    sum_task = CommandTask(
        request_id="s1",
        account_id="10001",
        connection_id="conn-1",
        chat_type="group",
        target_id="88888",
        sender_id="99999",
        message_id="ms1",
        command="summary",
        argument="最近 100 条，共 2 条",
        ambient_context=("[20:00 阿明]: 今晚吃火锅吗", "[20:01 小红]: 好啊七点见"),
    )
    await worker.process_one(sum_task)
    assert transport.sent_texts[-1][2].startswith("【群聊省流｜最近 100 条，共 2 条】\n1. 晚餐约定：")
    assert transport.sent_voices == []
    assert tts.calls == []
    assert worker.memory.get_history("10001", "group:88888") == []
