"""Regression tests for code audit & stability maintenance fixes."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task

from qq_voice_bridge._bilibili import BilibiliResolver
from qq_voice_bridge._image_gen import ImageGenQuotaGuard
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.agy_client import (
    AgyCliClient,
    AgyError,
    build_agy_subprocess_env,
    ensure_agy_sandbox,
)
from qq_voice_bridge.app import BridgeApplication
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.handlers import MessageDeduplicator, MessageHandler
from qq_voice_bridge.llm_client import CloudLLMClient
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.memory import ConversationMemoryStore
from qq_voice_bridge.models import BilingualReply, ChatMessage, CommandTask, SessionState
from qq_voice_bridge.onebot_client import OneBotSendError, OneBotWSClient
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker


class _FakeStreamWriter:
    def __init__(self, on_write: Any = None) -> None:
        self.writes: list[dict[str, Any]] = []
        self._closing = False
        self._on_write = on_write

    def write(self, data: bytes) -> None:
        payload = json.loads(data.decode("utf-8").strip())
        self.writes.append(payload)
        if self._on_write is not None:
            self._on_write(payload)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self._closing = True

    def is_closing(self) -> bool:
        return self._closing


class _FakeStreamReader:
    def __init__(self, lines: list[bytes]) -> None:
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()
        for line in lines:
            self._queue.put_nowait(line)

    async def readline(self) -> bytes:
        return await self._queue.get()

    async def read(self, n: int = -1) -> bytes:
        return b""


class _FakeProc:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        raw_lines = [json.dumps(ev, ensure_ascii=False).encode("utf-8") + b"\n" for ev in events]
        self._events = list(raw_lines)
        self.stdout = _FakeStreamReader([])
        self.stderr = _FakeStreamReader([])
        self.returncode: int | None = None
        self.terminated = False

        def _on_write(_payload: dict[str, Any]) -> None:
            if self._events:
                self.stdout._queue.put_nowait(self._events.pop(0))
            else:
                self.stdout._queue.put_nowait(b"")

        self.stdin = _FakeStreamWriter(_on_write)

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.terminated = True
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


@pytest.mark.asyncio
async def test_agy_rate_limit_does_not_retry_oneshot_and_opens_circuit(tmp_path: Path) -> None:
    spawned: list[_FakeProc] = []

    async def spawn(*args: Any, **kwargs: Any) -> _FakeProc:
        proc = _FakeProc([{"event": "error", "error": "HTTP 429 rate limit exceeded"}])
        spawned.append(proc)
        return proc

    cfg = BridgeConfig(agy_bin_path="fake", agy_sandbox_dir=tmp_path / "sb", agy_warm_pool_size=2)
    client = AgyCliClient(cfg, subprocess_factory=spawn)
    try:
        with pytest.raises(AgyError, match="429"):
            await client.generate_reply_with_sticker("hi", account_id="1", chat_key="private:2")
        # Must NOT spawn a second oneshot process on explicit rate limit
        assert len(spawned) == 1
        assert client.circuit_status()["open"] is True
        assert client.circuit_status()["reason"] == "rate_limited"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_agy_warm_pool_hit_does_not_evict_other_session(tmp_path: Path) -> None:
    procs: list[_FakeProc] = []

    async def spawn(*args: Any, **kwargs: Any) -> _FakeProc:
        idx = len(procs) + 1
        proc = _FakeProc([
            {"event": "result", "conversation_id": f"conv-{idx}", "status": "SUCCESS", "response": f"r1-{idx}"},
            {"event": "result", "conversation_id": f"conv-{idx}", "status": "SUCCESS", "response": f"r2-{idx}"},
        ])
        procs.append(proc)
        return proc

    lm = LongTermMemoryStore(tmp_path / "lm.db")
    cfg = BridgeConfig(agy_bin_path="fake", agy_sandbox_dir=tmp_path / "sb", agy_warm_pool_size=2)
    client = AgyCliClient(cfg, long_memory=lm, subprocess_factory=spawn)
    try:
        await client.generate_reply_with_sticker("a1", account_id="1", chat_key="private:A")
        await client.generate_reply_with_sticker("b1", account_id="1", chat_key="private:B")
        assert set(client._warm_pool) == {"1:private:A", "1:private:B"}

        # Hitting A when pool is full (2/2) must reuse A without evicting B
        reply, _ = await client.generate_reply_with_sticker("a2", account_id="1", chat_key="private:A")
        assert reply == "r2-1"
        assert set(client._warm_pool) == {"1:private:A", "1:private:B"}
        assert len(procs) == 2
        assert procs[1].terminated is False
    finally:
        await client.close()


def test_agy_guard_hook_web_search_budget_is_fail_closed(tmp_path: Path) -> None:
    sandbox = ensure_agy_sandbox(tmp_path / "sb", allow_web_search=True)
    guard = sandbox / ".agents" / "plugins" / "qq-bot-sandbox" / "guard_hook.py"
    env = build_agy_subprocess_env(sandbox_dir=sandbox, allow_web_search=True)

    # 1. Missing budget path -> deny (fail-closed)
    env_missing = dict(env)
    env_missing["QQ_BOT_AGY_SEARCH_BUDGET_FILE"] = ""
    res_missing = json.loads(
        subprocess.run(
            [sys.executable, str(guard)],
            input=json.dumps({"tool_name": "search_web", "conversationId": "c1", "lastUserInput": "q"}),
            text=True, capture_output=True, env=env_missing, check=True,
        ).stdout
    )
    assert res_missing["decision"] == "deny"

    # 2. Corrupt budget JSON -> deny (fail-closed)
    budget_file = Path(env["QQ_BOT_AGY_SEARCH_BUDGET_FILE"])
    budget_file.write_text("{broken-json", encoding="utf-8")
    res_corrupt = json.loads(
        subprocess.run(
            [sys.executable, str(guard)],
            input=json.dumps({"tool_name": "search_web", "conversationId": "c1", "lastUserInput": "q"}),
            text=True, capture_output=True, env=env, check=True,
        ).stdout
    )
    assert res_corrupt["decision"] == "deny"


@pytest.mark.asyncio
async def test_ignored_bot_qq_blocks_messages_pokes_and_loop(tmp_path: Path) -> None:
    enqueued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    cfg = replace(
        _cfg(tmp_path),
        allowed_private_qq=frozenset({"20001", "99999"}),
        allowed_group_ids=frozenset({"30001"}),
        ignored_bot_qq=frozenset({"99999"}),
    )
    handler = MessageHandler(cfg, enqueue)
    session = SessionState(True, True, "10001", "Bot", "c1", "ok")

    # Group message from another bot mentioning us -> ignored
    accepted_group = await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": "10001",
            "group_id": "30001",
            "user_id": "99999",
            "message_id": "m-bot-1",
            "message": [{"type": "at", "data": {"qq": "10001"}}, {"type": "text", "data": {"text": "hello"}}],
        },
        session,
    )
    assert accepted_group is False

    # Private message from ignored bot -> ignored
    accepted_priv = await handler.handle_event(
        {
            "post_type": "message",
            "message_type": "private",
            "self_id": "10001",
            "user_id": "99999",
            "message_id": "m-bot-2",
            "message": [{"type": "text", "data": {"text": "hi"}}],
        },
        session,
    )
    assert accepted_priv is False

    # Poke notice from ignored bot -> ignored
    accepted_poke = await handler.handle_event(
        {
            "post_type": "notice",
            "notice_type": "notify",
            "sub_type": "poke",
            "self_id": "10001",
            "group_id": "30001",
            "user_id": "99999",
            "target_id": "10001",
        },
        session,
    )
    assert accepted_poke is False
    assert enqueued == []


@pytest.mark.asyncio
async def test_agy_fallback_to_cloud_false_prevents_paid_cloud_call(tmp_path: Path) -> None:
    cfg = replace(
        _cfg(tmp_path),
        agy_enabled=True,
        agy_private_enabled=True,
        agy_fallback_to_cloud=False,
    )
    settings = AccountSettingsStore(cfg.settings_file)
    llm = FakeLLM(reply="PAID_CLOUD_SHOULD_NOT_RUN")
    transport = FakeTransport()

    class _FailingAgy:
        async def generate_reply_with_sticker(self, *args: Any, **kwargs: Any) -> tuple[str, str | None]:
            raise AgyError("agy unavailable")

    worker = BridgeWorker(
        cfg, settings, llm, FakeTTS(cfg.outbox_dir), transport, agy_client=_FailingAgy()  # type: ignore[arg-type]
    )
    await worker.process_one(_task("chat", "你好"))
    # Cloud LLM must NOT be called
    assert llm.calls == []
    assert transport.sent_texts
    assert "PAID_CLOUD_SHOULD_NOT_RUN" not in transport.sent_texts[0][2]


@pytest.mark.asyncio
async def test_llm_context_budget_trimming_and_output_tokens_and_deepseek_5xx_fallback() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        if body["model"] == "deepseek-chat":
            return httpx.Response(503, text="upstream busy")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "备用模型回复"}}]},
        )

    cfg = BridgeConfig(
        llm_provider="deepseek",
        llm_model="deepseek-chat",
        llm_fallback_model="deepseek-backup",
        deepseek_api_key="sk-test",
        llm_max_context_chars=1200,
        llm_max_output_tokens=256,
    )
    history = [
        ChatMessage(role="user", content="旧消息" * 200),
        ChatMessage(role="assistant", content="旧回复" * 200),
        ChatMessage(role="user", content="最近问题"),
        ChatMessage(role="assistant", content="最近回答"),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = CloudLLMClient(cfg, http_client=http_client)
        reply = await client.generate_reply("当前问题", history=history)

    assert reply == "备用模型回复"
    assert len(captured) == 2
    assert captured[0]["model"] == "deepseek-chat"
    assert captured[1]["model"] == "deepseek-backup"
    assert captured[0]["max_tokens"] == 256
    # Old giant turns were trimmed while recent turns + current prompt were preserved
    sent_contents = [m["content"] for m in captured[0]["messages"] if m["role"] != "system"]
    assert "最近问题" in sent_contents
    assert "当前问题" in sent_contents
    assert not any("旧消息" in c for c in sent_contents)


def test_long_memory_atomic_generation_manual_protection_and_fts_backfill(tmp_path: Path) -> None:
    db_path = tmp_path / "lm.db"
    store = LongTermMemoryStore(db_path)

    # 1. Manual fact cannot be overwritten by auto extraction with same normalized hash
    manual = store.add_fact("10001", "group:30001", "本群暗号是星辰大海！", source="manual", category="slang")
    assert manual is not None
    after_auto = store.add_fact("10001", "group:30001", "本群暗号是星辰大海", source="auto", category="moment")
    assert after_auto is not None
    assert after_auto.content == "本群暗号是星辰大海！"
    assert after_auto.source == "manual"
    assert after_auto.category == "slang"

    # 2. Stale expected_generation prevents resurrecting deleted fact
    gen_before = store.get_clear_generation("10001", "private:20001")
    added = store.add_fact("10001", "private:20001", "主人喜欢喝乌龙茶", source="auto")
    assert added is not None
    assert store.delete_fact("10001", added.id) is True
    resurrected = store.add_fact(
        "10001",
        "private:20001",
        "主人喜欢喝乌龙茶",
        source="auto",
        expected_generation=gen_before,
    )
    assert resurrected is None

    # 3. Backfill missing FTS5 rows when migrating from non-FTS database
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("DELETE FROM facts_fts")
        conn.commit()
    reopened = LongTermMemoryStore(db_path)
    recalled = reopened.recall_facts("10001", "group:30001", "星辰大海", limit=5)
    assert any("星辰大海" in f.content for f in recalled)


def test_memory_expired_prune_persisted_on_clear_and_persona_isolation(tmp_path: Path) -> None:
    mem_file = tmp_path / "memory.json"
    old_ts = time.time() - 99999
    mem_file.write_text(
        json.dumps(
            {
                "sessions": {
                    "10001:private:20001": [
                        {"role": "user", "content": "过期消息", "ts": old_ts, "timestamp": "2020-01-01T00:00:00+00:00"},
                        {"role": "assistant", "content": "过期回复", "ts": old_ts, "timestamp": "2020-01-01T00:00:00+00:00"},
                    ]
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    store = ConversationMemoryStore(mem_file, ttl_sec=60)
    assert store.get_history("10001", "private:20001") == []
    # Explicit clear must flush pruned expired sessions to disk even when in-memory removed==0
    store.clear_chat("10001", "private:20001")
    disk_data = json.loads(mem_file.read_text(encoding="utf-8"))
    assert disk_data["sessions"] == {}

    # Persona isolation: old persona assistant turns are filtered from model context but visible to admin
    store.append_turn("10001", "private:20001", "你是谁", "我是旧人设猫娘", persona_hash="hash_old")
    store.append_turn("10001", "private:20001", "再问一次", "我是新人设助手", persona_hash="hash_new")
    all_msgs, _ = store.session_snapshot("10001", "private:20001")
    assert len(all_msgs) == 4
    filtered = store.get_history("10001", "private:20001", persona_hash="hash_new")
    assert all("旧人设猫娘" not in m.content for m in filtered)
    assert any("新人设助手" in m.content for m in filtered)


def test_settings_reload_after_corrupt_file_clears_stale_presets_and_digest_days(tmp_path: Path) -> None:
    settings_file = tmp_path / "account_modes.json"
    settings_file.write_text(
        json.dumps(
            {
                "media_tools": {"image_gen_enabled": "not-a-bool"},
                "persona_presets": {"旧预设": "旧人设正文"},
                "digest_days": {"10001:30001": "2026-12-22"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    store = AccountSettingsStore(settings_file)
    assert "旧预设" in store.get_persona_presets()
    assert store.digest_day("10001", "30001") == "2026-12-22"

    # Admin fixes the corrupt file and removes the old preset & digest marker
    settings_file.write_text(json.dumps({"account_modes": {"10001": "text"}}), encoding="utf-8")
    store.set_persona("恢复后的新人设")
    assert store.get_persona_presets() == {}
    assert store.digest_day("10001", "30001") is None


@pytest.mark.asyncio
async def test_vip_clear_cancels_older_queued_chat_and_group_ban_blocks_queued_task(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path), max_pending_queue=10, group_vip_qq=frozenset({"99"}))
    settings = AccountSettingsStore(cfg.settings_file)
    llm = FakeLLM(reply="普通回复")
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, llm, FakeTTS(cfg.outbox_dir), transport)

    # Normal user chat enqueued first, then VIP /clear jumps ahead
    old_chat = replace(_task("chat", "清空前的旧话"), request_id="old-1", chat_type="group", target_id="30001", sender_id="88")
    vip_clear = replace(_task("clear", ""), request_id="clr-1", chat_type="group", target_id="30001", sender_id="99")
    assert await worker.enqueue(old_chat) is True
    assert await worker.enqueue(vip_clear) is True

    # Process both in queue order (VIP /clear first, then old_chat)
    first = worker._queue.popleft()
    second = worker._queue.popleft()
    assert first.request_id == "clr-1"
    await worker.process_one(first)
    await worker.process_one(second)

    # old_chat must be cancelled due to memory_cleared_while_queued and never resurrect memory
    assert llm.calls == []
    assert worker.memory.get_history("10001", "group:30001") == []

    # Group ban check in worker cancels already-queued group chat
    banned_groups = {"30001"}
    worker._ban_checker = lambda gid: gid in banned_groups
    banned_chat = replace(_task("chat", "禁言期间的消息"), request_id="ban-1", chat_type="group", target_id="30001", sender_id="99")
    await worker.process_one(banned_chat)
    assert llm.calls == []


@pytest.mark.asyncio
async def test_partial_multi_bubble_commits_only_delivered_text_to_memory(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path), multi_bubble_enabled=True, multi_bubble_delay_sec=0.0)
    settings = AccountSettingsStore(cfg.settings_file, default_multi_bubble_enabled=True)
    llm = FakeLLM(reply="第一句话内容很长用来触发拆分。第二句话不应该被记进记忆里！")

    class _FailSecondTransport(FakeTransport):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        async def send_text(self, chat_type: str, target_id: str, text: str, *, at_user_id: str | None = None) -> dict[str, Any]:
            self._calls += 1
            if self._calls >= 2:
                raise OneBotSendError("second bubble failed")
            return await super().send_text(chat_type, target_id, text, at_user_id=at_user_id)

    transport = _FailSecondTransport()
    worker = BridgeWorker(cfg, settings, llm, FakeTTS(cfg.outbox_dir), transport)
    task = _task("chat", "讲两句")
    await worker.process_one(task)
    history = worker.memory.get_history(task.account_id, task.chat_key)
    assert len(history) == 2
    assert "第一句话" in history[1].content
    assert "第二句话" not in history[1].content


@pytest.mark.asyncio
async def test_agy_bilingual_chinese_fallback_clears_all_ja_tts_lang(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path), agy_enabled=True, agy_private_enabled=True)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_mode("10001", "both", active_account_id="10001", voice_language="ja")
    transport = FakeTransport()
    tts = FakeTTS(cfg.outbox_dir)

    class _FallbackZhAgy:
        async def generate_bilingual_ja_reply(self, *args: Any, **kwargs: Any) -> BilingualReply:
            return BilingualReply(text="这是纯中文回退回复", voice_text="这是纯中文回退回复", emotion=None)

    worker = BridgeWorker(
        cfg, settings, FakeLLM(), tts, transport, agy_client=_FallbackZhAgy()  # type: ignore[arg-type]
    )
    await worker.process_one(_task("chat", "你好"))
    assert tts.calls
    assert tts.call_langs[0] is None  # text_lang cleared instead of "all_ja"


@pytest.mark.asyncio
async def test_daily_digest_eviction_rolls_back_day_reservation(tmp_path: Path) -> None:
    cfg = replace(
        _cfg(tmp_path),
        allowed_group_ids=frozenset({"30001"}),
        allowed_private_qq=frozenset({"20001"}),
        max_pending_queue=1,
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_group_policy("30001", {"digest_enabled": True, "digest_target": "group"})
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, FakeLLM(), FakeTTS(cfg.outbox_dir), transport)
    worker._in_flight = _task("chat", "busy")

    now = datetime(2026, 12, 22, 23, 0, 0)
    code, status = await worker.daily_digest.trigger("30001", scheduled=now, checked_at=now)
    assert code == 200 and status == "queued"
    assert settings.digest_day("10001", "30001") == "2026-12-22"

    # High-priority private task evicts the queued digest task
    assert await worker.enqueue(_task("chat", "高优私聊")) is True
    await worker.daily_digest.drain_rollbacks()
    assert settings.digest_day("10001", "30001") is None


def test_image_gen_quota_fails_closed_when_persist_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    guard = ImageGenQuotaGuard(state_path=tmp_path / "quota.json", global_daily_limit=5)
    monkeypatch.setattr(guard, "_persist_state_locked", lambda: False)
    lease, reason = guard.acquire(chat_type="private", target_id="20001", sender_id="20001", is_owner=True)
    assert lease is None
    assert "保存失败" in reason
    snap = guard.snapshot()
    assert snap["global_used"] == 0
    assert snap["in_flight"] == 0


@pytest.mark.asyncio
async def test_bilibili_partial_failure_uses_short_cache_ttl() -> None:
    now = [1000.0]

    async def fake_get(url: str) -> dict[str, Any]:
        if "web-interface/view" in url:
            return {
                "code": 0,
                "data": {
                    "title": "测试视频",
                    "aid": 123,
                    "cid": 456,
                    "owner": {"name": "UP"},
                    "tname": "科技",
                    "duration": 60,
                    "stat": {"view": 100},
                },
            }
        raise TimeoutError("transient timeout")

    resolver = BilibiliResolver(
        cache_ttl_sec=600.0,
        scope_cooldown_sec=0.0,
        clock=lambda: now[0],
        http_get=fake_get,
    )
    summary = await resolver.resolve_from_texts("看看 BV1xx411c7mD")
    assert summary is not None
    expires, _ = resolver._cache["BV1xx411c7mD"]
    assert expires - now[0] <= 60.0


@pytest.mark.asyncio
async def test_handler_cancellation_before_enqueue_releases_dedup(tmp_path: Path) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow_fetch(_mid: str) -> dict[str, Any] | None:
        entered.set()
        await release.wait()
        return None

    enqueued: list[CommandTask] = []

    async def enqueue(task: CommandTask) -> bool:
        enqueued.append(task)
        return True

    cfg = replace(_cfg(tmp_path), allowed_private_qq=frozenset({"20001"}))
    dedup = MessageDeduplicator()
    handler = MessageHandler(cfg, enqueue, dedup, fetch_message=slow_fetch)
    session = SessionState(True, True, "10001", "Bot", "c1", "ok")
    event = {
        "post_type": "message",
        "message_type": "private",
        "self_id": "10001",
        "user_id": "20001",
        "message_id": "m-cancel-1",
        "message": [
            {"type": "reply", "data": {"id": "quoted-1"}},
            {"type": "text", "data": {"text": "重连测试"}},
        ],
    }

    t = asyncio.create_task(handler.handle_event(event, session))
    await entered.wait()
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t

    # Replayed message after reconnect must NOT be dropped as duplicate
    handler._fetch_message = None
    assert await handler.handle_event(event, session) is True
    assert len(enqueued) == 1


@pytest.mark.asyncio
async def test_app_and_onebot_stop_clean_all_resources_despite_step_error(tmp_path: Path) -> None:
    cfg = replace(
        _cfg(tmp_path),
        stickers_dir=tmp_path / "stickers",
        long_memory_file=tmp_path / "long_memory.db",
        llm_budget_file=tmp_path / "llm_budget.db",
    )
    app = BridgeApplication(cfg, demo_mode=True)
    app._admin.stop = AsyncMock(side_effect=RuntimeError("admin stop boom"))  # type: ignore[method-assign]
    worker_stop = AsyncMock(wraps=app._worker.stop)
    llm_close = AsyncMock(wraps=app._llm.close)
    tts_close = AsyncMock(wraps=app._tts.close)
    app._worker.stop = worker_stop  # type: ignore[method-assign]
    app._llm.close = llm_close  # type: ignore[method-assign]
    app._tts.close = tts_close  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="admin stop boom"):
        await app.stop()
    worker_stop.assert_awaited_once()
    llm_close.assert_awaited_once()
    tts_close.assert_awaited_once()

    # OneBotWSClient closes aiohttp session even if ws.close() raises
    ws_client = OneBotWSClient(cfg, on_event=AsyncMock())
    fake_ws = AsyncMock()
    fake_ws.closed = False
    fake_ws.close = AsyncMock(side_effect=RuntimeError("ws close boom"))
    fake_session = AsyncMock()
    ws_client._ws = fake_ws
    ws_client._session = fake_session
    await ws_client.stop()
    fake_session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_admin_status_retries_for_consistent_snapshot_on_account_switch(tmp_path: Path) -> None:
    cfg = replace(
        _cfg(tmp_path),
        admin_token="tok-123",
        stickers_dir=tmp_path / "stickers",
        long_memory_file=tmp_path / "long_memory.db",
        llm_budget_file=tmp_path / "llm_budget.db",
    )
    settings = AccountSettingsStore(cfg.settings_file)
    transport = FakeTransport(account_id="10001")
    worker = BridgeWorker(cfg, settings, FakeLLM(), FakeTTS(cfg.outbox_dir), transport)
    worker.memory.append_turn("10001", "private:20001", "hi-A", "reply-A")
    worker.memory.append_turn("20002", "private:20001", "hi-B", "reply-B")

    switched = False
    orig_summary = worker.memory.summary

    def switching_summary(account_id: str | None = None) -> list[dict[str, Any]]:
        nonlocal switched
        res = orig_summary(account_id)
        if not switched:
            switched = True
            transport._state = SessionState(True, True, "20002", "AcctB", "conn-2", "ok")
        return res

    worker.memory.summary = switching_summary  # type: ignore[method-assign]
    admin = AdminServer(cfg, settings, transport, worker)
    async with TestClient(TestServer(admin.app)) as client:
        resp = await client.get("/api/status", headers={"Authorization": "Bearer tok-123"})
        assert resp.status == 200
        body = await resp.json()
        assert body["session"]["account_id"] == "20002"
        assert all(m["account_id"] == "20002" for m in body["memories"])
