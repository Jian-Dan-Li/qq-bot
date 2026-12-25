"""Stage B Soma audit regression tests (S07–S15, #4/#7/#13/#14/#15).

All database, settings, sandbox, and media paths are confined to ``tmp_path``.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from aiohttp.test_utils import TestClient, TestServer
import pytest

from conftest import FakeLLM, FakeTTS, FakeTransport, _cfg, _task
from qq_voice_bridge import _worker_commands
from qq_voice_bridge._llm_budget import UsageReport
from qq_voice_bridge._llm_cache import RequestKey
from qq_voice_bridge._llm_runtime import LLMRuntime, RuntimeReply
from qq_voice_bridge._worker_reply import SomaTurn, _prepare_soma
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.agy_client import AgyCliClient
from qq_voice_bridge.handlers import MessageDeduplicator, MessageHandler
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.models import SessionState
from qq_voice_bridge.onebot_client import OneBotSendError, OneBotUncertainSendError
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.soma import (
    ChatMood, HeartEngine, RelationState, RhythmEngine, SomaClock, SomaDecisionRecord,
    SomaEngine, SomaExpressionPlan, SomaPolicy, SomaScope,
)
from qq_voice_bridge.soma.clock import resolve_timezone
from qq_voice_bridge.tts_client import TTSError
from qq_voice_bridge.worker import BridgeWorker

ACCOUNT = "10001"
USER = "20002"
OTHER_USER = "20009"
GROUP = "88888"
GROUP_SENDER = "30003"
CHAT = "private:" + USER
PROMPT = "今天真的很难过，能安慰我一下吗"
GUIDANCE = "先理解对方说出的感受"
REPLY = "我会认真听你说的。今天的事情可以慢慢讲给我听。不用急着现在就解决。"
AUTH = {"Authorization": "Bearer soma-test-key"}


def _scope(chat=CHAT, *, account=ACCOUNT, persona="default", sender=USER, chat_type="private"):
    return SomaScope(account, persona, chat, sender, chat_type)


def _local_ts(year, month, day, hour=0, minute=0, tz="Asia/Shanghai"):
    return datetime(year, month, day, hour, minute, tzinfo=resolve_timezone(tz)).timestamp()


def _build_stack(root: Path, *, mode="active", clock_time=None, **cfg_overrides):
    root.mkdir(parents=True, exist_ok=True)
    cfg_fields = dict(
        soma_db_file=root / "soma.db",
        llm_budget_file=root / "budget.db",
        long_memory_file=root / "long.db",
        stickers_dir=root / "stickers",
        tts_emotion_refs_file=root / "refs.json",
        agy_sandbox_dir=root / "agy-sandbox",
        agy_bin_path="fake-agy",
        allowed_private_qq=frozenset({USER, OTHER_USER}),
        allowed_group_ids=frozenset({GROUP}),
        long_memory_enabled=False,
        multi_bubble_delay_sec=0,
    )
    cfg_fields.update(cfg_overrides)
    cfg = replace(_cfg(root), **cfg_fields)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_soma_policy({"mode": mode})
    clock_time = clock_time if clock_time is not None else [1700010000.0]
    clock = SomaClock(lambda: clock_time[0], lambda: clock_time[0])
    engine = SomaEngine(cfg.soma_db_file, policy_provider=settings.get_soma_policy, clock=clock)
    settings.bind_soma_policy(engine.update_policy)
    settings.bind_soma_rollout(engine.update_rollout)
    client = SimpleNamespace(
        complete_with_meta=AsyncMock(return_value=(REPLY, UsageReport(10, 5, 0, "actual")))
    )
    runtime = LLMRuntime(cfg, settings, cloud_llm=client)
    tts = FakeTTS(cfg.outbox_dir)
    tts.emotions_list = ["normal", "gentle", "happy", "calm"]
    transport = FakeTransport()
    worker = BridgeWorker(
        cfg, settings, FakeLLM(fail=True), tts, transport,
        llm_runtime=runtime, soma_engine=engine,
    )
    return SimpleNamespace(
        root=root, cfg=cfg, settings=settings, engine=engine, runtime=runtime, tts=tts,
        worker=worker, transport=transport, client=client, clock_time=clock_time,
        decisions=lambda: engine.get_recent_decisions(ACCOUNT),
    )


def BridgeConfig_fields():  # pragma: no cover - helper guard never used
    return ()


@pytest.fixture
async def make_stack(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stacks = []

    def factory(name="stack", **kwargs):
        s = _build_stack(tmp_path / name, **kwargs)
        stacks.append(s)
        return s

    yield factory
    for s in reversed(stacks):
        await s.worker.stop()
        await s.runtime.close()
        s.engine.stop()


# --------------------------------------------------------------------- S07
@pytest.mark.asyncio
async def test_s07_agy_24_turn_continuity_and_explicit_isolation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "agy-continuity"
    cfg = replace(
        _cfg(root), agy_enabled=True, agy_private_enabled=True, agy_bin_path="fake-agy",
        agy_warm_pool_size=0, agy_max_turns_per_session=100, agy_max_context_chars=200_000,
        agy_idle_reset_sec=7200, agy_sandbox_dir=root / "sandbox",
        long_memory_file=root / "long.db", soma_db_file=root / "soma.db",
        settings_file=root / "settings.json", memory_file=root / "memory.json",
        allowed_private_qq=frozenset({USER, OTHER_USER}), allowed_group_ids=frozenset({GROUP}),
        long_memory_enabled=False, multi_bubble_delay_sec=0,
    )
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_soma_policy({"mode": "active"})
    settings.set_mode(ACCOUNT, "text")
    settings.set_group_policy(GROUP, {"llm_route": "agy", "long_memory_enabled": False})
    long_mem = LongTermMemoryStore(cfg.long_memory_file)
    clock_time = [_local_ts(2026, 12, 14, 10, 0)]
    clock = SomaClock(lambda: clock_time[0], lambda: clock_time[0])
    engine = SomaEngine(cfg.soma_db_file, policy_provider=settings.get_soma_policy, clock=clock)
    settings.bind_soma_policy(engine.update_policy)
    agy = AgyCliClient(cfg, long_memory=long_mem, settings=settings)
    transport = FakeTransport()
    worker = BridgeWorker(
        cfg, settings, FakeLLM(fail=True), FakeTTS(cfg.outbox_dir), transport,
        long_memory=long_mem, agy_client=agy, soma_engine=engine,
    )

    exchanges = []  # (passed_conversation_id, returned_conversation_id, prompt)

    async def fake_oneshot(prompt, *, conversation_id=None, **kwargs):
        conv = conversation_id or f"conv-{len(exchanges) + 1}"
        exchanges.append((conversation_id, conv, prompt))
        return "我在这儿，慢慢说，今天也有好好听你说。", conv

    monkeypatch.setattr(agy, "_run_oneshot_turn", fake_oneshot)
    fingerprints = []
    plans = []
    original_build = engine.build_expression

    def spy_build(snapshot, **kwargs):
        plan = original_build(snapshot, **kwargs)
        fingerprints.append(plan.state_fingerprint)
        plans.append((plan.inject, plan.skip_reason))
        return plan

    monkeypatch.setattr(engine, "build_expression", spy_build)

    def group_task(text, mid):
        return replace(
            _task("chat", text), chat_type="group", target_id=GROUP, sender_id=GROUP_SENDER,
            message_id=mid,
        )

    try:
        # 24 continuous turns: caring repeats trigger inject -> repeat suppression while mood,
        # bedtime/activity, hunger/fatigue and natural body changes alter Soma fingerprints.
        base_texts = [PROMPT, PROMPT, "今天真的很难过，能安慰我一下吗"]
        for i in range(24):
            if i == 0:
                text = "谢谢你"
            elif i in (4, 5):
                text = "你真笨"
            elif i in (8, 12, 16):
                text = PROMPT
            else:
                text = base_texts[i % 3] if i % 4 == 0 else f"{PROMPT}（第{i + 1}次倾诉）"
            clock_time[0] += 7 * 3600 if i in (6, 14, 20) else 45
            task = replace(_task("chat", text, req_id=f"s07-{i}"), message_id=f"s07-mid-{i}")
            await worker.process_one(task)
            assert transport.sent_texts[-1][2], "normal reply must still be delivered"

        assert len(exchanges) == 24
        # ZERO spurious AGY session rotations across all 24 turns.
        assert exchanges[0][0] is None
        assert all(passed is not None and passed == exchanges[0][1] for passed, _, _ in exchanges[1:])
        agy_row = long_mem.get_agy_session(ACCOUNT, CHAT)
        assert agy_row is not None and agy_row.conversation_id == exchanges[0][1]
        assert agy_row.turn_count == 24
        assert any(inject for inject, _ in plans), "active Soma must have injected candidates"
        assert len(set(fingerprints)) >= 3, "mood/body shifts should vary Soma fingerprints"
        active_decisions = [d for d in engine.get_recent_decisions(ACCOUNT) if d.mode == "active"]
        assert any(d.injected for d in active_decisions)
        assert any(GUIDANCE in prompt for _, _, prompt in exchanges)
        assert any(d.skip_reason == "repeated" for d in active_decisions)

        def last_private_conv():
            sess = long_mem.get_agy_session(ACCOUNT, CHAT)
            assert sess is not None
            return sess.conversation_id

        # Setting the identical persona text is NOT a real persona edit -> no rotation.
        before_conv = last_private_conv()
        settings.set_persona(settings.get_persona())
        await worker.process_one(replace(_task("chat", "继续保持这个对话"), message_id="same-persona"))
        assert last_private_conv() == before_conv
        assert long_mem.get_agy_session(ACCOUNT, CHAT).turn_count == 25

        # Explicit memory clear (/clear command) resets AGY binding and rotates.
        await worker.process_one(replace(_task("clear"), message_id="clear-cmd"))
        after_clear = long_mem.get_agy_session(ACCOUNT, CHAT)
        assert after_clear is None or after_clear.conversation_id != before_conv
        await worker.process_one(replace(_task("chat", "清空之后的第一句话"), message_id="after-clear"))
        cleared_conv = last_private_conv()
        assert cleared_conv != before_conv

        # Explicit short-term memory clear bumps clear generation and also rotates AGY.
        worker._memory.clear_chat(ACCOUNT, CHAT)
        await worker.process_one(replace(_task("chat", "短记忆也清过了"), message_id="after-mem-clear"))
        after_mem_clear = last_private_conv()
        assert after_mem_clear != cleared_conv

        # Persona switch (stable preset id change) rotates AGY session.
        settings.save_persona_preset("alt", "另一个稳定且明确不同的人格设定文本")
        settings.apply_persona_preset("alt")
        await worker.process_one(replace(_task("chat", "切角色后的第一句"), message_id="after-preset"))
        preset_conv = last_private_conv()
        assert preset_conv != after_mem_clear

        # Real persona text edit rotates AGY session.
        settings.set_persona("手动修改后的真实人设正文：温和、冷静、可靠。")
        await worker.process_one(replace(_task("chat", "改了人设后的第一句"), message_id="after-persona-edit"))
        edited_conv = last_private_conv()
        assert edited_conv not in (preset_conv, after_mem_clear)

        # Private / group / another private user sessions are mutually isolated.
        settings.apply_persona_preset("alt") if False else None
        await worker.process_one(group_task("群里也聊聊今天的心情", "g-1"))
        group_conv = long_mem.get_agy_session(ACCOUNT, f"group:{GROUP}").conversation_id
        await worker.process_one(replace(
            _task("chat", "另一个私聊用户的开场"),
            message_id="p2-1", target_id=OTHER_USER, sender_id=OTHER_USER,
        ))
        other_conv = long_mem.get_agy_session(ACCOUNT, f"private:{OTHER_USER}").conversation_id
        assert len({edited_conv, group_conv, other_conv}) == 3

        # Interleaved turns return to each chat's own session without cross-talk.
        await worker.process_one(group_task("继续刚才群里的话题", "g-2"))
        await worker.process_one(replace(_task("chat", "继续私聊话题"), message_id="p1-back"))
        assert long_mem.get_agy_session(ACCOUNT, f"group:{GROUP}").conversation_id == group_conv
        assert long_mem.get_agy_session(ACCOUNT, CHAT).conversation_id == edited_conv
    finally:
        await worker.stop()
        await agy.close()
        engine.stop()
        long_mem.close()
    assert not (root / "data").exists() and not (root / ".env").exists()


def test_s07_request_key_separates_soma_fingerprints():
    base = RequestKey(ACCOUNT, "private", USER, USER, "p", "ask", "m", "v1", "in", "media", ())
    keys = [
        base,
        replace(base, soma_fingerprint="000-平静-0"),
        replace(base, soma_fingerprint="100-开心-2"),
        replace(base, soma_fingerprint="011-疲倦-1"),
    ]
    assert len(set(keys)) == 4 and len({hash(k) for k in keys}) == 4


# --------------------------------------------------------------------- S08
def test_s08_shadow_candidate_history_and_record_decision(tmp_path):
    path = tmp_path / "s08.db"
    clock_time = [_local_ts(2026, 12, 14, 15, 0)]
    engine = SomaEngine(
        path, policy=SomaPolicy(mode="shadow"),
        clock=SomaClock(lambda: clock_time[0], lambda: clock_time[0]),
    )
    try:
        scope = _scope()
        gen, category = engine.on_user_input(
            scope, stable_event_id="sh-1", source_memory_id="sh-1",
            text=PROMPT, intent="emotional_venting",
        )
        assert isinstance(gen, int) and category
        snap = engine.snapshot(scope)
        assert snap.mode == "shadow" and snap.health.status == "ok"
        plan = engine.build_expression(
            snap, intent="emotional_venting", available_voice_emotions=("gentle", "happy"),
        )
        assert plan.inject is False and plan.guidance == "" and plan.estimated_tokens == 0
        assert plan.would_inject is True and plan.would_use_voice_hint == "gentle"
        assert plan.would_expression_tendency == "caring"
        assert plan.would_body_summary == "" and plan.would_relation_summary == ""
        assert plan.estimated_candidate_tokens == len(plan.candidate_guidance) * 2 > 0
        assert plan.actual_injected is False and plan.actual_tokens == 0
        assert plan.skip_reason == "shadow"

        # Seed Active history with a matching candidate: Shadow repeat logic must ignore it,
        # while Shadow's own commit populates ONLY _shadow_history.
        active_plan = engine.build_expression(replace(snap, mode="active"), intent="emotional_venting")
        assert active_plan.inject
        active_history = deque([active_plan], maxlen=3)
        engine._history[scope] = active_history
        assert engine.build_expression(
            snap, intent="emotional_venting", available_voice_emotions=("gentle",),
        ).would_inject is True

        assert engine._history[scope] is active_history and list(active_history) == [active_plan]
        assert engine.on_delivery_committed(
            scope, stable_event_id="sh-1", expected_generation=gen,
            delivery_status="partial", intent="emotional_venting", expression_plan=plan,
        )
        assert engine._shadow_history[scope]
        assert engine._history[scope] is active_history and list(active_history) == [active_plan]
        del engine._history[scope]
        record = engine.get_recent_decisions(ACCOUNT)[0]
        assert record.mode == "shadow" and record.delivery_result == "partial"
        assert record.intent == "emotional_venting" and record.skip_reason == "shadow"
        assert record.would_inject is True and record.injected is False
        assert record.estimated_tokens == 0 and record.actual_injected is False and record.actual_tokens == 0

        # Shadow repeat-suppression consults _shadow_history.
        snap2 = engine.snapshot(scope)
        repeated = engine.build_expression(
            snap2, intent="emotional_venting", available_voice_emotions=("gentle",),
        )
        assert repeated.skip_reason == "repeated" and repeated.would_inject is False
        assert repeated.inject is False

        # Active expression ignores Shadow history.
        active_snap = replace(snap2, mode="active")
        assert engine.build_expression(
            active_snap, intent="emotional_venting", available_voice_emotions=("gentle",),
        ).inject is True

        gen, _ = engine.on_user_input(scope, stable_event_id="sh-2", text=PROMPT,
                                      intent="emotional_venting")
        assert engine.on_delivery_committed(scope, stable_event_id="sh-2", expected_generation=gen,
                                             intent="emotional_venting", expression_plan=repeated)
        assert len(engine._shadow_history[scope]) == 2 and scope not in engine._history

        # record_decision preserves CARING intents and partial/shadow/unavailable markers.
        for i, (intent, delivery, skip) in enumerate((
            ("emotional_venting", "partial", "shadow"),
            ("comfort_seeking", "unavailable", "unavailable"),
            ("seeking_comfort", "ok", "unavailable"),
        )):
            engine.record_decision(SomaDecisionRecord(
                1700010000.0 + i, ACCOUNT, "default", "private", intent=intent,
                delivery_result=delivery, mode="shadow", skip_reason=skip, would_inject=True,
            ))
        recent = engine.get_recent_decisions(ACCOUNT)[:3]
        assert [(r.intent, r.delivery_result, r.skip_reason) for r in recent] == [
            ("seeking_comfort", "ok", "unavailable"),
            ("comfort_seeking", "unavailable", "unavailable"),
            ("emotional_venting", "partial", "shadow"),
        ]
    finally:
        engine.stop()


@pytest.mark.asyncio
async def test_s08_shadow_and_off_send_identical_external_calls(make_stack, tmp_path):
    class StickerBox:
        def has_any(self):
            return True

        def pick_from_any(self, categories, chat_key, random_fn=None):
            image = tmp_path / "sticker.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            return ("happy", image)

    off = make_stack("off", mode="off")
    shadow = make_stack("shadow", mode="shadow")
    for s in (off, shadow):
        s.settings.set_mode(ACCOUNT, "both")
        s.settings.set_sticker_settings(enabled=True, prob=1.0)
        s.transport.send_image = AsyncMock(return_value={"status": "ok", "retcode": 0})
        s.worker._stickers = StickerBox()
        s.worker._random = lambda: 0.0

    prompts = [PROMPT, "谢谢你哈哈", "早上好呀"]
    for idx, text in enumerate(prompts):
        await off.worker.process_one(replace(_task("chat", text), message_id=f"off-{idx}"))
        await shadow.worker.process_one(replace(_task("chat", text), message_id=f"sh-{idx}"))

    assert off.client.complete_with_meta.await_count == shadow.client.complete_with_meta.await_count == 3
    off_llm = [(c.args[0], c.args[1]) for c in off.client.complete_with_meta.await_args_list]
    sh_llm = [(c.args[0], c.args[1]) for c in shadow.client.complete_with_meta.await_args_list]
    assert off_llm == sh_llm
    assert off.tts.calls == shadow.tts.calls and off.tts.call_emotions == shadow.tts.call_emotions
    assert off.transport.sent_texts == shadow.transport.sent_texts
    assert len(off.transport.sent_voices) == len(shadow.transport.sent_voices) == 3
    assert off.transport.send_image.await_count == shadow.transport.send_image.await_count
    assert len(shadow.decisions()) == 3 and not off.decisions()
    for d in shadow.decisions():
        assert d.injected is False and d.estimated_tokens == 0
        assert d.actual_injected is False and d.actual_tokens == 0 and d.mode == "shadow"


# --------------------------------------------------------------------- S09
def test_s09_scoped_rollout_modes_precedence_and_summary(tmp_path):
    rollout = {"accounts": {}}
    allowed_users = {USER}
    allowed_groups = {GROUP}
    clock_time = [_local_ts(2026, 12, 14, 12, 0)]
    engine = SomaEngine(
        tmp_path / "s09.db", policy=SomaPolicy(mode="shadow"),
        clock=SomaClock(lambda: clock_time[0], lambda: clock_time[0]),
        rollout_provider=lambda: rollout,
        access_checker=lambda scope: (
            scope.scope_key.removeprefix("group:") in allowed_groups
            if scope.chat_type == "group"
            else scope.scope_key.removeprefix("private:") in allowed_users
        ),
    )
    try:
        p_user = _scope(CHAT, sender=USER)
        p_other = _scope(f"private:{OTHER_USER}", sender=OTHER_USER)
        p_group = _scope(f"group:{GROUP}", sender=GROUP_SENDER, chat_type="group")
        persona_scope = _scope("private:55555", persona="special", sender="55555")
        other_acct = _scope(CHAT, account="99999", sender=USER)

        # Global off overrides every rollout target.
        engine.update_policy({"mode": "off"})
        engine.update_rollout({"accounts": {ACCOUNT: {"active_private_users": [USER]}}})
        assert engine.effective_mode(p_user) == "off"
        assert engine.effective_scope_summary(ACCOUNT) == "当前 Soma 处于关闭状态。"

        # Global shadow + one private user active.
        engine.update_policy({"mode": "shadow"})
        engine.update_rollout({"accounts": {ACCOUNT: {"active_private_users": [USER]}}})
        assert engine.effective_mode(p_user) == "active"
        assert engine.effective_mode(p_other) == "shadow"
        assert "1 个私聊对象" in engine.effective_scope_summary(ACCOUNT)
        assert USER not in engine.effective_scope_summary(ACCOUNT)

        # Single persona active under shadow.
        engine.update_rollout({"accounts": {ACCOUNT: {"active_personas": ["special"]}}})
        assert engine.effective_mode(persona_scope) == "active"
        assert engine.effective_mode(p_user) == "shadow"

        # Single group active; group_state_enabled=False takes precedence over rollout.
        engine.update_rollout({"accounts": {ACCOUNT: {"active_groups": [GROUP]}}})
        assert engine.effective_mode(p_group) == "active"
        engine.update_policy({"group_state_enabled": False})
        assert engine.effective_mode(p_group) == "off"
        assert engine.effective_scope_summary(ACCOUNT).find("个群聊") == -1
        engine.update_policy({"group_state_enabled": True})

        # Global active with scoped rollout + fallback shadow.
        engine.update_policy({"mode": "active"})
        engine.update_rollout({"accounts": {ACCOUNT: {
            "active_private_users": [USER], "active_groups": [GROUP],
            "scope_mode": "scoped", "fallback_mode": "shadow",
        }}})
        assert engine.effective_mode(p_user) == "active"
        assert engine.effective_mode(p_group) == "active"
        assert engine.effective_mode(p_other) == "shadow"
        assert engine.effective_mode(other_acct) == "active"  # unconfigured account stays global
        summary = engine.effective_scope_summary(ACCOUNT)
        assert "正式启用" in summary and "影子模式" in summary and USER not in summary

        # Cross-account rollout isolation: ACCOUNT's targets never elevate 99999 in scoped mode.
        engine.update_rollout({"accounts": {
            "99999": {"scope_mode": "scoped", "fallback_mode": "off", "active_private_users": []},
        }})
        assert engine.effective_mode(other_acct) == "off"

        # Unauthorized user is NEVER elevated even if explicitly listed in active targets.
        engine.update_policy({"mode": "shadow"})
        engine.update_rollout({"accounts": {ACCOUNT: {"active_private_users": [OTHER_USER, USER]}}})
        assert engine.effective_mode(p_user) == "active"
        # Remove OTHER_USER from checker allowlist while it is in active_private_users.
        allowed_users.discard(OTHER_USER)
        assert engine.effective_mode(p_other) == "shadow"
        # Also in global active + scoped rollout, unauthorized target falls back rather than active.
        engine.update_policy({"mode": "active"})
        engine.update_rollout({"accounts": {ACCOUNT: {
            "active_private_users": [OTHER_USER], "scope_mode": "scoped", "fallback_mode": "off",
        }}})
        assert engine.effective_mode(p_other) == "off"
    finally:
        engine.stop()


@pytest.mark.asyncio
async def test_s09_midflight_rollout_change_invalidates_active_turn(make_stack):
    s = make_stack("midflight", mode="active")
    s.settings.set_mode(ACCOUNT, "text")
    s.settings.set_soma_rollout({"accounts": {ACCOUNT: {
        "active_private_users": [USER], "scope_mode": "scoped", "fallback_mode": "shadow",
    }}})
    initial_revision = s.engine.rollout_revision
    assert initial_revision == 1
    s.settings.set_soma_rollout(s.settings.get_soma_rollout())
    assert s.engine.rollout_revision == initial_revision
    started, gate = asyncio.Event(), asyncio.Event()

    async def slow_llm(*args, **kwargs):
        started.set()
        await gate.wait()
        return (REPLY, UsageReport(10, 5, 0, "actual"))

    s.client.complete_with_meta = AsyncMock(side_effect=slow_llm)
    scope = _scope()
    before_token = s.engine.generation_token(scope)
    task = asyncio.create_task(s.worker.process_one(_task("chat", PROMPT)))
    await asyncio.wait_for(started.wait(), 5)
    s.settings.set_soma_rollout({"accounts": {ACCOUNT: {
        "active_private_users": [], "scope_mode": "scoped", "fallback_mode": "shadow",
    }}})
    assert s.engine.rollout_revision == initial_revision + 1
    assert s.engine.generation_token(scope) != before_token
    gate.set()
    await asyncio.wait_for(task, 5)
    assert s.transport.sent_texts == []
    assert s.engine.list_relations(ACCOUNT, "default") == ()
    assert all(d.delivery_result != "ok" for d in s.decisions())


def test_s09_invalid_timezone_does_not_brick_unrelated_settings_and_repairs(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "account_modes": {}, "persona": "原始人设",
        "soma_policy": {"mode": "shadow", "timezone": "Invalid/Broken_TZ", "daily_jitter_minutes": 12},
    }), encoding="utf-8")
    settings = AccountSettingsStore(path)
    assert settings.soma_policy_invalid is True
    policy = settings.get_soma_policy()
    assert policy["mode"] == "shadow" and policy["daily_jitter_minutes"] == 12
    assert policy["timezone"] == "Asia/Shanghai"  # invalid field dropped during salvage

    # Unrelated settings writes succeed despite the persisted bad timezone.
    settings.set_mode(ACCOUNT, "text")
    settings.set_persona("无关人设修改仍然可以保存")
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["account_modes"][ACCOUNT] == "text"
    assert "Invalid/Broken_TZ" not in path.read_text(encoding="utf-8")

    # Explicit repair and clean reload.
    repaired = settings.set_soma_policy({"timezone": "UTC"})
    assert repaired["timezone"] == "UTC" and repaired["mode"] == "shadow"
    assert settings.soma_policy_invalid is False
    reloaded = AccountSettingsStore(path)
    assert reloaded.soma_policy_invalid is False
    assert reloaded.get_soma_policy()["timezone"] == "UTC"
    assert reloaded.get_soma_policy()["mode"] == "shadow"


# --------------------------------------------------------------------- S10
def test_s10_live_decayed_relations_match_snapshot_zero_writes(tmp_path):
    t0 = _local_ts(2026, 12, 13, 23, 30)  # already near midnight; +6h crosses day boundary
    clock_time = [t0]
    path = tmp_path / "s10.db"
    engine = SomaEngine(
        path, policy=SomaPolicy(mode="active"),
        clock=SomaClock(lambda: clock_time[0], lambda: clock_time[0]),
    )
    scope = _scope()
    try:
        gen, category = engine.on_user_input(
            scope, stable_event_id="hurt-1", source_memory_id="hurt-1",
            text="你真笨", intent="casual_chat",
        )
        assert category == "negative_feedback"
        assert engine.on_delivery_committed(scope, stable_event_id="hurt-1", expected_generation=gen)
        stored = engine.store.get_relation(ACCOUNT, "default", scope.target_key)
        assert stored is not None and abs(stored.hurt - 4.0) < 1e-9

        engine.stop()
        engine = SomaEngine(
            path, policy=SomaPolicy(mode="active"),
            clock=SomaClock(lambda: clock_time[0], lambda: clock_time[0]),
        )
        for hours in (6, 24, 30):  # cross-day, day+6h, rollback below
            if hours != 30:
                clock_time[0] = t0 + hours * 3600
            else:
                clock_time[0] = t0 + 3600  # clock rollback (before last check)
            raw_before = engine.store.get_relation(ACCOUNT, "default", scope.target_key)
            raw_bytes = path.read_bytes()
            with engine.store.read_transaction() as db:
                before_changes = db.total_changes
                revision_before = db.execute(
                    "SELECT value FROM soma_meta WHERE key LIKE '%relations%'").fetchone()
            snap = engine.snapshot(scope, advance=False)
            total, items, page_rev = engine.admin_relation_page(
                ACCOUNT, "default", chat_type="", search="", page=1, page_size=20,
            )
            listed = engine.list_relations(ACCOUNT, "default")
            assert total == 1 and len(items) == len(listed) == 1
            expected = engine.snapshot(scope, advance=False).relation
            for got in (items[0], listed[0]):
                assert got == expected
                assert got.hurt == snap.relation.hurt
                assert got.revision == raw_before.revision == snap.relation.revision
            assert page_rev == page_rev and revision_before is not None
            with engine.store.read_transaction() as db:
                assert db.total_changes == before_changes  # ZERO DB writes
            assert engine.store.get_relation(ACCOUNT, "default", scope.target_key) == raw_before
            assert path.read_bytes() == raw_bytes
            if hours in (6, 24):
                expected_hurt = round(4 * (2 ** (-(hours * 3600) / 21600)), 5)
                assert items[0].hurt == expected_hurt
    finally:
        engine.stop()


# --------------------------------------------------------------------- S11
def test_s11_interaction_stats_cooldown_cap_and_idempotency(tmp_path):
    t0 = _local_ts(2026, 12, 13, 6, 0)
    clock_time = [t0]
    engine = SomaEngine(
        tmp_path / "s11.db", policy=SomaPolicy(mode="active", relation_speed=2.0),
        clock=SomaClock(lambda: clock_time[0], lambda: clock_time[0]),
    )
    scope = _scope()
    seq = [0]

    def deliver(text="谢谢"):
        seq[0] += 1
        eid = f"ev-{seq[0]}"
        gen, cat = engine.on_user_input(
            scope, stable_event_id=eid, source_memory_id=eid, text=text, intent="casual_chat",
        )
        assert cat == "gratitude" and engine.on_delivery_committed(
            scope, stable_event_id=eid, expected_generation=gen, intent="casual_chat",
        )
        return eid, gen

    try:
        e1, g1 = deliver()
        r1 = engine.store.get_relation(ACCOUNT, "default", scope.target_key)
        assert r1.interaction_count == r1.scored_count == 1 and r1.last_interaction == t0

        # 10s later: inside cooldown -> stats update, score/scored_count do NOT.
        clock_time[0] = t0 + 10
        deliver()
        r2 = engine.store.get_relation(ACCOUNT, "default", scope.target_key)
        assert r2.interaction_count == 2 and r2.scored_count == 1
        assert r2.last_interaction == t0 + 10
        assert r2.daily_gain == r1.daily_gain and r2.familiarity == r1.familiarity
        assert r2.cooldowns["gratitude"] == r1.cooldowns["gratitude"]  # cooldown not extended

        # Exactly 120s boundary: cooldown expires -> score applies again.
        clock_time[0] = t0 + 120
        deliver()
        r3 = engine.store.get_relation(ACCOUNT, "default", scope.target_key)
        assert r3.interaction_count == 3 and r3.scored_count == 2 and r3.last_interaction == t0 + 120

        # Drive daily positive gain to the cap (4.0 with relation_speed=2).
        clock_time[0] = t0 + 240
        while engine.store.get_relation(ACCOUNT, "default", scope.target_key).daily_gain < 4.0:
            clock_time[0] += 121
            deliver()
        capped = engine.store.get_relation(ACCOUNT, "default", scope.target_key)
        assert capped.daily_gain == 4.0
        # After hitting cap: next distinct delivery at 10s and after cooldown updates stats
        # and last_interaction but never scored_count or positive relation gains.
        clock_time[0] += 10
        deliver()
        over = engine.store.get_relation(ACCOUNT, "default", scope.target_key)
        assert over.interaction_count == capped.interaction_count + 1
        assert over.last_interaction == clock_time[0]
        assert over.scored_count == capped.scored_count
        assert over.familiarity == capped.familiarity and over.trust == capped.trust
        assert over.closeness == capped.closeness

        # Duplicate replay is strictly idempotent (no double increment, no revision bump).
        replay = engine.on_delivery_committed(
            scope, stable_event_id=e1, expected_generation=g1,
        )
        assert replay is False
        assert engine.store.get_relation(ACCOUNT, "default", scope.target_key) == over
        input_count = len(engine.store.list_contributions(ACCOUNT))
        engine.on_user_input(scope, stable_event_id=e1, source_memory_id=e1, text="谢谢", intent="casual_chat")
        assert len(engine.store.list_contributions(ACCOUNT)) == input_count

        # Cross-day natural-date reset: stats and score both advance again next day.
        clock_time[0] = _local_ts(2026, 12, 14, 8, 0)
        deliver()
        next_day = engine.store.get_relation(ACCOUNT, "default", scope.target_key)
        assert next_day.interaction_count == over.interaction_count + 1
        assert next_day.scored_count == over.scored_count + 1
        assert next_day.daily_date == "2026-12-14" and next_day.last_interaction == clock_time[0]
    finally:
        engine.stop()


# --------------------------------------------------------------------- S12
def test_s12_exact_nonce42_midnight_and_restart_continuity(tmp_path):
    path = tmp_path / "s12.db"
    start = _local_ts(2026, 12, 13, 12, 0)
    clock_time = [start]
    engine = SomaEngine(
        path, policy=SomaPolicy(mode="active"),
        clock=SomaClock(lambda: clock_time[0], lambda: clock_time[0]),
    )
    scope = SomaScope("1", "default", "private:77", "77")
    try:
        gen, _ = engine.on_user_input(scope, stable_event_id="init", text="你好", intent="greeting")
        assert gen
        for _ in range(42):
            engine.regenerate_today_rhythm("1", "default")
        saved13 = engine.store.get_persona("1", "default")
        assert saved13.rhythm.date_key == "2026-12-13" and saved13.rhythm.nonce == 42
        bed13 = saved13.rhythm.sleep_minute
        default_next = RhythmEngine(SomaPolicy()).plan_for("1", "default", "2026-12-14")
        assert default_next.previous_sleep_minute != bed13  # exact repro distinguishes nonce=0

        # Restart preserves regenerated today's plan.
        engine.stop()
        engine = SomaEngine(
            path, policy=SomaPolicy(mode="active"),
            clock=SomaClock(lambda: clock_time[0], lambda: clock_time[0]),
        )
        persisted_view, _, _ = engine.admin_status(scope)
        assert persisted_view.rhythm_plan.nonce == 42
        assert persisted_view.rhythm_plan.sleep_minute == bed13
        assert engine.store.get_persona("1", "default").revision == saved13.revision

        # Cross Sunday midnight into Monday: inherits exact regenerated bedtime, not default.
        clock_time[0] = _local_ts(2026, 12, 14, 8, 30)
        rolled_view = engine.snapshot(scope).rhythm_plan
        assert rolled_view.date_key == "2026-12-14" and rolled_view.is_weekend is False
        assert rolled_view.previous_sleep_minute == bed13 % 1440
        assert rolled_view.previous_sleep_minute != default_next.previous_sleep_minute
        assert rolled_view.nonce == 42
    finally:
        engine.stop()


def test_s12_fri_sat_dst_timezone_and_unrelated_policy_update(tmp_path):
    t_fri = _local_ts(2026, 12, 11, 22, 0)
    clock_time = [t_fri]
    engine = SomaEngine(
        tmp_path / "s12b.db", policy=SomaPolicy(mode="active"),
        clock=SomaClock(lambda: clock_time[0], lambda: clock_time[0]),
    )
    scope = SomaScope("1", "default", "private:77", "77")
    try:
        engine.on_user_input(scope, stable_event_id="fri", text="你好", intent="greeting")
        regen = engine.regenerate_today_rhythm("1", "default")
        assert regen.rhythm.nonce == 1
        # #15: unrelated non-rhythm policy update neither regenerates rhythm nor bumps revision.
        before_policy_update = engine.store.get_persona("1", "default")
        for patch in ({"emotion_sensitivity": 1.1}, {"inject_enabled": False}, {"relation_speed": 1.4}):
            engine.update_policy(patch)
        after_policy_update = engine.store.get_persona("1", "default")
        assert after_policy_update == before_policy_update
        assert after_policy_update.revision == before_policy_update.revision

        # Fri -> Sat keeps Friday's regenerated bedtime and flips weekend schedule.
        clock_time[0] = _local_ts(2026, 12, 12, 7, 0)
        sat = engine.snapshot(scope).rhythm_plan
        assert sat.date_key == "2026-12-12" and sat.is_weekend is True
        assert sat.previous_sleep_minute == regen.rhythm.sleep_minute

        # Timezone switch updates persisted plan timezone and stays coherent.
        engine.update_policy({"timezone": "UTC"})
        utc_state = engine.store.get_persona("1", "default")
        assert utc_state.rhythm.timezone == "UTC"
        # 07:00 Shanghai is still 23:00 Friday in UTC.
        assert utc_state.rhythm.date_key == "2026-12-11" and not utc_state.rhythm.is_weekend
        assert utc_state.rhythm.nonce == regen.rhythm.nonce
        clock_time[0] = _local_ts(2026, 12, 12, 0, 0, tz="UTC")
        engine.on_user_input(scope, stable_event_id="utc-midnight", text="你好", intent="greeting")
        utc_state = engine.store.get_persona("1", "default")
        assert utc_state.rhythm.date_key == "2026-12-12" and utc_state.rhythm.is_weekend

        # Switch to America/New_York across spring-forward DST boundary (2026-03-08).
        clock_time[0] = _local_ts(2026, 3, 7, 22, 0, tz="America/New_York")
        engine.update_policy({"timezone": "America/New_York"})
        ny_state = engine.store.get_persona("1", "default")
        clock_time[0] = _local_ts(2026, 3, 8, 7, 0, tz="America/New_York")
        snap = engine.snapshot(scope)
        assert snap.rhythm_plan.timezone == "America/New_York"
        assert snap.rhythm_plan.date_key == "2026-03-08" and snap.rhythm_plan.is_weekend is True
        assert snap.next_transition_at > clock_time[0]
        assert ny_state.rhythm.date_key == "2026-03-07"
        assert snap.rhythm_plan.nonce == ny_state.rhythm.nonce == regen.rhythm.nonce
    finally:
        engine.stop()


# --------------------------------------------------------------------- S13
@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "all_failed", "all_uncertain", "bubble2_uncertain", "voice_uncertain",
    "tts_fallback", "multi_bubble_ok", "text_voice_ok", "cancel_after_core_reset",
    "sticker_only",
])
async def test_s13_partial_delivery_nine_cases(make_stack, case, monkeypatch):
    s = make_stack(f"s13-{case}", mode="active")
    text_mode = case not in ("text_voice_ok", "voice_uncertain", "tts_fallback")
    mode = "voice" if case == "tts_fallback" else ("text" if text_mode else "both")
    multi = case in ("all_failed", "all_uncertain", "bubble2_uncertain", "multi_bubble_ok",
                     "cancel_after_core_reset")
    s.settings.set_mode(ACCOUNT, mode, multi_bubble_enabled=multi)
    if multi:
        s.settings.set_dialogue_policy({"mode": "natural", "multi_bubble_preference": "conversational"})

    commit = Mock(wraps=s.engine.on_delivery_committed)
    monkeypatch.setattr(s.engine, "on_delivery_committed", commit)
    scope = SomaScope(ACCOUNT, "default", CHAT, USER)

    def receipt_ok():
        return {"status": "ok", "retcode": 0, "data": {"message_id": "m-ok"}}

    if case == "all_failed":
        s.transport.send_text = AsyncMock(side_effect=OneBotSendError("send failed"))
        expected = "failed"
    elif case == "all_uncertain":
        s.transport.send_text = AsyncMock(side_effect=OneBotUncertainSendError("receipt timeout"))
        expected = "uncertain"
    elif case == "bubble2_uncertain":
        original_send = s.transport.send_text

        async def lose_second_receipt(*args, **kwargs):
            receipt = await original_send(*args, **kwargs)
            if len(s.transport.sent_texts) == 2:
                raise OneBotUncertainSendError("lost")
            return receipt

        s.transport.send_text = lose_second_receipt
        expected = "partial"
    elif case == "voice_uncertain":
        s.transport.raise_uncertain_on_voice = True
        expected = "partial"
    elif case == "tts_fallback":
        s.tts.synthesize = AsyncMock(side_effect=TTSError("offline", reason="connection"))
        expected = "fallback_text"
    elif case in ("multi_bubble_ok", "text_voice_ok"):
        expected = "ok"
    elif case == "cancel_after_core_reset":
        original_send = s.transport.send_text
        calls = 0

        async def send_then_reset(*args, **kwargs):
            nonlocal calls
            calls += 1
            result = await original_send(*args, **kwargs)
            if calls == 1:
                s.engine.reset_persona_state(ACCOUNT, "default")
            return result

        s.transport.send_text = AsyncMock(side_effect=send_then_reset)
        expected = "cancelled"
    else:  # sticker_only: sticker succeeds, core text/voice never delivered
        async def no_core_text(*args, **kwargs):
            raise OneBotSendError("core text failed")

        s.transport.send_text = AsyncMock(side_effect=no_core_text)
        image = s.root / "only.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        s.worker._stickers = SimpleNamespace(
            has_any=lambda: True, available_categories=lambda: ("happy",),
            pick_from_any=lambda *a, **kw: ("happy", image),
        )
        s.transport.send_image = AsyncMock(return_value=receipt_ok())
        s.settings.set_sticker_settings(enabled=True, prob=1.0)

    task = _task("chat", PROMPT)
    await s.worker.process_one(task)
    if case == "sticker_only":
        # Force the sticker outcome explicitly through a prepared SomaTurn to isolate
        # sticker-only bookkeeping from core failure ordering.
        assert not commit.called
        # Build a turn that only delivered a sticker and no core bubble.
        s2 = make_stack("s13-sticker-unit", mode="active")
        g, _ = s2.engine.on_user_input(
            scope, stable_event_id="stk-1", source_memory_id="stk-1", text="你好", intent="greeting",
        )
        turn = SomaTurn(
            scope, "stk-1", g, "active", s2.engine.policy_revision, "greeting",
            SomaExpressionPlan(), True, lambda: True,
            any_sticker_delivered=True,
        )
        s2.worker._finish_soma(replace(_task("chat", "你好"), message_id="stk-1"), turn)
        assert s2.engine.list_relations(ACCOUNT, "default") == ()
        assert s2.engine.store.input_event(scope, "stk-1") is None
        assert all(d.delivery_result != "partial" for d in s2.decisions())
        return

    if case == "tts_fallback":
        assert len(s.transport.sent_texts) == 1 and not s.transport.sent_voices
    if case in ("bubble2_uncertain", "multi_bubble_ok"):
        assert len(s.transport.sent_texts) > 1, "test reply must split into multiple bubbles"
    success = expected in ("ok", "fallback_text", "partial")
    assert commit.call_count == int(success), (case, [c.kwargs for c in commit.call_args_list])
    if success:
        assert commit.call_args.kwargs["delivery_status"] == expected
    records = s.decisions()
    assert len(records) == 1 and records[0].delivery_result == expected
    relations = s.engine.list_relations(ACCOUNT, "default")
    assert len(relations) == int(success)
    if success:
        assert relations[0].interaction_count == 1  # single commit per turn
        assert s.engine.store.input_event(scope, task.message_id) is not None
    else:
        assert s.engine.store.input_event(scope, task.message_id) is None  # pending released
    if case == "cancel_after_core_reset":
        assert s.transport.sent_texts and s.engine.list_relations(ACCOUNT, "default") == ()


@pytest.mark.asyncio
async def test_s13_uncertain_voice_only_never_resends_text(make_stack):
    s = make_stack("s13-voice-only")
    s.settings.set_mode(ACCOUNT, "voice")
    s.transport.raise_uncertain_on_voice = True
    task = _task("chat", PROMPT)
    await s.worker.process_one(task)
    assert s.transport.sent_texts == []
    record, = s.decisions()
    assert record.delivery_result == "uncertain"
    assert not s.engine.list_relations(ACCOUNT, "default")
    assert s.engine.store.input_event(_scope(), task.message_id) is None


@pytest.mark.asyncio
async def test_s13_cancel_after_core_commits_only_if_still_valid(make_stack, monkeypatch):
    s = make_stack("s13-cancel-valid", mode="active")
    s.settings.set_mode(ACCOUNT, "text", multi_bubble_enabled=True)
    s.settings.set_dialogue_policy({"mode": "natural", "multi_bubble_preference": "conversational"})
    commit = Mock(wraps=s.engine.on_delivery_committed)
    monkeypatch.setattr(s.engine, "on_delivery_committed", commit)
    original_send = s.transport.send_text
    calls = 0

    async def send_then_mode_version_change(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = await original_send(*args, **kwargs)
        if calls == 1:
            # Changes host mode_version (cancels subsequent bubbles) without resetting Soma.
            s.settings.set_mode(ACCOUNT, "voice")
        return result

    s.transport.send_text = AsyncMock(side_effect=send_then_mode_version_change)
    await s.worker.process_one(_task("chat", PROMPT))
    # Soma state/generation/persona/session are all still valid -> partial commit once.
    assert commit.call_count == 1 and commit.call_args.kwargs["delivery_status"] == "partial"
    assert len(s.decisions()) == 1 and s.decisions()[0].delivery_result == "partial"
    assert len(s.engine.list_relations(ACCOUNT, "default")) == 1


# --------------------------------------------------------------------- S14
def test_s14_cleanup_protects_pending_prunes_stale_and_preserves_relations(tmp_path):
    now = _local_ts(2026, 12, 14, 12, 0)
    clock_time = [now]
    path = tmp_path / "s14.db"
    engine = SomaEngine(
        path, policy=SomaPolicy(mode="active"),
        clock=SomaClock(lambda: clock_time[0], lambda: clock_time[0]),
    )
    try:
        old = now - 40 * 86400
        # Old undelivered pending input (way past 30d cutoff) MUST survive cleanup.
        old_pending = _scope("private:oldpending", sender="oldpending")
        with engine.store.transaction():
            engine.store.save_persona(engine._new(old_pending.persona_key, old))
            engine.store.record_event(old_pending, "input", "ancient-pending", "normal_chat", old, "mem-old")
            engine.store.save_chat(old_pending, ChatMood(updated_at=now - 20 * 86400))
        # Recent pending input protected too.
        clock_time[0] = now - 3600
        gen_r, _ = engine.on_user_input(
            _scope("private:recentp", sender="recentp"), stable_event_id="recent-p",
            text="你好", intent="greeting",
        )
        assert gen_r

        # 45 old delivered pairs and invalidated rows to exercise multi-batch deletion.
        with engine.store.transaction():
            for i in range(45):
                scope = _scope(f"private:u{i}", sender=f"u{i}")
                engine.store.record_event(scope, "input", f"old-{i}", "normal_chat", old + i, f"m{i}")
                engine.store.record_event(scope, "delivery", f"old-{i}", "normal_chat", old + i + 1, f"m{i}")
                if i % 2 == 0:
                    engine.store.save_chat(scope, ChatMood(updated_at=now - 20 * 86400))  # neutral stale
                else:
                    engine.store.save_chat(
                        scope, ChatMood(valence_offset=-12, updated_at=now - 20 * 86400))
            fresh_scope = _scope("private:fresh", sender="fresh")
            engine.store.save_chat(fresh_scope, ChatMood(updated_at=now - 2 * 86400))
            # Old persistent relation must never be pruned.
            engine.store.save_relation(ACCOUNT, "default", RelationState(
                target_key="private:oldrel", chat_type="private", familiarity=33,
                updated_at=old, last_interaction=old,
            ))

        engine.store.cleanup(now, limit=10000, batch_size=17)
        assert engine.store.input_event(old_pending, "ancient-pending") is not None
        assert engine.store.input_event(_scope("private:recentp", sender="recentp"), "recent-p") is not None
        with engine.store.read_transaction() as db:
            old_events = db.execute(
                "SELECT count(*) FROM soma_events WHERE scope_key LIKE 'private:u%' AND created_at<?",
                (now - 30 * 86400,),
            ).fetchone()[0]
            stale_neutral = db.execute(
                "SELECT count(*) FROM soma_chat_states WHERE scope_key LIKE 'private:u%' "
                "AND valence_offset=0 AND updated_at<?", (now - 14 * 86400,),
            ).fetchone()[0]
        assert old_events == 0
        engine.store.cleanup(now, limit=1, batch_size=1)
        assert engine.store.input_event(old_pending, "ancient-pending") is not None
        assert engine.store.input_event(_scope("private:recentp", sender="recentp"), "recent-p") is not None
        assert stale_neutral == 0
        assert engine.store.get_chat(_scope("private:u1", sender="u1")) is not None  # non-neutral kept
        assert engine.store.get_chat(fresh_scope) is not None  # fresh neutral kept
        assert engine.store.get_relation(ACCOUNT, "default", "private:oldrel") is not None

        # Soma_relations also survives maintenance tick cleanup cycles.
        engine._cleanup_at = None
        engine.tick_once()
        assert engine.store.get_relation(ACCOUNT, "default", "private:oldrel") is not None
    finally:
        engine.stop()


def test_s14_tick_noop_index_and_health_counts(tmp_path, monkeypatch):
    t0 = _local_ts(2026, 12, 14, 10, 0)
    clock_time = [t0]
    engine = SomaEngine(
        tmp_path / "s14h.db", policy=SomaPolicy(mode="active"),
        clock=SomaClock(lambda: clock_time[0], lambda: clock_time[0]),
    )
    try:
        active_scope = _scope(CHAT)
        g, _ = engine.on_user_input(active_scope, stable_event_id="h1", text="你好", intent="greeting")
        assert engine.on_delivery_committed(active_scope, stable_event_id="h1", expected_generation=g)
        dormant = _scope("private:dormant", sender="dormant", persona="dormant")
        engine.on_user_input(dormant, stable_event_id="d1", text="你好", intent="greeting")
        pending = _scope("private:pending", sender="pending", persona="pending")
        engine.on_user_input(pending, stable_event_id="p1", text="你好", intent="greeting")

        with engine.store.read_transaction() as db:
            cols = tuple(row[2] for row in db.execute(
                "PRAGMA index_info(soma_relation_recent)").fetchall())
        assert cols[:3] == ("account_id", "persona_id", "chat_type") and cols[3] == "last_interaction"
        assert engine.store.schema_report()["ok"] is True

        saves = []
        original_save = engine.store.save_persona
        monkeypatch.setattr(engine.store, "save_persona", lambda state, **kw: (saves.append(state.key), original_save(state, **kw))[1])
        clock_time[0] = t0 + 30  # active unchanged (<300s) and dormant both skip writes
        engine.tick_once()
        assert saves == []

        # Dormant persona (>3600s since last activity) is skipped even after long elapsed time.
        clock_time[0] = t0 + 7200
        engine.tick_once()
        assert dormant.persona_key not in saves
        # Health counts accurately describe rows after cleanup/tick.
        h = engine.health()
        counts = engine.store.resource_counts()
        assert h.status == "ok" and h.db_ok is True
        assert (h.persona_count, h.relation_count, h.pending_events, h.chat_state_count, h.event_count) == counts[:5]
        assert h.chat_state_count >= 3 and h.persona_count >= 3 and h.relation_count >= 1
        ah = engine.admin_health(ACCOUNT)
        assert ah.persona_count == engine.store.resource_counts(ACCOUNT)[0] == 3
        engine.on_user_input(_scope("private:extra", sender="extra"), stable_event_id="x1",
                             text="你好", intent="greeting")
        assert engine.health().persona_count == engine.admin_health(ACCOUNT).persona_count == 3
        assert engine.health().chat_state_count == 4
    finally:
        engine.stop()


# --------------------------------------------------------------------- S15
@pytest.mark.asyncio
async def test_s15_unified_memory_deletion_chat_and_admin_and_empty_source(make_stack, tmp_path):
    s = make_stack("s15-memory", mode="active")
    long_mem = LongTermMemoryStore(s.cfg.long_memory_file)
    s.worker._long_memory = long_mem
    s.worker._config = replace(s.cfg, long_memory_enabled=True, admin_token="soma-test-key")
    admin = AdminServer(s.worker._config, s.settings, s.transport, s.worker, soma_engine=s.engine)
    scope = SomaScope(ACCOUNT, "default", CHAT, USER)

    def soma_input(eid):
        gen, cat = s.engine.on_user_input(
            scope, stable_event_id=eid, source_memory_id=eid, text="谢谢你", intent="gratitude",
        )
        assert cat and s.engine.store.input_event(scope, eid) is not None
        return gen

    try:
        # Two distinct OneBot evidence events merged onto one fact.
        f1 = long_mem.add_fact(
            ACCOUNT, CHAT, "我喜欢周末去公园散步", speaker_id=USER, subject_id=USER,
            event_id="onebot-evt-A", source="manual",
        )
        f1b = long_mem.add_fact(
            ACCOUNT, CHAT, "我喜欢周末去公园散步", speaker_id=USER, subject_id=USER,
            event_id="onebot-evt-B", source="manual",
        )
        assert f1 is not None and f1b is not None and f1b.id == f1.id
        evidence = long_mem.evidence_event_ids(ACCOUNT, f1.id)
        assert evidence == ["onebot-evt-A", "onebot-evt-B"]
        for eid in evidence:
            soma_input(eid)
        soma_input(str(f1.id))       # decoy matching integer fact.id, never an evidence id
        soma_input("unrelated-keep")

        # 1) Chat command deletion invalidates every evidence event ID identically.
        await s.worker.process_one(replace(_task("chat", f"忘记 #{f1.id}"), message_id="cmd-forget-1"))
        assert all(s.engine.store.input_event(scope, eid) is None for eid in evidence)
        assert s.engine.store.input_event(scope, str(f1.id)) is not None
        assert s.engine.store.input_event(scope, "unrelated-keep") is not None

        # 2) Admin API deletion also invalidates all evidence IDs, never fact.id.
        f2 = long_mem.add_fact(
            ACCOUNT, CHAT, "我对花生过敏需要避开", speaker_id=USER, subject_id=USER,
            event_id="onebot-allergy-1", source="manual",
        )
        f2b = long_mem.add_fact(
            ACCOUNT, CHAT, "我对花生过敏需要避开", speaker_id=USER, subject_id=USER,
            event_id="onebot-allergy-2", source="manual",
        )
        assert f2 is not None and f2b is not None and f2b.id == f2.id
        for eid in ("onebot-allergy-1", "onebot-allergy-2", str(f2.id)):
            soma_input(eid)
        async with TestClient(TestServer(admin.app)) as client:
            resp = await client.post(
                "/api/long-memory/delete", headers={**AUTH, "X-Memory-Account": ACCOUNT},
                json={"id": f2.id, "revision": f2b.revision},
            )
            assert resp.status == 200, await resp.text()

            # 3) Legacy single-memory delete with empty source_memory_id must NOT wipe chat scope.
            s.worker.memory.append_turn(ACCOUNT, CHAT, "旧格式消息", "旧回复")  # no source_memory_id
            snap_msgs, revision = s.worker.memory.session_snapshot(ACCOUNT, CHAT)
            stored = json.loads(s.cfg.memory_file.read_text(encoding="utf-8"))["sessions"]
            assert "source_memory_id" not in stored[f"{ACCOUNT}:{CHAT}"][-2]
            resp = await client.post(
                "/api/memory/delete-item", headers=AUTH,
                json={"chat_key": CHAT, "index": len(snap_msgs) - 2, "revision": revision},
            )
            assert resp.status == 200, await resp.text()

        assert s.engine.store.input_event(scope, "onebot-allergy-1") is None
        assert s.engine.store.input_event(scope, "onebot-allergy-2") is None
        assert s.engine.store.input_event(scope, str(f2.id)) is not None
        assert s.engine.store.input_event(scope, str(f1.id)) is not None
        assert s.engine.store.input_event(scope, "unrelated-keep") is not None
    finally:
        long_mem.close()


@pytest.mark.asyncio
async def test_s15_forward_reply_quote_flags_and_thanks_laughter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "s15-flags"
    s = _build_stack(root, mode="active", group_other_cooldown_sec=0)
    s.settings.set_mode(ACCOUNT, "text")
    SESSION = s.transport.session_state
    enqueued = []

    async def capture(task):
        enqueued.append(task)
        return True

    async def fetch_forward(fid):
        return {
            "self_id": ACCOUNT, "message_type": "group", "group_id": int(GROUP),
            "messages": [
                {"sender": {"nickname": "A", "user_id": 1}, "message": [{"type": "text", "data": {"text": "周六去爬山"}}]},
                {"sender": {"nickname": "B", "user_id": 2}, "message": [{"type": "text", "data": {"text": "算我一个"}}]},
            ],
        }

    handler = MessageHandler(
        s.cfg, capture, MessageDeduplicator(), settings=s.settings,
        fetch_forward_msg=fetch_forward,
    )
    handler._seen_msg_index[(ACCOUNT, "group", GROUP, "orig-1")] = (ACCOUNT, "我刚才说的话", ())
    try:
        # Direct group forward carrying @bot flag.
        fwd_event = {
            "post_type": "message", "message_type": "group", "self_id": ACCOUNT,
            "user_id": GROUP_SENDER, "group_id": int(GROUP), "message_id": "fwd-msg-1",
            "message": [
                {"type": "at", "data": {"qq": ACCOUNT}},
                {"type": "forward", "data": {"id": "fwd-1"}},
            ],
        }
        assert await handler.handle_event(fwd_event, SESSION) is True
        fwd_task = enqueued[-1]
        assert fwd_task.is_forwarded is True and fwd_task.chat_type == "group"

        # Group reply-with-text: has_quote=True, is_quote_only=False, text itself negative.
        reply_event = {
            "post_type": "message", "message_type": "group", "self_id": ACCOUNT,
            "user_id": GROUP_SENDER, "group_id": int(GROUP), "message_id": "reply-msg-1",
            "message": [
                {"type": "reply", "data": {"id": "orig-1"}},
                {"type": "text", "data": {"text": "你真笨"}},
            ],
        }
        assert await handler.handle_event(reply_event, SESSION) is True
        reply_task = enqueued[-1]
        assert reply_task.has_quote is True and reply_task.is_quote_only is False
        assert "你真笨" in reply_task.argument

        # Run through Soma engine directly as Worker does (plus full worker check below).
        g_fwd, cat_fwd = s.engine.on_user_input(
            SomaScope(ACCOUNT, "default", fwd_task.chat_key, fwd_task.sender_id, "group"),
            stable_event_id=fwd_task.message_id, text=fwd_task.argument,
            intent="casual_chat", is_quoted=fwd_task.is_quote_only or fwd_task.has_quote,
            is_forwarded=fwd_task.is_forwarded,
        )
        assert (g_fwd, cat_fwd) == (0, "")
        await s.worker.process_one(reply_task)
        group_scope = SomaScope(ACCOUNT, "default", reply_task.chat_key, GROUP_SENDER, "group")
        assert s.engine.store.input_event(group_scope, reply_task.message_id) is None
        assert s.engine.store.get_chat(group_scope) is None or s.engine.store.get_chat(group_scope).tension_offset == 0

        # Control: non-quoted negative text in group DOES score (filter isn't blanket-disabling groups).
        plain_group = replace(reply_task, message_id="plain-neg-1", has_quote=False, is_quote_only=False)
        await s.worker.process_one(plain_group)
        assert s.engine.store.input_event(group_scope, "plain-neg-1") is not None

        # Direct classifier flag checks including has_quote kwarg support.
        assert HeartEngine.classify("你真笨", is_forwarded=True) == ""
        assert HeartEngine.classify("你真笨", is_quoted=True) == ""
        assert HeartEngine.classify("你真笨", has_quote=True) == ""

        # "谢谢你哈哈" is genuine gratitude, never dropped by the joke/laughter regex.
        assert HeartEngine.classify("谢谢你哈哈", "gratitude") == "gratitude"
        scope = SomaScope(ACCOUNT, "default", CHAT, USER)
        gen, cat = s.engine.on_user_input(
            scope, stable_event_id="thanks-lol", source_memory_id="thanks-lol", text="谢谢你哈哈", intent="casual_chat",
        )
        assert cat == "gratitude" and gen
        assert tuple(s.engine.store.input_event(scope, "thanks-lol")) == ("gratitude", "thanks-lol")
    finally:
        await s.worker.stop()
        await s.runtime.close()
        s.engine.stop()
    assert not (root / "data").exists() and not (root / ".env").exists()
