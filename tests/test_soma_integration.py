"""Offline integration of Soma with production settings, runtime and delivery."""
import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg, _task
from qq_voice_bridge._backup_manager import BackupManager
from qq_voice_bridge._config_history import CONFIG_EFFECT_SCOPE, sanitize_config_snapshot, validate_cross_field_config
from qq_voice_bridge._daily_digest import DigestTask
from qq_voice_bridge._diagnostics import run_config_self_check
from qq_voice_bridge._llm_budget import UsageReport, estimate_tokens
from qq_voice_bridge._llm_cache import RequestKey
from qq_voice_bridge._llm_context import ContextBuilder, ContextInput
from qq_voice_bridge._llm_router import CallContext
from qq_voice_bridge._llm_runtime import LLMRuntime
from qq_voice_bridge._worker_reply import _align_voice_emotion
from qq_voice_bridge.app import BridgeApplication
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.llm_client import LLMError
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.models import ChatMessage
from qq_voice_bridge.onebot_client import OneBotUncertainSendError, OneBotSendError
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.soma import SomaEngine, SomaExpressionPlan, SomaScope
from qq_voice_bridge.worker import BridgeWorker

ACCOUNT = "10001"
USER = "20002"
CHAT = "private:" + USER
PROMPT = "今天真的很难过，能安慰我一下吗"
GUIDANCE = "先理解对方说出的感受"
REPLY = "我会认真听你说的。今天的事情可以慢慢讲给我听。不用急着现在就解决。"


@pytest.fixture
def stack(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = replace(
        _cfg(tmp_path), soma_db_file=tmp_path / "soma.db", llm_budget_file=tmp_path / "budget.db",
        long_memory_file=tmp_path / "long.db", stickers_dir=tmp_path / "stickers",
        tts_emotion_refs_file=tmp_path / "refs.json", allowed_private_qq=frozenset({USER}),
        long_memory_enabled=False, multi_bubble_delay_sec=0, allowed_group_ids=frozenset({"88888"}),
    )
    settings = AccountSettingsStore(cfg.settings_file)
    engine = SomaEngine(cfg.soma_db_file, policy_provider=settings.get_soma_policy)
    settings.bind_soma_policy(engine.update_policy)
    client = SimpleNamespace(complete_with_meta=AsyncMock(return_value=(REPLY, UsageReport(10, 5, 0, "actual"))))
    runtime = LLMRuntime(cfg, settings, cloud_llm=client)
    tts = FakeTTS(cfg.outbox_dir)
    tts.emotions_list = ["normal", "gentle", "happy"]
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, FakeLLM(fail=True), tts, transport, llm_runtime=runtime, soma_engine=engine)
    yield SimpleNamespace(cfg=cfg, settings=settings, engine=engine, runtime=runtime, tts=tts, worker=worker,
                          transport=transport, complete=client.complete_with_meta,
                          decisions=lambda: engine.get_recent_decisions(ACCOUNT))
    engine.stop()
    runtime.ledger.close()
    assert not (tmp_path / "data").exists() and not (tmp_path / ".env").exists()


def test_settings_legacy_and_identity(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"account_modes": {}, "persona": "private body",
                                "persona_presets": {"A": "private body"}}))
    settings = AccountSettingsStore(path, default_soma_mode="shadow")
    pid, name = settings.resolve_stable_persona_id()
    assert name == "A" and pid.startswith("preset:p_")
    settings.set_group_policy("23", {"persona_preset": "A"})
    settings.set_group_policy("24", {"persona": "inline private"})
    settings.save_persona_preset("A", "new private")
    settings.set_persona("new private")
    assert settings.resolve_stable_persona_id() == ("default", "默认角色")
    assert settings.resolve_stable_persona_id(23) == (pid, name)
    assert settings.resolve_stable_persona_id(24) == ("group:24", "群 24 专属人设")
    assert "private" not in str(settings.list_stable_personas())
    settings.apply_persona_preset("A")
    assert settings.set_soma_policy({"daily_jitter_minutes": 0})["mode"] == "shadow"
    settings = AccountSettingsStore(path, default_soma_mode="active")
    assert settings.resolve_stable_persona_id() == (pid, name)
    assert settings.get_soma_policy()["mode"] == "active"
    settings.delete_persona_preset("A")
    assert AccountSettingsStore(path).resolve_stable_persona_id(23)[0] == "default"
    settings.save_persona_preset("A", "new private")
    assert settings.resolve_stable_persona_id()[0] == "default"
    settings.apply_persona_preset("A")
    assert settings.resolve_stable_persona_id()[0] != pid
    before = path.read_bytes()
    for patch in ({"mode": "bad"}, {"relation_speed": True}, {"body_intensity": float("nan")},
                  {"timezone": "Invalid/Zone"}, {"unexpected": False}):
        with pytest.raises(ValueError):
            settings.set_soma_policy(patch)
        assert not validate_cross_field_config({"soma_policy": patch})["ok"]
    assert before == path.read_bytes()
    settings.set_soma_policy({"mode": "off"})
    assert AccountSettingsStore(path).get_soma_policy()["mode"] == "off"
    assert settings.reset_soma_policy()["mode"] == "active"
    path.write_text("{")
    with pytest.raises(OSError):
        AccountSettingsStore(path).set_soma_policy({"mode": "shadow"})
    assert path.read_text() == "{"


def test_env_and_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SETTINGS_FILE", str(tmp_path / "custom" / "config.json"))
    monkeypatch.delenv("SOMA_DB_FILE", raising=False)
    monkeypatch.setenv("SOMA_MODE", "active")
    cfg = BridgeConfig.from_env(tmp_path / "missing")
    assert cfg.soma_mode == "active" and cfg.soma_db_file == tmp_path / "custom" / "soma.db"
    monkeypatch.setenv("SOMA_DB_FILE", str(tmp_path / "override.db"))
    assert BridgeConfig.from_env(tmp_path / "missing").soma_db_file == tmp_path / "override.db"
    monkeypatch.setenv("SOMA_MODE", "bad")
    with pytest.raises(ValueError):
        BridgeConfig.from_env(tmp_path / "missing")
    settings = AccountSettingsStore(cfg.settings_file)
    policy = settings.set_soma_policy({"mode": "active"})
    assert CONFIG_EFFECT_SCOPE["soma_policy"] == "hot_reload"
    assert sanitize_config_snapshot(dict(soma_policy=policy, persona="hidden", api_key="private",
                                         token="redact")) == {"soma_policy": policy}
    settings.set_soma_policy({"mode": "off"})
    settings.apply_rollback_snapshot({"soma_policy": policy})
    assert settings.get_soma_policy() == policy


def test_context_priority_and_fingerprints():
    builder = ContextBuilder()
    source = ContextInput("query", "persona", "rules", history=(ChatMessage("user", "history"),),
                          facts=("喜欢徒步旅行",), dialogue_guidance="dialogue")
    baseline = builder.build(source, max_chars=4096)
    dynamic = replace(source, soma_guidance="轻声回应对方。", soma_token_budget=10)
    built = builder.build(dynamic, max_chars=4096)
    assert built.stable_prefix == baseline.stable_prefix and built.persona_hash == baseline.persona_hash
    assert built.soma_injected and built.soma_tokens == estimate_tokens(dynamic.soma_guidance)
    assert all(s in built.dynamic_input for s in ("query", "dialogue", dynamic.soma_guidance))
    assert baseline.memory_count and baseline.history
    tight = next(n for n in range(4096) if builder.build(source, max_chars=n) == baseline)
    for limit, tokens in ((tight, 10), (4096, 1)):
        clipped = builder.build(replace(dynamic, soma_token_budget=tokens), max_chars=limit)
        assert clipped == replace(baseline, trimmed_sections=("soma",))
    key = RequestKey(ACCOUNT, "private", USER, USER, "p", "ask", "id", "1", "in", "media", ())
    assert len({key, replace(key, soma_fingerprint="a"), replace(key, soma_fingerprint="b")}) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "shadow", "active"])
async def test_worker_modes(stack, mode, monkeypatch):
    s = stack
    s.settings.set_soma_policy({"mode": mode})
    s.settings.set_mode(ACCOUNT, "both")
    store = s.runtime.dialogue_engine.emotion_store
    update = Mock(wraps=store.update)
    monkeypatch.setattr(store, "update", update)
    await s.worker.process_one(_task("chat", PROMPT))
    assert s.complete.await_count == update.call_count == 1
    system, prompt = s.complete.await_args.args
    assert GUIDANCE not in system and "本轮表达指引" in prompt
    assert (GUIDANCE in prompt) == (mode == "active")
    assert s.transport.sent_texts[0][2] == REPLY
    assert s.tts.call_emotions == (["gentle"] if mode == "active" else ["normal"])
    assert s.tts.cleaned_files == s.tts.created_files
    if mode == "off":
        assert not s.decisions() and not s.cfg.soma_db_file.exists()
    else:
        decision, = s.decisions()
        assert decision.injected == (mode == "active") == (decision.estimated_tokens > 0)
        assert decision.delivery_result == "ok" and PROMPT not in str(decision)
        assert s.engine.list_personas(ACCOUNT) and s.engine.list_relations(ACCOUNT, "default")


@pytest.mark.asyncio
@pytest.mark.parametrize("patch", [{"mode": "raw"}, {"emotion_enabled": False}])
async def test_no_emotional_bypass(stack, patch):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    s.settings.set_dialogue_policy(patch)
    s.settings.set_mode(ACCOUNT, "both")
    await s.worker.process_one(_task("ask", PROMPT))
    assert GUIDANCE not in s.complete.await_args.args[1] and not s.decisions()[0].injected
    assert s.tts.call_emotions != ["gentle"]


@pytest.mark.asyncio
async def test_agy_and_coalescer_keys(stack, monkeypatch):
    s = stack
    agy = SimpleNamespace(complete_with_meta=s.complete)
    runtime = LLMRuntime(replace(s.cfg, agy_enabled=True), s.settings, ledger=s.runtime.ledger, agy_client=agy)
    capture = AsyncMock(wraps=runtime.coalescer.run)
    monkeypatch.setattr(runtime.coalescer, "run", capture)
    ctx = CallContext(ACCOUNT, "private", USER, USER, "ask", provider="agy")
    source = ContextInput(PROMPT, memory_session_key="base")
    plan = SomaExpressionPlan(inject=True, guidance="轻声回应。", token_budget=10, state_fingerprint="a")
    for item in (None, replace(plan, inject=False), replace(plan, token_budget=1), plan,
                 replace(plan, state_fingerprint="b")):
        result = await runtime.generate_conversation(ctx, source, soma_plan=item)
        assert result.soma_injected == (item is not None and item.inject and item.token_budget == 10)
    keys = [c.kwargs["memory_session_key"] for c in s.complete.await_args_list]
    # S07: AGY session key stays stable across Soma fingerprint/tendency shifts (no session
    # rotation), while RequestKey.soma_fingerprint still keys request-level cache entries.
    assert keys == ["base"] * 5
    assert [c.args[0].soma_fingerprint for c in capture.await_args_list] == ["", "", "", "a", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit,expected", [("normal", "normal"), ("", "happy")])
async def test_bilingual_priority_and_cleanup(stack, explicit, expected):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    s.settings.set_mode(ACCOUNT, "both", voice_language="ja")
    s.complete.return_value = (json.dumps(dict(text="我在听。", voice_ja="聞いてるよ。", emotion="happy")),
                               UsageReport(20, 10, 0, "actual"))
    await s.worker.process_one(replace(_task("chat", PROMPT), voice_emotion=explicit))
    assert s.tts.call_emotions == [expected] and s.tts.call_langs == ["all_ja"]
    assert s.tts.calls == ["聞いてるよ。"] and not s.tts.created_files[0].exists()
    assert len(s.decisions()) == 1


def test_voice_alignment():
    def align(dialogue, hint, inferred="normal"):
        return _align_voice_emotion(dialogue, "casual_chat", "reply", ["normal", "gentle", "happy"],
                                    lambda *_: inferred, soma_hint=hint)
    assert align("happy", "gentle") == align("calm", "gentle", "happy") == "happy"
    assert align("calm", "gentle") == "gentle"
    assert align("calm", "unavailable") == "normal"


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["bubbles", "both", "tts", "uncertain", "failed", "partial", "no_receipt"])
async def test_receipts(stack, case, monkeypatch):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    mode = "both" if case in {"both", "tts", "uncertain"} else "text"
    s.settings.set_mode(ACCOUNT, mode, multi_bubble_enabled=True)
    s.tts.fail = case == "tts"
    s.transport.raise_uncertain_on_voice = case == "uncertain"
    if case in {"partial", "failed", "no_receipt"}:
        results = {"partial": [{"status": "ok"}, OneBotUncertainSendError()],
                   "failed": [OneBotSendError()], "no_receipt": [None] * 4}
        monkeypatch.setattr(s.transport, "send_text", AsyncMock(side_effect=results[case]))
    commit = Mock(wraps=s.engine.on_delivery_committed)
    monkeypatch.setattr(s.engine, "on_delivery_committed", commit)
    await s.worker.process_one(_task("chat", PROMPT))
    # Explicit partial-delivery contract (S13):
    # - 0 confirmed core text/voice bubbles (all failed / all uncertain / no receipt) never
    #   commit Soma scoring and release the pending input event.
    # - Confirmed core text followed by an uncertain later bubble or uncertain voice
    #   commits ONCE with delivery_status="partial".
    # - TTS failure with confirmed text (fallback) commits ONCE with "fallback_text".
    # - Multi-bubble all-ok and voice+text all-ok each commit ONCE with "ok".
    expected_status = {
        "bubbles": "ok", "both": "ok", "tts": "fallback_text",
        "uncertain": "partial", "partial": "partial",
        "failed": "failed", "no_receipt": "uncertain",
    }[case]
    success = expected_status in {"ok", "fallback_text", "partial"}
    assert commit.call_count == int(success)
    if success:
        assert commit.call_args.kwargs["delivery_status"] == expected_status
    if case == "bubbles":
        assert len(s.transport.sent_texts) > 1
    if case == "both":
        assert s.transport.sent_texts and s.transport.sent_voices
    record, = s.decisions()
    assert record.delivery_result == expected_status
    assert bool(s.engine.list_relations(ACCOUNT, "default")) == success


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [LLMError("error"), TimeoutError(), asyncio.CancelledError()])
async def test_generation_aborted(stack, failure, monkeypatch):
    s = stack
    s.settings.set_soma_policy({"mode": "shadow"})
    monkeypatch.setattr(s.runtime, "generate_conversation", AsyncMock(side_effect=failure))
    if isinstance(failure, asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await s.worker.process_one(_task("chat", PROMPT))
        assert s.decisions()[0].delivery_result == "cancelled"
    else:
        await s.worker.process_one(_task("chat", PROMPT))
        assert s.decisions()[0].delivery_result == "failed"
    assert not s.engine.list_relations(ACCOUNT, "default")


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["reset", "off", "account", "persona", "clear"])
async def test_stale_after_receipt(stack, change, monkeypatch):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    s.settings.save_persona_preset("alias", s.settings.get_persona())
    send = s.transport.send_text

    async def race(*args, **kwargs):
        receipt = await send(*args, **kwargs)
        if change == "reset":
            s.engine.reset_persona_state(ACCOUNT, "default")
        elif change == "off":
            s.settings.set_soma_policy({"mode": "off"})
        elif change == "account":
            s.transport.switch_account("999", "other")
        elif change == "persona":
            s.settings.apply_persona_preset("alias")
        else:
            s.worker._memory.clear_chat(ACCOUNT, CHAT)
        return receipt

    monkeypatch.setattr(s.transport, "send_text", race)
    await s.worker.process_one(_task("chat", PROMPT))
    assert s.transport.sent_texts
    assert not s.engine.list_relations(ACCOUNT, "default")
    assert all(d.delivery_result != "ok" for d in s.decisions())


@pytest.mark.asyncio
async def test_replay_after_restart(stack):
    s = stack
    s.settings.set_soma_policy({"mode": "shadow"})
    task = _task("ask", "谢谢你")
    await s.worker.process_one(task)
    assert len(s.decisions()) == 1
    s.engine.stop()
    other = SomaEngine(s.cfg.soma_db_file, policy_provider=s.settings.get_soma_policy)
    try:
        s.worker._soma_engine = other
        await s.worker.process_one(replace(task, request_id="reconnected"))
        assert not other.get_recent_decisions(ACCOUNT)
        assert other.snapshot(SomaScope(ACCOUNT, "default", CHAT, USER)).relation.interaction_count == 1
    finally:
        other.stop()


@pytest.mark.asyncio
async def test_queue_eviction_and_exclusions(stack, monkeypatch):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    s.worker._config = replace(s.cfg, max_pending_queue=4)
    s.worker._in_flight = _task("chat")
    group = replace(_task("chat", "你好"), chat_type="group", target_id="88888", sender_id="333")
    low = replace(group, is_chime_in=True, request_id="low")
    normal = replace(group, request_id="normal")
    for task in [low, replace(low, request_id="evicted"), normal,
                 _task("chat", req_id="first"), _task("chat", req_id="second")]:
        assert await s.worker.enqueue(task)
    assert [t.request_id for t in s.worker._queue] == ["first", "second", "normal", "low"]
    assert not s.engine.list_personas(ACCOUNT)
    s.worker._in_flight = None
    observe = Mock(wraps=s.engine.on_user_input)
    monkeypatch.setattr(s.engine, "on_user_input", observe)
    for cmd in ("status", "summary", "repeat", "ping", "say"):
        await s.worker.process_one(replace(group, command=cmd))
    digest = DigestTask(**vars(replace(group, command="daily_digest")), group_id="88888", manual=False,
                        policy=s.settings.resolve_group_policy("88888", s.cfg))
    await s.worker.process_one(digest)
    assert not s.decisions() and not s.engine.list_personas(ACCOUNT)
    observe.assert_not_called()
    await s.worker.process_one(replace(low, argument=PROMPT, ambient_context=(PROMPT,)))
    assert observe.call_count == 1 and GUIDANCE in s.complete.await_args.args[1]
    assert not s.engine.list_relations(ACCOUNT, "default")


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["clear", "忘记 #{}", "更正 #{} 改成我喜欢游泳"])
async def test_memory_invalidation(stack, command):
    s = stack
    s.settings.set_soma_policy({"mode": "shadow"})
    task = _task("chat", "你好")
    scope = SomaScope(ACCOUNT, "default", CHAT, USER)
    await s.worker.process_one(task)
    assert s.engine.store.input_event(scope, task.message_id)
    memory = LongTermMemoryStore(s.cfg.long_memory_file)
    try:
        s.worker._long_memory = memory
        s.worker._config = replace(s.cfg, long_memory_enabled=True)
        fact = memory.add_fact(ACCOUNT, CHAT, "我喜欢跑步", source="manual", subject_id=USER,
                               speaker_id=USER, event_id=task.message_id)
        await s.worker.process_one(_task("clear") if command == "clear" else _task("chat", command.format(fact.id)))
        assert not s.engine.store.input_event(scope, task.message_id)
        assert len(s.decisions()) == 1
    finally:
        memory.close()


@pytest.mark.asyncio
async def test_backup_diagnostics_and_corruption(stack):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    await s.worker.process_one(_task("chat", PROMPT))
    manager = BackupManager(s.cfg.settings_file.parent)
    backup = manager.backup_all()["soma.db"]
    assert manager.verify_backup(backup) and manager.run_restore_drill(backup)["ok"]
    s.engine.stop()
    s.cfg.soma_db_file.write_bytes(b"broken database")
    broken = SomaEngine(s.cfg.soma_db_file, policy_provider=s.settings.get_soma_policy)
    try:
        s.worker._soma_engine = broken
        await s.worker.process_one(_task("chat", PROMPT))
        assert len(s.transport.sent_texts) == 2 and GUIDANCE not in s.complete.await_args.args[1]
        check = run_config_self_check(s.cfg, s.settings, soma_engine=broken)
        item = next(i for i in check["items"] if i["key"] == "soma")
        assert item["status"] == "error" and str(s.cfg.soma_db_file) not in str(item)
        assert s.cfg.soma_db_file.read_bytes() == b"broken database"
    finally:
        broken.stop()
    bad = SimpleNamespace(get_soma_policy=lambda: {"mode": "active", "timezone": "Invalid/Secret"})
    check = run_config_self_check(s.cfg, bad)
    assert any(i["key"] == "soma" and i["status"] == "error" for i in check["items"])
    assert "Invalid/Secret" not in str(check)


@pytest.mark.asyncio
async def test_demo_lifecycle(stack, tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    app = BridgeApplication(replace(stack.cfg, soma_mode="active"), demo_mode=True)
    db = app.config.soma_db_file
    try:
        assert db.parent == app.config.settings_file.parent and db.is_relative_to(tmp_path)
        assert db != stack.cfg.soma_db_file and db.exists()
        assert app._backup_manager.sources["soma.db"] == db
        assert app._worker._soma_engine is app.soma_engine
        monkeypatch.setattr(app._admin, "start", AsyncMock())
        await app.start()
        assert "soma-tick" in app._ops_monitor.tasks.snapshot()
    finally:
        await app.stop()
    assert not db.exists() and app.soma_engine.health().status == "stopped"


@pytest.mark.asyncio
async def test_combined_bubbles_and_voice_single_commit(stack, monkeypatch):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    s.settings.set_mode(ACCOUNT, "both", multi_bubble_enabled=True)
    deliver = s.worker._deliver_text_bubbles_with_text

    async def split(*args, **kwargs):
        # Exercise composite delivery without changing the default mixed-mode split policy.
        return await deliver(*args, **(kwargs | {"allow_split": True}))

    monkeypatch.setattr(s.worker, "_deliver_text_bubbles_with_text", split)
    commit = Mock(wraps=s.engine.on_delivery_committed)
    monkeypatch.setattr(s.engine, "on_delivery_committed", commit)
    await s.worker.process_one(_task("chat", PROMPT))
    assert len(s.transport.sent_texts) > 1 and len(s.transport.sent_voices) == 1
    commit.assert_called_once()
    assert len(s.decisions()) == 1


@pytest.mark.asyncio
async def test_cancel_while_synthesizing_after_text(stack):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    s.settings.set_mode(ACCOUNT, "both")
    s.tts.started, s.tts.gate = asyncio.Event(), asyncio.Event()
    request = asyncio.create_task(s.worker.process_one(_task("chat", PROMPT)))
    await asyncio.wait_for(s.tts.started.wait(), 5)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert s.transport.sent_texts and not s.engine.list_relations(ACCOUNT, "default")
    assert s.decisions()[0].delivery_result == "cancelled"


@pytest.mark.asyncio
async def test_soma_errors_are_local(stack, monkeypatch, caplog):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    for method in ("on_user_input", "snapshot", "build_expression", "on_delivery_committed",
                   "invalidate_memory_events"):
        with monkeypatch.context() as patch:
            broken = Mock(side_effect=RuntimeError("private-value"))
            patch.setattr(s.engine, method, broken)
            await s.worker.process_one(_task("clear" if method == "invalidate_memory_events" else "chat", PROMPT))
            assert broken.called
    assert len(s.transport.sent_texts) == 5 and "private-value" not in caplog.text


@pytest.mark.asyncio
async def test_active_group_and_voice_policy(stack):
    s = stack
    s.settings.set_soma_policy({"mode": "active", "voice_emotion_enabled": False})
    s.settings.set_group_policy("88888", {"persona": "private group text"})
    s.settings.set_mode(ACCOUNT, "both")
    await s.worker.process_one(replace(_task("chat", PROMPT), chat_type="group", target_id="88888"))
    assert s.tts.call_emotions == ["normal"]
    scope = SomaScope(ACCOUNT, "group:88888", "group:88888", USER, "group")
    assert s.engine.snapshot(scope).relation.interaction_count == 1
    assert not s.engine.list_relations(ACCOUNT, "default")


@pytest.mark.asyncio
async def test_tick_interval_and_hot_reload(stack, monkeypatch):
    s = stack
    tick = Mock(wraps=s.engine.tick_once)
    monkeypatch.setattr(s.engine, "tick_once", tick)
    sleeps = []

    async def advance(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            assert not tick.called and not s.cfg.soma_db_file.exists()
            s.settings.set_soma_policy({"mode": "shadow"})
        if len(sleeps) == 3:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await BridgeApplication._soma_tick(SimpleNamespace(soma_engine=s.engine), sleep=advance)
    assert sleeps == [60] * 3
    tick.assert_called_once()
    assert s.cfg.soma_db_file.exists()


@pytest.mark.asyncio
async def test_background_invocations_strip_soma(stack):
    s = stack
    for purpose in ("summary", "digest", "extract", "handoff", "translate"):
        ctx = CallContext(ACCOUNT, "private", USER, USER, purpose)
        await s.runtime.invoke(ctx, ContextInput("prompt", soma_guidance="forbidden", soma_token_budget=90))
        assert "forbidden" not in s.complete.await_args.args[1]


@pytest.mark.asyncio
async def test_agy_separates_guidance_from_user_message(stack, monkeypatch):
    from qq_voice_bridge._persona_engine import MEMORY_GUIDANCE
    from qq_voice_bridge.agy_client import AgyCliClient

    s = stack
    cfg = replace(s.cfg, agy_enabled=True, agy_warm_pool_size=0)
    agy = AgyCliClient(cfg, settings=s.settings)
    captured: list[str] = []

    monkeypatch.setattr(agy, "_binary_path", lambda: "agy")
    monkeypatch.setattr(agy, "_ensure_sandbox", lambda: cfg.agy_sandbox_dir)

    async def fake_oneshot(prompt_text, **kwargs):
        captured.append(prompt_text)
        return "在呢，刚忙完。", "conv-1"

    monkeypatch.setattr(agy, "_run_oneshot_turn", fake_oneshot)
    runtime = LLMRuntime(cfg, s.settings, ledger=s.runtime.ledger, agy_client=agy)
    plan = SomaExpressionPlan(inject=True, guidance="轻声简洁，完整回应对方的意思。", token_budget=40, state_fingerprint="fp1")
    ctx = CallContext(ACCOUNT, "private", USER, USER, "chat", provider="agy")
    source = ContextInput(
        "你好呀",
        account_id=ACCOUNT,
        chat_key=f"private:{USER}",
        memory_items=({"id": 1, "revision": 1, "content": "对方喜欢喝美式咖啡"},),
    )

    # 1. Scoped AGY session: guidance sits in its own block BEFORE 【对方最新消息】.
    await runtime.generate_conversation(ctx, source, soma_plan=plan)
    scoped_prompt = captured[-1]
    assert scoped_prompt.count("【本轮表达指引】") == 1
    assert scoped_prompt.count(MEMORY_GUIDANCE) == 1
    assert scoped_prompt.index("【本轮表达指引】") < scoped_prompt.index("【对方最新消息】")
    before_user, after_user = scoped_prompt.split("【对方最新消息】\n", 1)
    assert "轻声简洁，完整回应对方的意思。" in before_user
    assert "自然回应问候。" in before_user
    assert after_user == "你好呀"

    # 2. Stateless AGY oneshot: same clean separation.
    await runtime.generate_conversation(
        replace(ctx, purpose="ask", stateless=True),
        replace(source, memory_items=()),
        soma_plan=plan,
    )
    stateless_prompt = captured[-1]
    assert stateless_prompt.count("【本轮表达指引】") == 1
    assert MEMORY_GUIDANCE not in stateless_prompt
    before_stateless, after_stateless = stateless_prompt.split("【对方最新消息】\n", 1)
    assert "轻声简洁，完整回应对方的意思。" in before_stateless
    assert after_stateless == "你好呀"

    # 3. Raw dialogue mode with no Soma injection emits no 【本轮表达指引】 block at all.
    s.settings.set_dialogue_policy({"mode": "raw"})
    await runtime.generate_conversation(ctx, replace(source, memory_items=()), soma_plan=None)
    raw_prompt = captured[-1]
    assert "【本轮表达指引】" not in raw_prompt
    assert raw_prompt.endswith("【对方最新消息】\n你好呀")
    await runtime.close()
