"""Stage A Soma audit remediation regression tests (all isolated in tmp_path)."""
import asyncio
from dataclasses import replace
import sqlite3
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from conftest import FakeLLM, FakeTTS, FakeTransport, _cfg, _task
from qq_voice_bridge import _worker_commands
from qq_voice_bridge._backup_manager import BackupManager
from qq_voice_bridge._diagnostics import run_config_self_check
from qq_voice_bridge._llm_budget import UsageReport
from qq_voice_bridge._llm_runtime import LLMRuntime
from qq_voice_bridge.config import BridgeConfig
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.soma import (
    SCHEMA_VERSION, SOMA_TABLES, ChatMood, SomaClock, SomaEngine, SomaExpressionPlan,
    SomaPolicy, SomaScope, SomaStorageError, SomaStore,
)
from qq_voice_bridge.soma.store import _SCHEMA_V1
from qq_voice_bridge.worker import BridgeWorker

ACCOUNT = "10001"
USER = "20002"
OTHER = "30003"
CHAT = "private:" + USER
PROMPT = "今天真的很难过，能安慰我一下吗"
GUIDANCE = "先理解对方说出的感受"
REPLY = "我会认真听你说的。今天的事情可以慢慢讲给我听。不用急着现在就解决。"


def _scope(chat="private:u", *, account=ACCOUNT, persona="default", sender="u", chat_type="private"):
    return SomaScope(account, persona, chat, sender, chat_type)


def _active_engine(path, *, time=None):
    clock_time = time if time is not None else [1700010000.0]
    clock = SomaClock(lambda: clock_time[0], lambda: clock_time[0])
    engine = SomaEngine(path, policy=SomaPolicy(mode="active"), clock=clock)
    return engine, clock_time


# --------------------------------------------------------------------- S01
def test_s01_off_mode_clear_and_restart_never_resurrects_state(tmp_path):
    path = tmp_path / "soma.db"
    engine, clock_time = _active_engine(path)
    scope = _scope()
    generation, category = engine.on_user_input(
        scope, stable_event_id="negative", source_memory_id="mem-1",
        text="你真笨", intent="casual_chat",
    )
    assert category == "negative_feedback" and isinstance(generation, int)
    assert engine.on_delivery_committed(scope, stable_event_id="negative",
                                        expected_generation=generation)
    mood = engine.store.get_chat(scope)
    assert mood is not None and mood.valence_offset < 0 and mood.tension_offset > 0
    assert engine.store.input_event(scope, "negative")

    engine.set_mode("off")
    assert engine.get_policy().mode == "off"
    worker = SimpleNamespace(_soma_engine=engine)
    task = SimpleNamespace(account_id=ACCOUNT, chat_key=scope.scope_key)
    assert _worker_commands._invalidate_soma(worker, task) is True

    reader = SomaStore(path, read_only=True)
    try:
        assert reader.get_chat(scope) is None
        assert reader.input_event(scope, "negative") is None
    finally:
        reader.close()
    engine.stop()

    # Restart in off mode, then activate. Deleted state/mood must never come back.
    restarted = SomaEngine(path, policy=SomaPolicy(mode="off"))
    try:
        assert restarted.get_policy().mode == "off"
        restarted.set_mode("active")
        snapshot = restarted.snapshot(scope)
        assert snapshot.chat_mood is None
        assert restarted.store.input_event(scope, "negative") is None
        assert restarted.health().status == "ok"
    finally:
        restarted.stop()


def test_s01_off_mode_missing_db_not_created_and_pending_queued(tmp_path):
    path = tmp_path / "soma.db"
    engine = SomaEngine(path, policy=SomaPolicy(mode="off"))
    try:
        assert not path.exists()
        worker = SimpleNamespace(_soma_engine=engine)
        task = SimpleNamespace(account_id=ACCOUNT, chat_key="private:u")
        assert _worker_commands._invalidate_soma(worker, task) is False
        assert not path.exists()
        assert engine.pending_invalidations()
        assert engine.health().status != "ok"
        assert engine.health().status != "disabled"

        # Once storage becomes available the queued invalidation is flushed.
        engine.set_mode("active")
        assert path.exists()
        assert engine.pending_invalidations() == ()
        reader = SomaStore(path, read_only=True)
        try:
            assert reader.list_pending_invalidations() == ()
        finally:
            reader.close()
        assert engine.health().status == "ok"
    finally:
        engine.stop()


def test_s01_unavailable_db_queues_and_flushes_pending_invalidation(tmp_path, monkeypatch):
    path = tmp_path / "soma.db"
    engine, _ = _active_engine(path)
    scope = _scope()
    try:
        generation, _ = engine.on_user_input(
            scope, stable_event_id="evt", source_memory_id="mem", text="你好", intent="greeting",
        )
        assert isinstance(generation, int) and engine.store.input_event(scope, "evt")

        def fail(account_id, chat_key):
            raise SomaStorageError("Soma storage busy")

        with monkeypatch.context() as patch:
            patch.setattr(engine.store, "invalidate_scope_events", fail)
            status = engine.invalidate_memory_events_status(ACCOUNT, chat_key=scope.scope_key)
            assert status["ok"] is False and status["queued"] is True
            assert engine.pending_invalidations()

        assert engine.store.input_event(scope, "evt")
        engine.tick_once()
        assert engine.store.input_event(scope, "evt") is None
        assert engine.pending_invalidations() == ()
        assert engine.health().status == "ok"
    finally:
        engine.stop()


# --------------------------------------------------------------------- S02
def test_s02_single_relation_reset_only_affects_that_target(tmp_path):
    engine, _ = _active_engine(tmp_path / "soma.db")
    try:
        a = _scope("private:a", sender="a")
        b = _scope("private:b", sender="b")
        # Create a relation for A, then pending turns for A and B.
        gen_a0, _ = engine.on_user_input(a, stable_event_id="a0", text="你好", intent="greeting")
        assert engine.on_delivery_committed(a, stable_event_id="a0", expected_generation=gen_a0)
        gen_a, _ = engine.on_user_input(a, stable_event_id="a1", text="你好", intent="greeting")
        gen_b, _ = engine.on_user_input(b, stable_event_id="b1", text="你好", intent="greeting")
        persona_before = engine.store.get_persona(ACCOUNT, "default")
        assert engine.reset_relation(ACCOUNT, "default", a.target_key) == 1
        # Persona-level generation must not change for a single relation reset.
        assert engine.store.get_persona(ACCOUNT, "default").reset_generation == persona_before.reset_generation
        assert not engine.on_delivery_committed(a, stable_event_id="a1", expected_generation=gen_a)
        assert engine.on_delivery_committed(b, stable_event_id="b1", expected_generation=gen_b)

        # Group member X reset must not affect Y, other groups, X private, other persona/account.
        gx = _scope("group:g1", sender="x", chat_type="group")
        gy = _scope("group:g1", sender="y", chat_type="group")
        gz = _scope("group:g2", sender="z", chat_type="group")
        xp = _scope("private:x", sender="x")
        other_persona = _scope("private:x", persona="other", sender="x")
        other_account = _scope("private:x", account="99999", sender="x")
        scopes = [gx, gy, gz, xp, other_persona, other_account]
        gens = []
        for index, scope in enumerate(scopes):
            gen, _ = engine.on_user_input(
                scope, stable_event_id=f"e{index}", text="你好", intent="greeting")
            assert isinstance(gen, int)
            gens.append(gen)
        engine.reset_relation(ACCOUNT, "default", gx.target_key)
        assert not engine.on_delivery_committed(gx, stable_event_id="e0", expected_generation=gens[0])
        for index, scope in enumerate(scopes[1:], start=1):
            assert engine.on_delivery_committed(scope, stable_event_id=f"e{index}",
                                                expected_generation=gens[index])
    finally:
        engine.stop()


def test_s02_batch_clear_is_scope_limited(tmp_path):
    engine, _ = _active_engine(tmp_path / "soma.db")
    try:
        private_a = _scope("private:a", sender="a")
        private_b = _scope("private:b", sender="b")
        group_a = _scope("group:ga", sender="x", chat_type="group")
        group_b = _scope("group:gb", sender="y", chat_type="group")
        committed = []
        for index, scope in enumerate((private_a, private_b, group_a, group_b)):
            gen, _ = engine.on_user_input(scope, stable_event_id=f"c{index}", text="你好", intent="greeting")
            assert engine.on_delivery_committed(scope, stable_event_id=f"c{index}", expected_generation=gen)
            committed.append(scope)
        pending = []
        for index, scope in enumerate((private_a, private_b, group_a, group_b)):
            gen, _ = engine.on_user_input(scope, stable_event_id=f"p{index}", text="你好", intent="greeting")
            pending.append((scope, gen))
        assert engine.clear_relations(ACCOUNT, "default", chat_type="private") == 2
        assert len(engine.list_relations(ACCOUNT, "default", chat_type="group")) == 2
        assert not engine.list_relations(ACCOUNT, "default", chat_type="private")
        # Private pending turns are invalidated; group pending turns still commit.
        assert not engine.on_delivery_committed(pending[0][0], stable_event_id="p0",
                                                expected_generation=pending[0][1])
        assert not engine.on_delivery_committed(pending[1][0], stable_event_id="p1",
                                                expected_generation=pending[1][1])
        assert engine.on_delivery_committed(pending[2][0], stable_event_id="p2",
                                            expected_generation=pending[2][1])
        assert engine.on_delivery_committed(pending[3][0], stable_event_id="p3",
                                            expected_generation=pending[3][1])
        # Batch group clear does not invalidate a private pending turn.
        gen_private, _ = engine.on_user_input(
            private_a, stable_event_id="p-late", text="你好", intent="greeting")
        assert engine.clear_relations(ACCOUNT, "default", chat_type="group") == 2
        assert not engine.list_relations(ACCOUNT, "default", chat_type="group")
        assert engine.on_delivery_committed(private_a, stable_event_id="p-late",
                                            expected_generation=gen_private)
    finally:
        engine.stop()


def test_s02_recreated_relation_revision_is_strictly_higher(tmp_path):
    path = tmp_path / "soma.db"
    engine, _ = _active_engine(path)
    try:
        scope = _scope()
        gen, _ = engine.on_user_input(scope, stable_event_id="one", text="你好", intent="greeting")
        assert engine.on_delivery_committed(scope, stable_event_id="one", expected_generation=gen)
        first = engine.store.get_relation(ACCOUNT, "default", scope.target_key)
        assert first is not None
        engine.reset_relation(ACCOUNT, "default", scope.target_key)
        assert engine.store.get_relation(ACCOUNT, "default", scope.target_key) is None
        gen2, _ = engine.on_user_input(scope, stable_event_id="two", text="你好", intent="greeting")
        assert engine.on_delivery_committed(scope, stable_event_id="two", expected_generation=gen2)
        second = engine.store.get_relation(ACCOUNT, "default", scope.target_key)
        assert second is not None and second.revision > first.revision
    finally:
        engine.stop()


def test_s02_v1_migrates_to_v2_and_future_schema_rejected(tmp_path):
    path = tmp_path / "soma.db"
    with sqlite3.connect(path) as db:
        db.executescript(_SCHEMA_V1)
        db.execute("INSERT INTO soma_meta(key,value) VALUES('schema_version','1')")
        db.execute(
            "INSERT INTO soma_relations(account_id,persona_id,target_key,chat_type,familiarity,"
            "trust,closeness,comfort,hurt,tension,last_interaction,interaction_count,daily_date,"
            "daily_gain,cooldowns_json,revision,reset_generation,updated_at) "
            "VALUES('a','p','private:x','private',12,60,8,70,0,0,1,2,'2026-01-01',1.0,'{}',7,0,1)")
        db.execute(
            "INSERT INTO soma_events(account_id,persona_id,scope_key,phase,stable_event_id,"
            "event_category,source_memory_id,invalidated,created_at) "
            "VALUES('a','p','private:x','input','evt','greeting','mem',0,1)")
        db.commit()
    store = SomaStore(path)
    try:
        report = store.schema_report()
        assert report["ok"] and report["schema_version"] == SCHEMA_VERSION == 2
        relation = store.get_relation("a", "p", "private:x")
        assert relation is not None and relation.familiarity == 12 and relation.revision == 7
        assert store.input_event(_scope("private:x", account="a", persona="p", sender="x"), "evt")
        with store.read_transaction() as db:
            assert db.execute("SELECT value FROM soma_meta WHERE key='schema_version'").fetchone()[0] == "2"
            names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            assert set(SOMA_TABLES) <= names
    finally:
        store.close()

    future = tmp_path / "future.db"
    with sqlite3.connect(future) as db:
        db.execute("CREATE TABLE soma_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        db.execute("INSERT INTO soma_meta(key,value) VALUES('schema_version','99')")
        db.execute("CREATE TABLE marker(payload TEXT)")
        db.execute("INSERT INTO marker(payload) VALUES('keep')")
        db.commit()
    original = future.read_bytes()
    with pytest.raises(SomaStorageError, match="Unsupported"):
        SomaStore(future)
    assert future.read_bytes() == original
    engine = SomaEngine(future, policy=SomaPolicy(mode="active"))
    try:
        assert engine.health().status == "unsupported_schema"
        assert engine.health().code == "unsupported_schema"
        assert future.read_bytes() == original
    finally:
        engine.stop()
    assert future.read_bytes() == original


# --------------------------------------------------------------------- S03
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
    clock_time = [1700010000.0]
    clock = SomaClock(lambda: clock_time[0], lambda: clock_time[0])
    engine = SomaEngine(cfg.soma_db_file, policy_provider=settings.get_soma_policy, clock=clock)
    settings.bind_soma_policy(engine.update_policy)
    client = SimpleNamespace(
        complete_with_meta=AsyncMock(return_value=(REPLY, UsageReport(10, 5, 0, "actual"))))
    runtime = LLMRuntime(cfg, settings, cloud_llm=client)
    tts = FakeTTS(cfg.outbox_dir)
    tts.emotions_list = ["normal", "gentle", "happy"]
    transport = FakeTransport()
    worker = BridgeWorker(cfg, settings, FakeLLM(fail=True), tts, transport,
                          llm_runtime=runtime, soma_engine=engine)
    yield SimpleNamespace(
        cfg=cfg, settings=settings, engine=engine, runtime=runtime, tts=tts, worker=worker,
        transport=transport, client=client, clock_time=clock_time,
        decisions=lambda: engine.get_recent_decisions(ACCOUNT),
    )
    engine.stop()
    runtime.ledger.close()


def _blocking_llm(client):
    started, gate = asyncio.Event(), asyncio.Event()

    async def complete(*args, **kwargs):
        started.set()
        await gate.wait()
        return (REPLY, UsageReport(10, 5, 0, "actual"))

    client.complete_with_meta = AsyncMock(side_effect=complete)
    return started, gate


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["off", "persona_reset", "relation_reset", "persona_switch"])
async def test_s03_llm_race_aborts_stale_reply(stack, change):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    s.settings.set_mode(ACCOUNT, "text")
    s.settings.save_persona_preset("alias", s.settings.get_persona())
    started, gate = _blocking_llm(s.client)
    task = asyncio.create_task(s.worker.process_one(_task("chat", PROMPT)))
    await asyncio.wait_for(started.wait(), 5)
    if change == "off":
        s.settings.set_soma_policy({"mode": "off"})
    elif change == "persona_reset":
        s.engine.reset_persona_state(ACCOUNT, "default")
    elif change == "relation_reset":
        s.engine.reset_relation(ACCOUNT, "default", f"private:{USER}")
    else:
        # Same persona text, different stable_persona_id must still invalidate.
        assert s.settings.get_persona() == AccountSettingsStore(s.settings.path).get_persona()
        s.settings.apply_persona_preset("alias")
        assert s.settings.resolve_stable_persona_id()[0] != "default"
    gate.set()
    await asyncio.wait_for(task, 5)
    assert s.transport.sent_texts == []
    assert all(record.delivery_result != "ok" for record in s.decisions())


@pytest.mark.asyncio
async def test_s03_tts_race_aborts_stale_voice(stack):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    s.settings.set_mode(ACCOUNT, "voice")
    s.tts.started, s.tts.gate = asyncio.Event(), asyncio.Event()
    task = asyncio.create_task(s.worker.process_one(_task("chat", PROMPT)))
    await asyncio.wait_for(s.tts.started.wait(), 5)
    s.engine.reset_relation(ACCOUNT, "default", f"private:{USER}")
    s.tts.gate.set()
    await asyncio.wait_for(task, 5)
    assert s.transport.sent_voices == []
    assert s.transport.sent_texts == []


@pytest.mark.asyncio
async def test_s03_unrelated_reset_and_time_advance_still_deliver(stack):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    s.settings.set_mode(ACCOUNT, "text")
    started, gate = _blocking_llm(s.client)
    task = asyncio.create_task(s.worker.process_one(_task("chat", PROMPT)))
    await asyncio.wait_for(started.wait(), 5)
    s.engine.reset_relation(ACCOUNT, "default", f"private:{OTHER}")
    s.clock_time[0] += 600
    gate.set()
    await asyncio.wait_for(task, 5)
    assert s.transport.sent_texts and s.transport.sent_texts[0][2] == REPLY
    relation = s.engine.store.get_relation(ACCOUNT, "default", f"private:{USER}")
    assert relation is not None and relation.interaction_count == 1


@pytest.mark.asyncio
async def test_s03_storage_fault_still_delivers_normal_reply(stack, monkeypatch):
    s = stack
    s.settings.set_soma_policy({"mode": "active"})
    s.settings.set_mode(ACCOUNT, "text")
    started, gate = _blocking_llm(s.client)
    task = asyncio.create_task(s.worker.process_one(_task("chat", PROMPT)))
    await asyncio.wait_for(started.wait(), 5)

    def fail(scope):
        raise SomaStorageError("Soma storage busy")

    monkeypatch.setattr(s.engine, "generation_token", fail)
    gate.set()
    await asyncio.wait_for(task, 5)
    assert s.transport.sent_texts and s.transport.sent_texts[0][2] == REPLY


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "shadow"])
async def test_s03_non_soma_turns_keep_existing_delivery(stack, mode):
    s = stack
    s.settings.set_soma_policy({"mode": mode})
    s.settings.set_mode(ACCOUNT, "text")
    started, gate = _blocking_llm(s.client)
    task = asyncio.create_task(s.worker.process_one(_task("chat", PROMPT)))
    await asyncio.wait_for(started.wait(), 5)
    if mode == "shadow":
        s.engine.reset_persona_state(ACCOUNT, "default")
    gate.set()
    await asyncio.wait_for(task, 5)
    assert s.transport.sent_texts and s.transport.sent_texts[0][2] == REPLY


# --------------------------------------------------------------------- S04
def test_s04_memory_invalidation_reverts_mood_and_scope(tmp_path):
    path = tmp_path / "soma.db"
    engine, _ = _active_engine(path)
    try:
        a = _scope("private:a", sender="a")
        b = _scope("private:b", sender="b")
        c = _scope("private:c", sender="c")
        gen, _ = engine.on_user_input(a, stable_event_id="e1", source_memory_id="mem-a",
                                      text="你真笨", intent="casual_chat")
        assert isinstance(gen, int)
        engine.on_user_input(b, stable_event_id="e2", source_memory_id="mem-b",
                             text="你真笨", intent="casual_chat")
        mood_a = engine.store.get_chat(a)
        mood_b = engine.store.get_chat(b)
        assert mood_a.valence_offset < 0 and mood_a.tension_offset > 0
        assert mood_b.valence_offset < 0

        # Populate expression history for A before invalidation.
        snapshot = engine.snapshot(a)
        plan = SomaExpressionPlan(
            inject=True, guidance="测试指引", estimated_tokens=4, token_budget=40,
            state_fingerprint="fp", expression_tendency="expressive",
        )
        assert engine.on_delivery_committed(a, stable_event_id="e1", expected_generation=gen,
                                            expression_plan=plan)
        assert any(scope.scope_key == a.scope_key for scope in engine._history)

        assert engine.invalidate_memory_events(ACCOUNT, memory_id="mem-a")
        reverted = engine.store.get_chat(a)
        assert reverted is not None
        assert abs(reverted.valence_offset) < 1e-9
        assert abs(reverted.arousal_offset) < 1e-9
        assert abs(reverted.tension_offset) < 1e-9
        assert engine.store.get_chat(b) == mood_b
        assert engine.store.input_event(a, "e1") is None
        assert not any(scope.scope_key == a.scope_key for scope in engine._history)
        assert not any(scope.scope_key == a.scope_key for scope in engine._shadow_history)
        assert any(row[10] == 1 for row in engine.store.list_contributions(
            ACCOUNT, include_invalidated=True))

        # Legacy event without contribution rows falls back to zeroed local mood.
        now = engine.clock.now()
        engine.store.record_event(c, "input", "legacy", "negative_feedback", now, "legacy-mem")
        engine.store.save_chat(c, ChatMood(valence_offset=-10, arousal_offset=5,
                                           tension_offset=5, updated_at=now))
        assert engine.invalidate_memory_events(ACCOUNT, memory_id="legacy-mem")
        legacy = engine.store.get_chat(c)
        assert legacy is not None
        assert legacy.valence_offset == legacy.arousal_offset == legacy.tension_offset == 0

        # Single private relation reset clears only that private chat's mood.
        d = _scope("private:d", sender="d")
        engine.on_user_input(d, stable_event_id="e4", source_memory_id="mem-d",
                             text="你真笨", intent="casual_chat")
        assert engine.store.get_chat(d).tension_offset > 0
        before_b = engine.store.get_chat(b)
        engine.reset_relation(ACCOUNT, "default", d.target_key)
        assert engine.store.get_chat(d) is None
        assert engine.store.get_chat(b) == before_b

        # Chat clear only removes the selected scope; account clear only that account.
        engine.invalidate_memory_events(ACCOUNT, chat_key=b.scope_key)
        assert engine.store.get_chat(b) is None
        e = _scope("private:e", sender="e")
        engine.on_user_input(e, stable_event_id="e5", source_memory_id="mem-e",
                             text="你真笨", intent="casual_chat")
        other_account = _scope("private:e", account="99999", sender="e")
        engine.on_user_input(other_account, stable_event_id="e6", source_memory_id="mem-o",
                             text="你真笨", intent="casual_chat")
        engine.invalidate_memory_events(ACCOUNT)
        assert engine.store.get_chat(e) is None
        assert engine.store.get_chat(other_account) is not None
    finally:
        engine.stop()


# --------------------------------------------------------------------- S05
@pytest.mark.asyncio
async def test_s05_event_loop_stays_responsive_while_soma_lock_held(tmp_path):
    engine, _ = _active_engine(tmp_path / "soma.db")
    scope = _scope("private:u", sender="u")
    try:
        engine.on_user_input(scope, stable_event_id="evt", source_memory_id="m",
                             text="你好", intent="greeting")
        acquired = threading.Event()
        hold_started = time.monotonic()
        hold_done = []

        def hold_write_lock():
            with engine.store.transaction():
                acquired.set()
                time.sleep(0.25)
            hold_done.append(time.monotonic())

        thread = threading.Thread(target=hold_write_lock, daemon=True)
        thread.start()
        while not acquired.is_set():
            await asyncio.sleep(0.005)

        ticks = []
        stop_ticks = asyncio.Event()

        async def heartbeat():
            while not stop_ticks.is_set():
                ticks.append(time.monotonic())
                await asyncio.sleep(0.01)

        heart = asyncio.create_task(heartbeat())
        worker = SimpleNamespace(_soma_engine=engine)
        task = SimpleNamespace(account_id=ACCOUNT, chat_key=scope.scope_key)
        invalidation = asyncio.create_task(
            engine.run_async(engine.invalidate_memory_events, ACCOUNT, chat_key=scope.scope_key))
        status = asyncio.create_task(
            engine.run_async(engine.admin_status, SomaScope(ACCOUNT, "default")))
        clear_helper = asyncio.create_task(
            asyncio.to_thread(_worker_commands._invalidate_soma, worker, task))
        await asyncio.sleep(0.18)
        stop_ticks.set()
        await heart
        await asyncio.wait_for(asyncio.gather(invalidation, status, clear_helper), 5)
        await asyncio.to_thread(thread.join, 2)

        gaps = [later - earlier for earlier, later in zip(ticks, ticks[1:])]
        assert len(ticks) >= 8
        assert gaps and max(gaps) < 0.1
        assert hold_done and hold_done[0] - hold_started >= 0.2
        assert engine.store.input_event(scope, "evt") is None
    finally:
        engine.stop()


@pytest.mark.asyncio
async def test_s05_hot_policy_update_without_rhythm_change_skips_persona_rewrite(tmp_path, monkeypatch):
    engine, _ = _active_engine(tmp_path / "soma.db")
    try:
        scope = _scope()
        engine.on_user_input(scope, stable_event_id="evt", source_memory_id="m",
                             text="你好", intent="greeting")
        calls = []
        original = engine.store.save_persona

        def counted(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(engine.store, "save_persona", counted)
        engine.update_policy({"emotion_sensitivity": 0.5})
        engine.update_policy({"inject_enabled": False})
        assert calls == []
        # A rhythm-affecting update still persists the regenerated plan.
        engine.update_policy({"timezone": "UTC"})
        assert calls
    finally:
        engine.stop()


@pytest.mark.asyncio
async def test_s05_read_transaction_rejects_writes(tmp_path):
    store = SomaStore(tmp_path / "soma.db")
    try:
        with pytest.raises(SomaStorageError):
            with store.read_transaction():
                store.save_chat(_scope(), ChatMood())
        with store.transaction():
            assert store.get_chat(_scope()) is None
            with store.read_transaction():
                assert store.get_chat(_scope()) is None
    finally:
        store.close()


# --------------------------------------------------------------------- S06
def test_s06_missing_table_degraded_no_false_recovery(tmp_path):
    path = tmp_path / "soma.db"
    engine, _ = _active_engine(path)
    scope = _scope()
    try:
        engine.on_user_input(scope, stable_event_id="evt", source_memory_id="m",
                             text="你好", intent="greeting")
        with sqlite3.connect(path) as db:
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("DROP TABLE soma_chat_states")
            db.commit()
        snapshot = engine.snapshot(scope)
        assert snapshot.health.status == "schema_missing"
        assert snapshot.health.code == "schema_missing"
        assert snapshot.health.db_ok is False
        report = engine.store.schema_report()
        assert not report["ok"] and "soma_chat_states" in report["missing_tables"]
        # A successful unrelated tick must not falsely clear degraded health.
        engine.tick_once()
        assert engine.health().status == "schema_missing"
        assert engine.health().code == "schema_missing"

        with sqlite3.connect(path) as db:
            db.execute(
                "CREATE TABLE soma_chat_states("
                "account_id TEXT NOT NULL, persona_id TEXT NOT NULL, scope_key TEXT NOT NULL, "
                "chat_type TEXT NOT NULL, valence_offset REAL NOT NULL, arousal_offset REAL NOT NULL, "
                "tension_offset REAL NOT NULL, activity_density REAL NOT NULL, "
                "last_message_at REAL NOT NULL, updated_at REAL NOT NULL, "
                "PRIMARY KEY(account_id,persona_id,scope_key))")
            db.commit()
        assert engine.store.verify_health()
        engine.snapshot(scope)
        assert engine.health().status == "ok"
    finally:
        engine.stop()


def test_s06_corrupt_db_preserved_and_self_check_and_backup(tmp_path, monkeypatch):
    corrupt = tmp_path / "corrupt.db"
    raw = b"not a sqlite database" * 200
    corrupt.write_bytes(raw)
    with pytest.raises(SomaStorageError):
        SomaStore(corrupt)
    assert corrupt.read_bytes() == raw
    engine = SomaEngine(corrupt, policy=SomaPolicy(mode="active"))
    try:
        assert engine.health().status == "corrupt" and engine.health().corrupt_detected
        engine.snapshot(_scope())
        engine.tick_once()
        assert corrupt.read_bytes() == raw
    finally:
        engine.stop()
    assert corrupt.read_bytes() == raw

    # Self-check must detect a missing table / degraded engine.
    db_path = tmp_path / "soma.db"
    good_engine, _ = _active_engine(db_path)
    try:
        good_engine.on_user_input(_scope(), stable_event_id="evt", text="你好", intent="greeting")
        with sqlite3.connect(db_path) as db:
            db.execute("DROP TABLE soma_chat_states")
            db.commit()
        good_engine.snapshot(_scope())
        assert good_engine.health().status == "schema_missing"
        cfg = replace(
            _cfg(tmp_path), soma_db_file=db_path, llm_budget_file=tmp_path / "budget.db",
            long_memory_file=tmp_path / "long.db", stickers_dir=tmp_path / "stickers",
            allowed_private_qq=frozenset({USER}), allowed_group_ids=frozenset({"88888"}),
        )
        cfg.outbox_dir.mkdir(parents=True, exist_ok=True)
        cfg.stickers_dir.mkdir(parents=True, exist_ok=True)
        settings = AccountSettingsStore(cfg.settings_file)
        settings.set_soma_policy({"mode": "active"})
        report = run_config_self_check(cfg, settings, soma_engine=good_engine)
        item = next(item for item in report["items"] if item["key"] == "soma")
        assert item["status"] == "error"
        assert str(db_path) not in str(report)
    finally:
        good_engine.stop()

    # A soma.db fault must not abort backups of other databases.
    data_dir = tmp_path / "backup-data"
    data_dir.mkdir()
    soma_path = data_dir / "soma.db"
    soma_path.write_bytes(b"damaged soma database" * 50)
    with sqlite3.connect(data_dir / "long_memory.db") as db:
        db.execute("CREATE TABLE facts(id INTEGER PRIMARY KEY, content TEXT)")
        db.execute("INSERT INTO facts(content) VALUES('ok')")
        db.commit()
    (data_dir / "memory.json").write_text('{"messages": {}}')
    (data_dir / "account_modes.json").write_text('{"account_modes": {}}')
    manager = BackupManager(data_dir, backup_dir=tmp_path / "backups")
    errors = []
    ops = SimpleNamespace(record_error=lambda service, kind: errors.append((service, kind)),
                          mark_service_recovered=lambda service: None)
    fake_app = SimpleNamespace(
        _backup_manager=manager, _ops_monitor=ops, _last_backup=None,
        _settings=SimpleNamespace(get_backup_policy=lambda: {
            "enabled": True, "interval_hours": 24, "keep_count": 5,
            "max_age_days": 30, "max_total_mb": 128,
        }),
        _proactive_state=SimpleNamespace(prune=lambda: None),
    )
    from qq_voice_bridge.app import BridgeApplication
    BridgeApplication._maintain_backups(fake_app)
    names = [path.name for path in (tmp_path / "backups").iterdir()]
    assert any("long_memory.db" in name for name in names)
    assert any("memory.json" in name for name in names)
    assert any("account_modes.json" in name for name in names)
    assert not any("soma.db" in name for name in names)
    assert ("sqlite", "database_error") in errors
    assert soma_path.read_bytes() == b"damaged soma database" * 50
