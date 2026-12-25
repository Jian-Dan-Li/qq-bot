from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import sqlite3

import pytest

from qq_voice_bridge.soma import (
    BodyState, ChatMood, MindState, PersonaState, RelationState, RhythmEngine, SomaEngine,
    SomaPolicy, SomaRevisionConflictError, SomaScope, SomaStorageError, SomaStore,
    normalize_soma_policy, validate_soma_policy_patch,
)

S = SomaScope("a", "p", "private:x")


@pytest.fixture
def store(tmp_path):
    db = SomaStore(tmp_path)
    yield db
    db.close()


def test_schema_migration_and_reopen(tmp_path):
    path = tmp_path / "soma.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE soma_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
    conn.execute("INSERT INTO soma_meta VALUES('schema_version','0')")
    conn.commit()
    conn.close()
    store = SomaStore(path)
    for _ in range(2):
        store.open()
        with store.transaction() as db:
            assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
            assert db.execute("SELECT value FROM soma_meta WHERE key='schema_version'").fetchone()[0] == "2"
            assert len(db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'soma_%'").fetchall()) == 10
        store.close()


def test_corrupt_preserved(tmp_path):
    path = tmp_path / "soma.db"
    content = b"not sqlite"*200
    path.write_bytes(content)
    with pytest.raises(SomaStorageError, match="Corrupt"):
        SomaStore(path)
    engine = SomaEngine(path, policy=SomaPolicy(mode="shadow"))
    assert engine.health().corrupt_detected
    assert engine.tick_once() == 0
    assert engine.snapshot(S).health.status == "corrupt"
    assert path.read_bytes() == content


def test_atomic_revision_and_generation(store):
    plan = RhythmEngine().plan_for("a", "p", "2026-01-01")
    state = PersonaState("a", "p", BodyState(), MindState(), plan)
    saved = store.save_persona(state)
    assert store.get_persona("a", "p") == saved
    with pytest.raises(SomaRevisionConflictError) as error:
        store.save_persona(state)
    assert error.value.status_code == 409
    relation = RelationState(target_key=S.target_key)
    store.save_relation("a", "p", relation, expected_revision=0)
    with pytest.raises(SomaRevisionConflictError):
        store.clear_relations("a", "p", target_key=S.target_key, expected_revision=0)
    store.clear_relations("a", "p", target_key=S.target_key, expected_revision=1)
    # A single-target reset must never bump the persona-level generation.
    assert store.get_persona("a", "p").reset_generation == 0
    recreated = store.save_relation("a", "p", relation)
    assert recreated.revision > 1
    with pytest.raises(SomaRevisionConflictError):
        store.save_relation("a", "p", relation, expected_revision=1)
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.save_chat(S, ChatMood())
            raise RuntimeError()
    assert store.get_chat(S) is None


def test_concurrent_idempotency(store):
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda i: store.record_event(S, "input", str(i%10), "greeting", 1), range(100)))
    assert sum(results) == store.counts()[2] == 10


@pytest.mark.parametrize("invalid", [True, False, float("nan"), float("inf"), -float("inf")])
def test_invalid_numbers(store, invalid):
    for factory in (lambda: BodyState(energy=invalid), lambda: RelationState(cooldowns={"a": invalid}),
                    lambda: ChatMood(tension_offset=invalid), lambda: SomaPolicy(body_intensity=invalid),
                    lambda: store.record_event(S, "input", "evt", "greeting", invalid)):
        with pytest.raises(ValueError):
            factory()


@pytest.mark.parametrize("patch", [{"weekday_sleep": "24:00"}, {"nap_start": "1:00"},
                                   {"timezone": "Missing/Zone"}, {"daily_jitter_minutes": 2.0},
                                   {"nap_duration_minutes": 9}, {"mode": "on"}, {"nap_enabled": 1},
                                   {"other": True}, {"relation_speed": 2.1}])
def test_invalid_policy(tmp_path, patch):
    assert normalize_soma_policy(patch) == SomaPolicy()
    with pytest.raises(ValueError):
        validate_soma_policy_patch(patch)


def test_history_limits_and_invalidation(store):
    key = S.persona_key
    other = replace(S, persona_id="b")
    now = 40*86400
    with store.transaction():
        for i in range(55):
            store.append_timeline(key, RhythmEngine.life_event(i, "工作"))
        for i in range(10003):
            store.record_event(S, "input", str(i), "greeting", now, str(i))
        store.record_event(other, "input", "old", "greeting", 1)
        store.record_event(other, "input", "fresh", "greeting", now)
    store.cleanup(now)
    assert len(store.timeline(key)) == 48 and store.timeline(key)[0].timestamp == 54
    assert store.counts()[2] == 10001
    assert not store.input_event(other, "old")
    assert store.invalidate_events_by_memory("a", "4") == 1
    assert not store.input_event(S, "4")
    assert store.invalidate_scope_events("a", S.scope_key) == 10000
