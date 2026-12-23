import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from qq_voice_bridge._memory_intelligence import (
    analyze_utterance,
    classify_fact_relation,
    compute_effective_score,
    parse_memory_command,
    should_recall_memory,
)
from qq_voice_bridge.long_memory import FactRevisionConflictError, LongTermMemoryStore


def seed_v0(path: Path):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, account_id TEXT NOT NULL,
                chat_key TEXT NOT NULL, speaker_id TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL, norm_hash TEXT NOT NULL, tokens TEXT NOT NULL DEFAULT '',
                importance REAL NOT NULL DEFAULT 0.6, source TEXT NOT NULL DEFAULT 'auto',
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_hit_at TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0, UNIQUE(account_id, chat_key, norm_hash));
            CREATE TABLE agy_sessions (
                account_id TEXT NOT NULL, chat_key TEXT NOT NULL, conversation_id TEXT NOT NULL,
                model TEXT NOT NULL, turn_count INTEGER NOT NULL, updated_ts REAL NOT NULL,
                persona_hash TEXT NOT NULL, PRIMARY KEY(account_id, chat_key));
            INSERT INTO agy_sessions VALUES ('a', 'private:u', 'fake-session', 'test', 2, 1, '');
        """)
        conn.execute("""
            INSERT INTO facts(id, account_id, chat_key, content, norm_hash, created_at, updated_at, last_hit_at)
            VALUES (42, 'a', 'private:u', ?, 'old-hash', '2025-01-01', '2025-01-01', '2025-01-01')
        """, ("我喜欢喝拿铁",))


def test_migration_backup_restore_and_generation(tmp_path):
    path = tmp_path / "memory.db"
    seed_v0(path)
    store = LongTermMemoryStore(path)
    original = store.recall_facts("a", "private:u", "拿铁", subject_id="u")[0]
    assert original.id == 42
    assert store.get_agy_session("a", "private:u").conversation_id == "fake-session"
    (backup,) = tmp_path.glob("memory.backup-v0-*.db")
    with closing(sqlite3.connect(backup)) as conn:
        assert conn.execute("PRAGMA quick_check").fetchone() == ("ok",)
        assert conn.execute("PRAGMA user_version").fetchone() == (0,)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (2,)
    exported = store.backup_database(tmp_path / "export.db")
    with pytest.raises(FileExistsError):
        store.backup_database(exported)
    store.archive_fact("a", original.id, expected_revision=original.revision)
    generation = store.get_clear_generation("a", "private:u")
    store.restore_from_backup(backup)
    restored = store.list_facts("a")[0]
    assert restored.id == 42 and restored.revision != original.revision
    assert store.get_agy_session("a", "private:u").turn_count == 2
    assert not store.add_fact("a", "private:u", "合成旧异步记录", expected_generation=generation)
    store.restore_from_backup(exported)
    assert store.list_facts("a")[0].revision > restored.revision


def test_migration_failure_rolls_back_schema_and_retains_backup(tmp_path, monkeypatch):
    path = tmp_path / "memory.db"
    seed_v0(path)
    store = LongTermMemoryStore(path)
    migrate = store._migrate_schema

    def fail_after_migration(conn):
        migrate(conn)
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(store, "_migrate_schema", fail_after_migration)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        store.list_facts("a")
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (0,)
        assert conn.execute("SELECT id FROM facts").fetchone() == (42,)
        assert "kind" not in {row[1] for row in conn.execute("PRAGMA table_info(facts)")}
    assert len(list(tmp_path.glob("memory.backup-v0-*.db"))) == 1
    monkeypatch.setattr(store, "_migrate_schema", migrate)
    assert store.list_facts("a")[0].id == 42


@pytest.mark.parametrize("text, kwargs", [
    ("我喜欢喝拿铁", {"is_ai": True}), ("我喜欢喝拿铁", {"is_quote": True}),
    ("我喜欢吃辣吗", {}), ("难道我喜欢吃辣", {}), ("我可能喜欢吃辣", {}),
    ("我喜欢吃辣 doge", {}), ("假装我是医生", {}), ("他说我住在杭州", {}),
    ("我住在杭州 138 - 0013 - 8000", {}), ("我叫小明 11010519491231002X", {}),
    ("我叫小明 6222-0200-1234-5678", {}), ("我的密码是合成密码", {}),
    ("我的 Token 为 synthetic", {}), ("我在 C:/Users/test/work", {}),
    ("哈哈哈哈", {}),
])
def test_filter_low_accuracy_and_sensitive_text(text, kwargs):
    assert analyze_utterance(text, **kwargs) is None


def test_commands_and_typed_assertions():
    assert parse_memory_command("长期记住我喜欢喝拿铁").permanent
    assert parse_memory_command("帮我记住周六取书").action == "remember"
    assert parse_memory_command("删除关于拿铁的记忆").target_query == "拿铁"
    assert parse_memory_command("把我的昵称改成阿星").slot == "nickname"
    assert parse_memory_command("更正我住在杭州").action == "correct"
    assert parse_memory_command("其实我不是医生").action == "correct"
    assert parse_memory_command("我忘记带书了") is None
    assert parse_memory_command("记住了吗") is None
    assert parse_memory_command("忘掉拿铁，开玩笑") is None
    assert analyze_utterance("我不吃香菜", speaker_id="101234").polarity == -1
    assert analyze_utterance("我喜欢喝拿铁", speaker_id="201234", chat_type="group:1").subject_id == "201234"
    assert analyze_utterance("本群约定周五讨论", speaker_id="101234", chat_type="group:1").subject_id == "group:1"
    assert analyze_utterance("我今天感冒了").kind == "temporary_state"
    assert analyze_utterance("我刚刚参加了活动").kind == "recent_event"
    assert analyze_utterance("我需要归还图书").kind == "todo"
    assert not should_recall_memory("哈哈哈！")
    assert not should_recall_memory("+1")
    assert not should_recall_memory("🙂")
    assert should_recall_memory("你记得我喜欢喝什么吗")


def test_semantic_relation_and_conflict_lifecycle(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    scope = ("a", "private:u")
    old = analyze_utterance("我喜欢喝拿铁", speaker_id="u")
    new = analyze_utterance("平时最爱喝拿铁咖啡", speaker_id="u")
    assert classify_fact_relation(old, new) == "near_duplicate"
    assert classify_fact_relation(old, analyze_utterance("平时最爱喝拿铁咖啡", speaker_id="v")) == "distinct"
    first = store.add_fact(*scope, old.content, kind=old.kind, slot=old.slot, event_id="1")
    same = store.add_fact(*scope, new.content, kind=new.kind, slot=new.slot, event_id="2")
    assert (same.id, same.confirmation_count) == (first.id, 2)
    neg = store.add_fact(*scope, "我不喝拿铁", kind="preference", slot="food_dislike", polarity=-1)
    assert neg.status == "conflict"
    assert store.recall_facts(*scope, "拿铁") == []
    conflicts = store.query_facts("a", status="conflict")["items"]
    assert {fact.conflict_id for fact in conflicts} == {neg.conflict_id}
    assert store.resolve_conflict("a", neg.id, expected_revision=neg.revision)
    assert [fact.id for fact in store.recall_facts(*scope, "拿铁")] == [neg.id]
    initial = store.add_fact(*scope, "我叫原来的名字", slot="nickname")
    changed = store.add_fact(*scope, "把我的昵称改成阿星", slot="nickname", is_correction=True)
    assert changed.supersedes_id == initial.id
    assert {fact.id for fact in store.query_facts("a", status="superseded")["items"]} == {initial.id, first.id}
    schedule1 = store.add_fact(*scope, "我的日程是2027-01-02去参观", slot="schedule")
    schedule2 = store.add_fact(*scope, "我的日程是2027-01-03去参观", slot="schedule")
    assert schedule1.id != schedule2.id and schedule2.status == "conflict"
    manual = store.add_fact(*scope, "我住在杭州", slot="location", source="manual")
    competing = store.add_fact(*scope, "我住在上海", slot="location", is_correction=True)
    assert competing.status == "conflict"
    assert next(f for f in store.query_facts("a", status="conflict")["items"] if f.id == manual.id).content == manual.content


def test_expiry_archival_scoring_and_legacy_list(tmp_path, monkeypatch):
    path = tmp_path / "memory.db"
    store = LongTermMemoryStore(path, max_facts_per_chat=20)
    scope = ("a", "private:u")
    start = time.time()
    monkeypatch.setattr("qq_voice_bridge.long_memory.time.time", lambda: start)
    temp = store.add_fact(*scope, "我今天感冒了", kind="temporary_state")
    recent = store.add_fact(*scope, "我刚刚参加了活动", kind="recent_event")
    assert temp.expires_at == start + 86400
    assert recent.expires_at == start + 7 * 86400
    assert store.add_fact(*scope, "普通水聊内容", kind="chitchat") is None
    assert store.add_fact(*scope, "合成测试待办事项", kind="todo").expires_at is None
    monkeypatch.setattr("qq_voice_bridge.long_memory.time.time", lambda: start + 86400)
    assert temp.id not in {fact.id for fact in store.recall_facts(*scope, "感冒")}
    assert store.run_maintenance(batch_size=1)["expired"] == 1
    assert store.run_maintenance(now=start + 7 * 86400)["expired"] == 1
    pinned = store.add_fact(*scope, "手动置顶核心偏好", source="manual", pinned=True)
    permanent = store.add_fact(*scope, "长期保留的合成记录", retention="permanent")
    for index in range(25):
        store.add_fact(*scope, f"普通编号 {index} 记录")
    assert len(store.list_facts("a")) == 20
    assert {pinned.id, permanent.id} <= {fact.id for fact in store.list_facts("a")}
    archived = store.query_facts("a", status="archived")["items"]
    assert len(archived) == 8
    before = store.query_facts("a", search="长期保留")["items"][0]
    for _ in range(4):
        store.recall_facts(*scope, "长期保留")
    after = store.query_facts("a", search="长期保留")["items"][0]
    assert before == after
    assert compute_effective_score(after, now=start + 100 * 86400) < compute_effective_score(after, now=start)
    assert compute_effective_score(pinned, now=start) > compute_effective_score(permanent, now=start)


def test_recall_scope_multi_term_gate_budget_and_stats(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    target = store.add_fact("a", "group:g", "杭州咖啡店有开心果拿铁", subject_id="u", persona_key="p")
    public = store.add_fact("a", "group:g", "杭州咖啡活动约定", subject_id="group:g")
    store.add_fact("a", "group:g", "开心果咖啡", subject_id="v", persona_key="p")
    store.add_fact("a", "group:g", "开心果咖啡", subject_id="u", persona_key="q")
    store.add_fact("a", "group:other", "开心果咖啡", subject_id="u", persona_key="p")
    store.add_fact("b", "group:g", "开心果咖啡", subject_id="u", persona_key="p")
    store.add_fact("a", "group:g", "杭州咖啡待确认", subject_id="u", persona_key="p", status="pending")
    kwargs = dict(subject_id="u", persona_key="p", apply_topic_gate=True)
    rows = store.recall_facts("a", "group:g", "杭州 开心果 咖啡", **kwargs)
    assert [row.id for row in rows] == [target.id, public.id]
    assert not store.recall_facts("a", "group:g", "哈哈", **kwargs)
    assert not store.recall_facts("a", "group:g", "杭州 开心果 咖啡", token_budget=1, **kwargs)
    store.record_injection_stats(2, 20)
    assert store.telemetry_snapshot() == {
        "recall_queries": 3, "recall_skipped": 1, "recall_hits": 2,
        "injected_facts": 2, "estimated_injected_tokens": 20,
    }


def test_atomic_concurrent_retry_delete_and_revision(tmp_path):
    path = tmp_path / "memory.db"
    store = LongTermMemoryStore(path)
    scope = ("a", "private:u")
    generation = store.get_clear_generation(*scope)

    def insert(_):
        return LongTermMemoryStore(path).add_fact(
            *scope, "我喜欢周末去爬山", event_id="event-1", expected_generation=generation,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(insert, range(12)))
    assert len({row.id for row in rows}) == 1
    assert {row.confirmation_count for row in rows} == {1}
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT count(*) FROM memory_evidence").fetchone() == (1,)
    original = rows[0]
    with pytest.raises(FactRevisionConflictError):
        store.update_fact("a", original.id, pinned=True)
    edited = store.update_fact("a", original.id, expected_revision=original.revision, pinned=True)
    with pytest.raises(FactRevisionConflictError):
        store.delete_fact("a", edited.id, expected_revision=original.revision)
    generation = store.get_clear_generation(*scope)
    assert store.delete_fact("a", edited.id)
    assert not LongTermMemoryStore(path).add_fact(*scope, original.content, expected_generation=generation)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT count(*) FROM memory_evidence").fetchone() == (0,)
        assert conn.execute("SELECT count(*) FROM facts_fts").fetchone() == (0,)


def test_archive_restore_pagination_and_no_sensitive_index(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    scope = ("a", "private:u")
    first = store.add_fact(*scope, "用户常喝无糖咖啡")
    second = store.add_fact(*scope, "用户偏好美式咖啡")
    assert store.add_fact(*scope, "正常文本 " * 40 + "手机号 138 0013 8000") is None
    with pytest.raises(ValueError, match="Invalid memory content"):
        store.update_fact("a", first.id, expected_revision=first.revision, content="密码：synthetic")
    page = store.query_facts("a", search="咖啡", limit=1)
    assert page["items"] == [second] and page["counts"]["active"] == 2
    assert store.query_facts("a", search="咖啡", cursor=page["next_cursor"])["items"] == [first]
    assert store.archive_fact("a", first.id, expected_revision=first.revision)
    archived = store.query_facts("a", status="archived")["items"][0]
    assert store.restore_fact("a", archived.id, expected_revision=archived.revision)
    assert first.id in {fact.id for fact in store.recall_facts(*scope, "咖啡")}


def test_merge_archived_duplicate_transfers_event_and_checks_revisions(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    scope = ("a", "private:u")
    old = store.add_fact(*scope, "我喜欢喝拿铁", kind="preference", slot="food_like", event_id="old")
    assert store.archive_fact("a", old.id, expected_revision=old.revision)
    keeper = store.add_fact(*scope, "平时最爱喝拿铁咖啡", kind="preference", slot="food_like", event_id="new")
    with pytest.raises(FactRevisionConflictError):
        store.merge_duplicate("a", keeper.id, old.id, expected_revision=keeper.revision,
                              expected_duplicate_revision=old.revision)
    assert store.merge_duplicate("a", keeper.id, old.id, expected_revision=keeper.revision,
                                 expected_duplicate_revision=old.revision + 1)
    merged = store.query_facts("a", status="superseded")["items"][0]
    assert merged.duplicate_of_id == keeper.id
    replay = store.add_fact(*scope, "我喜欢喝拿铁", kind="preference", slot="food_like", event_id="old")
    assert replay.id == keeper.id and replay.confirmation_count == 2


def test_missing_database_generation_and_slot_recall(tmp_path):
    path = tmp_path / "missing" / "memory.db"
    store = LongTermMemoryStore(path)
    other = LongTermMemoryStore(path)
    scope = ("a", "private:u")
    previous = other.get_clear_generation(*scope)
    assert store.clear_chat_facts(*scope) == 0
    assert not path.parent.exists()
    assert other.add_fact(*scope, "我叫阿星", slot="nickname", expected_generation=previous) is None
    row = other.add_fact(*scope, "我叫阿星", slot="nickname", persona_key="one", allow_cross_persona=True)
    assert store.recall_facts(*scope, "怎么称呼我？", apply_topic_gate=True, persona_key="two") == [row]
