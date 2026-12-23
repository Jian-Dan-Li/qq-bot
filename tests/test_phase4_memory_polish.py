from contextlib import closing
from dataclasses import replace
import sqlite3
import time

from aiohttp.test_utils import TestClient, TestServer
import pytest

from conftest import FakeLLM, FakeTransport, FakeTTS, _cfg
from qq_voice_bridge._memory_intelligence import (
    analyze_utterance, expand_query_terms, memory_value, query_term_weights,
    register_synonym_group,
)
from qq_voice_bridge import _memory_intelligence
from qq_voice_bridge.admin_server import AdminServer
from qq_voice_bridge.long_memory import LongTermMemoryStore, tokenize_cjk_terms
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.worker import BridgeWorker


SCOPE = ("a", "private:u")


def save(store, text, **extras):
    assertion = analyze_utterance(text, speaker_id="u")
    assert assertion
    return store.add_fact(
        *SCOPE, assertion.content, kind=assertion.kind, slot=assertion.slot,
        polarity=assertion.polarity, subject_id=assertion.subject_id,
        is_correction=assertion.is_correction, **extras,
    )


def test_recall_ranks_direct_over_related_and_ignores_generic_overlap(tmp_path, monkeypatch):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    direct = save(store, "我喜欢喝美式")
    related = save(store, "我喜欢喝拿铁", pinned=True)
    save(store, "我喜欢喝摩卡", persona_key="elsewhere")
    save(store, "我今天觉得有点累")
    assert store.recall_facts(*SCOPE, "你平时喜欢喝美式吗") == [direct, related]
    assert store.recall_facts(*SCOPE, "咖啡", limit=1) == [related]
    for query in ("你平时喜欢什么", "今天觉得好累"):
        assert not store.recall_facts(*SCOPE, query, recent_context="拿铁", apply_topic_gate=True)
        assert not store.recall_facts(*SCOPE, query)
    cat = save(store, "我喜欢猫")
    assert store.recall_facts(*SCOPE, "喵星人") == [cat]
    monkeypatch.setattr(_memory_intelligence, "SYNONYM_GROUPS", _memory_intelligence.SYNONYM_GROUPS)
    register_synonym_group("虚拟跑团", "合成桌游")
    assert expand_query_terms({"虚拟跑团"}) == {"合成桌游"}


def test_query_keeps_negation_time_subject_and_entities():
    topical, evidence = query_term_weights("我今天不再喝咖啡，他今晚没喝拿铁，别忘了忌口", tokenize_cjk_terms)
    assert {"我", "他", "今天", "今晚", "不再", "没", "别", "忌口"} <= evidence
    assert {"咖啡", "拿铁"} <= topical
    assert analyze_utterance("今天他不想喝咖啡", speaker_id="u") is None


@pytest.mark.parametrize(("text", "kind", "slot", "polarity", "value"), [
    ("不对，我住在杭州", "fact", "location", 1, "杭州"),
    ("说错了，我是医生", "fact", "job", 1, "医生"),
    ("不是医生，是教师", "fact", "job", 1, "教师"),
    ("我现在改喝美式了", "preference", "food_like", 1, "美式"),
    ("我改吃面包了", "preference", "food_like", 1, "面包"),
    ("我改用钢笔了", "preference", "preference", 1, "钢笔"),
    ("我换成了钢笔", "preference", "preference", 1, "钢笔"),
    ("我以前喜欢喝拿铁，现在喜欢喝美式", "preference", "food_like", 1, "美式"),
    ("我以后不喝咖啡了", "preference", "food_dislike", -1, "咖啡"),
    ("其实我已经不喝咖啡了", "preference", "food_dislike", -1, "咖啡"),
    ("别叫我旧称，以后叫我新称", "fact", "nickname", 1, "新称"),
])
def test_colloquial_correction(text, kind, slot, polarity, value):
    assertion = analyze_utterance(text)
    assert assertion.is_correction
    assert (assertion.kind, assertion.slot, assertion.polarity) == (kind, slot, polarity)
    assert memory_value(assertion.content, slot) == value


def test_temporary_states_never_replace_preference(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    old = save(store, "我喜欢喝咖啡")
    for text in ("今天不想喝咖啡", "这周忙着赶稿", "今晚想吃清淡点"):
        fact = save(store, text)
        assert fact.kind == "temporary_state" and fact.supersedes_id is None
        assert time.time() < fact.expires_at <= time.time() + 86400
    assert store.query_facts("a", fact_id=old.id)["items"] == [old]
    current = save(store, "我现在改喝美式了")
    assert current.supersedes_id == old.id


@pytest.mark.parametrize("protected", [{"pinned": True}, {"source": "manual", "confidence": .99}])
def test_protected_facts_require_explicit_revision_checked_correction(tmp_path, protected):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    old = save(store, "我叫合成旧称", **protected)
    correction = save(store, "别叫我合成旧称，以后叫我合成新称")
    assert correction.status == "conflict" and correction.supersedes_id is None
    persisted, = store.query_facts("a", fact_id=old.id)["items"]
    assert persisted.content == old.content and persisted.pinned == old.pinned
    explicit = save(store, "更正我叫另一个新称", source="manual",
                    replaces_fact=(persisted.id, persisted.revision))
    assert explicit.supersedes_id == old.id


def test_ambiguous_preference_change_goes_to_conflict(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    save(store, "我喜欢喝拿铁")
    save(store, "我喜欢喝摩卡")
    proposed = save(store, "我现在改喝美式了")
    assert proposed.status == "conflict" and proposed.supersedes_id is None
    save(store, "我喜欢用铅笔")
    assert save(store, "我改用钢笔了").status == "conflict"


def migration_backup(store, at):
    return store.backup_database(store.db_path.with_name(f"memory.backup-v2-{at}.db"))


def test_pruning_requires_newest_integrity_and_tables(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    save(store, "我喜欢喝咖啡")
    now = time.time_ns()
    old = migration_backup(store, now - 40 * 86400 * 10**9)
    recent = migration_backup(store, now - 1)
    newest = tmp_path / f"memory.backup-v2-{now}.db"
    newest.write_bytes(b"not a SQLite file")
    assert not store.prune_backups(keep_count=1) and old.exists()
    newest.unlink()
    with closing(sqlite3.connect(newest)) as conn:
        conn.execute("CREATE TABLE facts(id INTEGER, account_id TEXT, content TEXT)")
    assert not store.prune_backups(keep_count=1) and old.exists()
    newest.unlink()
    migration_backup(store, now)
    assert store.prune_backups(keep_count=3) == [old.name]
    assert store.prune_backups(keep_count=1, max_age_days=0) == [recent.name]
    assert store.list_backups()[0]["verified"]


def test_restore_reapplies_deleted_facts_and_scoped_clears(tmp_path):
    path = tmp_path / "memory.db"
    store = LongTermMemoryStore(path)
    deleted = save(store, "我喜欢喝拿铁")
    store.add_fact("a", "group:g", "清空前的合成群记忆")
    survivor = store.add_fact("b", "group:g", "保留另一账号群记忆")
    older = store.backup_database(tmp_path / "older.db")
    edited = store.update_fact("a", deleted.id, expected_revision=deleted.revision, content="编辑后的合成偏好")
    assert store.delete_fact("a", edited.id, expected_revision=edited.revision)
    assert store.clear_chat_facts("a", "group:g") == 1
    new = store.add_fact("a", "group:g", "清空后的合成群记忆")
    newer = store.backup_database(tmp_path / "newer.db")
    reopened = LongTermMemoryStore(path)
    reopened.restore_from_backup(older)
    assert not reopened.list_facts("a")
    assert not reopened.recall_facts(*SCOPE, "拿铁")
    assert reopened.list_facts("b")[0].id == survivor.id
    reopened.restore_from_backup(newer)
    assert [fact.id for fact in reopened.list_facts("a")] == [new.id]


@pytest.mark.asyncio
async def test_backup_routes_auth_validation_and_persistence(tmp_path):
    config = replace(
        _cfg(tmp_path),
        admin_token="synthetic-phase4",
        long_memory_backup_keep_count=4,
        stickers_dir=tmp_path / "stickers",
    )
    settings = AccountSettingsStore(config.settings_file)
    transport = FakeTransport()
    store = LongTermMemoryStore(tmp_path / "memory.db")
    save(store, "我喜欢喝咖啡")
    backup = migration_backup(store, time.time_ns())
    worker = BridgeWorker(config, settings, FakeLLM(), FakeTTS(config.outbox_dir), transport, long_memory=store)
    admin = AdminServer(config, settings, transport, worker)
    auth = {"Authorization": "Bearer synthetic-phase4"}
    get_url = "/api/long-memory/backups"
    post_url = "/api/long-memory/backup-policy"
    async with TestClient(TestServer(admin.app)) as client:
        assert (await client.get(get_url)).status == 401
        assert (await client.post(post_url, json={})).status == 401
        assert (await client.get(get_url, headers={**auth, "Host": "invalid.example"})).status == 403
        response = await client.get(get_url, headers=auth)
        assert response.status == 200
        body = await response.json()
        assert body["policy"] == {"keep_count": 4, "max_age_days": 30}
        metadata, = body["backups"]
        assert metadata["name"] == backup.name and metadata["verified"]
        assert metadata.keys() == {"name", "created_at", "size_bytes", "verified", "status", "schema_version", "kind"}
        assert "代码版本回滚" in body["safety_note"] and "用户数据恢复" in body["safety_note"]
        for payload in ({"keep_count": True, "max_age_days": 3}, {"keep_count": 2, "max_age_days": False},
                        {"keep_count": 0, "max_age_days": 4}, {"keep_count": 2, "max_age_days": 3651}):
            assert (await client.post(post_url, json=payload, headers=auth)).status == 400
        policy = {"keep_count": 3, "max_age_days": 0}
        assert (await client.post(post_url, json=policy, headers=auth)).status == 200
        assert (await (await client.get(get_url, headers=auth)).json())["policy"] == policy
    assert AccountSettingsStore(config.settings_file).get_memory_backup_policy() == policy
