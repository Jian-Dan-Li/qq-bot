from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import _cfg
from qq_voice_bridge import _logging, _media_temp, _vision_media, memory, stickers, tts_client
from qq_voice_bridge._logging import (
    RedactingLogFilter,
    configure_logging,
    get_log_storage_status,
    register_secret,
)
from qq_voice_bridge._media_temp import TempMediaManager
from qq_voice_bridge._memory_intelligence import analyze_utterance
from qq_voice_bridge._vision_media import (
    _CachedVisionImage,
    _DownloadedImage,
    _VisionDownloadCache,
    download_images_for_vision,
)
from qq_voice_bridge.long_memory import LongTermMemoryStore
from qq_voice_bridge.memory import ConversationMemoryStore
from qq_voice_bridge.models import ImageAttachment
from qq_voice_bridge.settings import AccountSettingsStore
from qq_voice_bridge.stickers import StickerStore
from qq_voice_bridge.tts_client import GPTSoVITSClient

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def _seed_v0(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(
            """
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
            INSERT INTO facts(id, account_id, chat_key, content, norm_hash, created_at, updated_at, last_hit_at)
            VALUES (42, 'a', 'private:u', '我喜欢喝拿铁', 'old-hash', '2025-01-01', '2025-01-01', '2025-01-01');
            """
        )


# ---------------------------------------------------------------------------
# long_memory.py fixes
# ---------------------------------------------------------------------------


def test_long_memory_file_db_enables_wal_and_passive_checkpoint(tmp_path):
    path = tmp_path / "memory.db"
    store = LongTermMemoryStore(path)
    fact = store.add_fact("a", "private:u", "用户喜欢喝拿铁")
    assert fact is not None
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        checkpoint = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        assert checkpoint is not None


def test_pre_v2_migration_backup_is_verified_and_pruneable(tmp_path):
    path = tmp_path / "memory.db"
    _seed_v0(path)
    store = LongTermMemoryStore(path)
    store.add_fact("a", "private:u", "用户喜欢喝拿铁")
    backups = store.list_backups()
    assert backups
    pre_v2 = backups[0]
    assert pre_v2["schema_version"] == 0
    assert pre_v2["verified"] is True and pre_v2["status"] == "verified"

    # An older v2 snapshot can be pruned once the newest pre-v2 backup is verified.
    older = tmp_path / "memory.backup-v2-100.db"
    other = LongTermMemoryStore(tmp_path / "other.db")
    other.add_fact("a", "private:u", "旧记录内容")
    other.backup_database(older)
    newest = tmp_path / f"memory.backup-v0-{time.time_ns()}.db"
    with closing(sqlite3.connect(newest)) as conn, conn:
        conn.execute("CREATE TABLE facts (id INTEGER PRIMARY KEY, account_id TEXT, content TEXT)")
        conn.execute("INSERT INTO facts VALUES (1, 'a', '旧')")
    removed = store.prune_backups(keep_count=1, max_age_days=0)
    assert older.name in removed
    assert not older.exists()
    assert store.list_backups()[0]["verified"] is True


def test_recall_with_single_char_synonym_still_uses_fts_and_finds_both(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    coffee = store.add_fact("a", "private:u", "我喜欢喝咖啡", kind="preference", slot="food_like")
    cat = store.add_fact("a", "private:u", "我喜欢猫", kind="preference", slot="hobby")
    rows = store.recall_facts("a", "private:u", "咖啡 喵咪", limit=5)
    assert {coffee.id, cat.id} <= {row.id for row in rows}


def test_recall_non_fts_fallback_is_capped_to_200_recent_rows(tmp_path):
    path = tmp_path / "memory.db"
    store = LongTermMemoryStore(path, max_facts_per_chat=1000)
    target = store.add_fact("a", "private:u", "猫目标旧记录", importance=0.99, pinned=True)
    for index in range(210):
        store.add_fact("a", "private:u", f"猫填充记录{index}", importance=0.1)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "UPDATE facts SET updated_at = '2020-01-01T00:00:00+00:00' WHERE id = ?",
            (target.id,),
        )
        conn.execute(
            "UPDATE facts SET updated_at = '2025-01-01T00:00:00+00:00' WHERE id <> ?",
            (target.id,),
        )
    rows = store.recall_facts("a", "private:u", "猫", limit=5)
    assert rows and all(row.id != target.id for row in rows)


def test_apply_tombstones_skips_unparseable_legacy_created_at(tmp_path):
    store = LongTermMemoryStore(tmp_path / "memory.db")
    fact = store.add_fact("a", "private:u", "用户喜欢喝拿铁")
    with closing(sqlite3.connect(tmp_path / "memory.db")) as conn, conn:
        conn.execute("UPDATE facts SET created_at = 'not-a-date' WHERE id = ?", (fact.id,))
    with store._write_transaction(tombstones=True) as conn:
        key = store._generation_keys("a", "private:u")[0]
        store._record_tombstone(conn, store._privacy_digest("scope", key))
        store._apply_tombstones(conn)
    assert [row.id for row in store.list_facts("a")] == [fact.id]


# ---------------------------------------------------------------------------
# _memory_intelligence.py narrowing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "我是觉得这个不错",
        "我每次都笑死",
        "我是说真的",
        "我是来帮忙的",
        "我是有点累",
        "我每天都很累",
        "群里每次都笑死",
    ],
)
def test_casual_phrases_do_not_match_job_or_schedule(text):
    assert analyze_utterance(text, speaker_id="u") is None


def test_real_job_and_schedule_assertions_are_preserved():
    assert analyze_utterance("我是医生").slot == "job"
    assert analyze_utterance("我不是教师").slot == "job"
    assert analyze_utterance("我的日程是2027-01-02去参观").slot == "schedule"
    assert analyze_utterance("我每周五去健身").slot == "schedule"
    group = analyze_utterance("本群约定周五讨论", speaker_id="101234", chat_type="group:1")
    assert group is not None and group.slot == "schedule"


# ---------------------------------------------------------------------------
# memory.py fixes
# ---------------------------------------------------------------------------


def test_orphan_temp_files_are_swept_but_fresh_and_non_regular_are_kept(tmp_path):
    path = tmp_path / "memory.json"
    old_tmp = tmp_path / ".memory.json.crashed.tmp"
    fresh_tmp = tmp_path / ".memory.json.fresh.tmp"
    other_tmp = tmp_path / ".other.json.crashed.tmp"
    dir_tmp = tmp_path / ".memory.json.fake.tmp"
    dir_tmp.mkdir()
    for item in (old_tmp, fresh_tmp, other_tmp):
        item.write_bytes(b"partial")
    now = time.time()
    os.utime(old_tmp, (now - 120, now - 120))
    os.utime(other_tmp, (now - 120, now - 120))

    ConversationMemoryStore(path)

    assert not old_tmp.exists()
    assert fresh_tmp.exists()
    assert other_tmp.exists()
    assert dir_tmp.exists()


def test_chat_clear_generations_are_lru_bounded(tmp_path):
    store = ConversationMemoryStore(tmp_path / "memory.json")
    for index in range(2100):
        store.clear_chat("a", f"private:{index}")
    assert len(store._chat_clear_generations) == store._MAX_CHAT_CLEAR_GENERATIONS
    assert ("a", "private:0") not in store._chat_clear_generations
    assert ("a", "private:2099") in store._chat_clear_generations
    assert store.get_clear_generation("a", "private:2099")[2] == 1


# ---------------------------------------------------------------------------
# _media_temp.py and tts_client.py fixes
# ---------------------------------------------------------------------------


def test_tts_cleanup_expired_files_defaults_to_temp_policy_ttl(tmp_path):
    cfg = replace(_cfg(tmp_path), uncertain_file_retention_sec=3600)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_temp_policy({"ttl_sec": 120})
    manager = TempMediaManager(cfg.outbox_dir, settings=settings, config=cfg)
    client = GPTSoVITSClient(cfg, temp_manager=manager)
    cfg.outbox_dir.mkdir(parents=True, exist_ok=True)
    old_file = cfg.outbox_dir / "tts-old.wav"
    old_file.write_bytes(b"x")
    now = time.time()
    os.utime(old_file, (now - 150, now - 150))

    assert client.cleanup_expired_files() == 1
    assert not old_file.exists()

    fresh_file = cfg.outbox_dir / "tts-fresh.wav"
    fresh_file.write_bytes(b"x")
    os.utime(fresh_file, (now - 50, now - 50))
    assert client.cleanup_expired_files() == 0
    assert client.cleanup_expired_files(retention_sec=30) == 1
    assert not fresh_file.exists()


def test_recover_orphans_respects_orphan_tmp_ttl_and_explicit_override(tmp_path):
    cfg = _cfg(tmp_path)
    settings = AccountSettingsStore(cfg.settings_file)
    settings.set_temp_policy({"ttl_sec": 100, "orphan_tmp_ttl_sec": 50})
    manager = TempMediaManager(cfg.outbox_dir, settings=settings, config=cfg)
    outbox = cfg.outbox_dir
    outbox.mkdir(parents=True, exist_ok=True)
    now = time.time()
    fresh_tmp = outbox / ".tts-fresh.wav.tmp"
    old_tmp = outbox / ".tts-old.wav.tmp"
    fresh_wav = outbox / "tts-fresh.wav"
    old_wav = outbox / "tts-old.wav"
    for item, age in ((fresh_tmp, 10), (old_tmp, 60), (fresh_wav, 10), (old_wav, 150)):
        item.write_bytes(b"x")
        os.utime(item, (now - age, now - age))

    assert manager.recover_orphans(now=now) == 2
    assert fresh_tmp.exists() and fresh_wav.exists()
    assert not old_tmp.exists() and not old_wav.exists()

    # Explicit max_age_sec=0 restores immediate orphan tmp cleanup.
    assert manager.recover_orphans(now=now, max_age_sec=0) == 1
    assert not fresh_tmp.exists()
    assert fresh_wav.exists()


# ---------------------------------------------------------------------------
# stickers.py fixes
# ---------------------------------------------------------------------------


def test_sticker_last_sent_is_bounded_lru(tmp_path):
    store = StickerStore(tmp_path / "stickers")
    store.save_upload("happy", "cat.png", PNG_BYTES)
    for index in range(600):
        assert store.pick("happy", f"chat:{index}") is not None
    assert len(store._last_sent) == 512
    assert "chat:0" not in store._last_sent
    assert "chat:599" in store._last_sent


def test_sticker_listing_degrades_cleanly_on_oserror(tmp_path, monkeypatch):
    store = StickerStore(tmp_path / "stickers")
    store.save_upload("happy", "cat.png", PNG_BYTES)
    assert store.summary()["total"] == 1
    cat_dir = store.root_dir / "happy"
    real_stat = Path.stat

    def deny(self, *args, **kwargs):
        if self == cat_dir:
            raise PermissionError("synthetic denied")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", deny)
    listing = store._category_listing("happy")
    assert listing.images == ()
    assert store.summary()["counts"]["happy"] == 0


# ---------------------------------------------------------------------------
# _vision_media.py fixes
# ---------------------------------------------------------------------------


def _cached_entry(scope: str, size: int, expires_at: float) -> _CachedVisionImage:
    attachment = ImageAttachment("image/png", "")
    result = _DownloadedImage(attachment, "https://img.example/a.png", ("https://img.example/a.png",), size)
    return _CachedVisionImage(scope, "https://img.example/a.png", result, expires_at)


def test_vision_cache_purges_expired_and_enforces_total_byte_cap():
    cache = _VisionDownloadCache(ttl_sec=10.0, max_entries=10, max_total_bytes=10)
    future = time.monotonic() + 1000
    expired = time.monotonic() - 10
    cache.put(("a", "u1"), _cached_entry("a", 1, expired))
    cache.put(("b", "u2"), _cached_entry("b", 4, future))
    assert cache.get(("a", "u1"), time.monotonic()) is None

    cache.put(("c", "u3"), _cached_entry("c", 4, future))
    cache.put(("d", "u4"), _cached_entry("d", 4, future))
    # 4 + 4 + 4 > 10 -> the oldest live entry (b) is evicted.
    assert cache.get(("b", "u2"), time.monotonic()) is None
    assert cache.get(("c", "u3"), time.monotonic()) is not None
    assert cache.get(("d", "u4"), time.monotonic()) is not None
    assert sum(entry.result.size for entry in cache._entries.values()) <= 10


@pytest.mark.asyncio
async def test_download_images_for_vision_runs_concurrently_in_order(monkeypatch):
    started = asyncio.Event()
    gate = asyncio.Event()
    active = 0
    max_active = 0
    calls: list[str] = []

    async def fake_acquire(raw_url, *, max_bytes, timeout_sec, allowed_hosts, url_validator, scope_key):
        nonlocal active, max_active
        calls.append(raw_url)
        active += 1
        max_active = max(max_active, active)
        if active >= 2:
            started.set()
        try:
            await gate.wait()
            return ImageAttachment("image/png", raw_url)
        finally:
            active -= 1

    monkeypatch.setattr(_vision_media, "_acquire_vision_image", fake_acquire)
    urls = [f"https://img.example/{index}.png" for index in range(3)]
    task = asyncio.create_task(download_images_for_vision(urls, max_images=3))
    await asyncio.wait_for(started.wait(), 2)
    assert max_active >= 2
    gate.set()
    results = await asyncio.wait_for(task, 2)
    assert [item.data_b64 for item in results] == urls
    assert calls == urls


@pytest.mark.asyncio
async def test_download_images_for_vision_respects_max_images(monkeypatch):
    calls: list[str] = []

    async def fake_acquire(raw_url, *, max_bytes, timeout_sec, allowed_hosts, url_validator, scope_key):
        calls.append(raw_url)
        return ImageAttachment("image/png", raw_url)

    monkeypatch.setattr(_vision_media, "_acquire_vision_image", fake_acquire)
    urls = [f"https://img.example/{index}.png" for index in range(4)]
    results = await download_images_for_vision(urls, max_images=2)
    assert [item.data_b64 for item in results] == urls[:2]
    assert calls == urls[:2]


# ---------------------------------------------------------------------------
# _logging.py (new module)
# ---------------------------------------------------------------------------


def test_redacting_filter_redacts_patterns_and_registered_secrets():
    secret = f"custom-{uuid.uuid4().hex}"
    global_secret = f"global-{uuid.uuid4().hex}"
    register_secret(global_secret)
    log_filter = RedactingLogFilter(secrets=(secret, "abc"))
    samples = [
        "Bearer abcdef123456",
        "Basic dXNlcjpwYXNz",
        "sk-1234567890abcdef",
        "token=abc123secret",
        "api_key=xyz-secret",
        "key=plain-key",
        "secret=hidden-value",
        "password=hunter2",
        secret,
        global_secret,
    ]
    for sample in samples:
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "value %s", (sample,), None)
        assert log_filter.filter(record) is True
        rendered = record.getMessage()
        assert sample not in rendered
        assert "[redacted]" in rendered
        assert secret not in record.msg and secret not in str(record.args)
    # Values shorter than 4 characters are not registered as explicit secrets.
    short = logging.LogRecord("test", logging.INFO, __file__, 1, "abc", (), None)
    log_filter.filter(short)
    assert short.getMessage() == "abc"


def test_redacting_filter_never_crashes_on_formatting_errors():
    log_filter = RedactingLogFilter(secrets=("super-secret",))
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "%d %s", ("not-an-int",), None)
    assert log_filter.filter(record) is True
    assert "not-an-int" in record.getMessage()
    record2 = logging.LogRecord("test", logging.INFO, __file__, 1, "%(missing)s", {}, None)
    assert log_filter.filter(record2) is True


def test_configure_logging_is_idempotent_and_redacts(capsys):
    logger = logging.getLogger(f"qvb-phase8-{uuid.uuid4().hex}")
    stream = io.StringIO()
    secret = f"token-value-{uuid.uuid4().hex}"
    try:
        configure_logging(verbose=True, stream=stream, logger_obj=logger, secrets=(secret,))
        configure_logging(verbose=True, stream=stream, logger_obj=logger, secrets=(secret,))
        managed = [h for h in logger.handlers if getattr(h, "_qvb_managed", False)]
        assert len(managed) == 1
        assert logger.level == logging.DEBUG
        assert any(isinstance(f, RedactingLogFilter) for f in managed[0].filters)
        logger.debug("once-only %s token=abc123 Bearer zzzzzz", secret)
        output = stream.getvalue()
        assert output.count("once-only") == 1
        assert secret not in output
        assert "abc123" not in output
        assert "zzzzzz" not in output
        assert "[redacted]" in output
    finally:
        for handler in list(logger.handlers):
            if getattr(handler, "_qvb_managed", False):
                logger.removeHandler(handler)
                handler.close()


def test_configure_logging_file_rotation_and_path_free_status(tmp_path):
    logger = logging.getLogger(f"qvb-phase8-file-{uuid.uuid4().hex}")
    log_path = tmp_path / "secret-host-dir" / "bridge.log"
    try:
        configure_logging(
            log_file=log_path,
            max_bytes=1024,
            backup_count=2,
            stream=io.StringIO(),
            logger_obj=logger,
        )
        managed = [h for h in logger.handlers if getattr(h, "_qvb_managed", False)]
        assert len(managed) == 2
        for _ in range(60):
            logger.info("%s", "x" * 200)
        status = get_log_storage_status(log_path, max_bytes=1024, backup_count=2)
        assert status["mode"] == "rotating_file"
        assert status["enabled"] is True
        assert status["file_name"] == "bridge.log"
        assert status["active_bytes"] > 0
        assert status["rotated_count"] >= 1
        assert status["total_bytes"] >= status["active_bytes"]
        assert status["max_bytes"] == 1024
        assert status["backup_count"] == 2
        assert status["redaction_enabled"] is True
        serialized = json.dumps(status)
        assert str(tmp_path) not in serialized
        assert "secret-host-dir" not in serialized
    finally:
        for handler in list(logger.handlers):
            if getattr(handler, "_qvb_managed", False):
                logger.removeHandler(handler)
                handler.close()


def test_get_log_storage_status_stream_only_and_validation():
    status = get_log_storage_status(None)
    assert status == {
        "mode": "stream_only",
        "enabled": False,
        "file_name": None,
        "active_bytes": 0,
        "rotated_count": 0,
        "total_bytes": 0,
        "max_bytes": 10 * 1024 * 1024,
        "backup_count": 5,
        "redaction_enabled": True,
    }
    logger = logging.getLogger(f"qvb-phase8-val-{uuid.uuid4().hex}")
    for bad in (
        {"max_bytes": True},
        {"max_bytes": -1},
        {"max_bytes": 512},
        {"max_bytes": "1024"},
        {"backup_count": True},
        {"backup_count": -1},
        {"backup_count": 1.5},
    ):
        with pytest.raises(ValueError):
            configure_logging(logger_obj=logger, stream=io.StringIO(), **bad)
    # Zero is accepted for max_bytes/backup_count (rotation disabled).
    configure_logging(
        logger_obj=logger,
        stream=io.StringIO(),
        max_bytes=0,
        backup_count=0,
    )
    for handler in list(logger.handlers):
        if getattr(handler, "_qvb_managed", False):
            logger.removeHandler(handler)
            handler.close()
