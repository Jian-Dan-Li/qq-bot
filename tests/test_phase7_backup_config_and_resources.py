import json
import os
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from qq_voice_bridge import _backup_manager as backups
from qq_voice_bridge._backup_manager import BackupManager, backup_policy_defaults, validate_backup_policy
from qq_voice_bridge._config_history import (
    ConfigHistoryStore, ConfigRevisionConflictError, compute_config_diff,
    sanitize_config_snapshot, validate_cross_field_config,
)
from qq_voice_bridge.config import BridgeConfig


TABLES = {
    "long_memory.db": ("facts",),
    "llm_budget.db": ("attempts",),
    "scheduler.db": ("scheduled_tasks", "task_executions"),
    "proactive_state.db": ("deliveries",),
}


def make_db(path):
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        for table in TABLES[path.name]:
            db.execute(f"CREATE TABLE {table}(payload BLOB)")
            db.execute(f"INSERT INTO {table} VALUES(zeroblob(300000))")
        db.commit()


@pytest.mark.parametrize("key", ["interval_hours", "max_age_days", "keep_count", "max_total_mb"])
@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), 0, -1])
def test_policy(key, bad):
    assert validate_backup_policy({}) == backup_policy_defaults() == dict(
        enabled=True, interval_hours=24, keep_count=5, max_age_days=30, max_total_mb=128)
    with pytest.raises(ValueError):
        validate_backup_policy({key: bad})


def test_online_snapshots_and_drills(tmp_path, monkeypatch):
    manager = BackupManager(tmp_path, proactive_tables=("deliveries",))
    for name in TABLES:
        make_db(tmp_path / name)
    for name in ("account_modes.json", "memory.json"):
        (tmp_path / name).write_bytes(b'{"version":1}')
    stop = threading.Event()
    ready = threading.Barrier(5)

    def write(name):
        table = TABLES[name][0]
        with closing(sqlite3.connect(tmp_path / name, timeout=1)) as db:
            ready.wait(timeout=10)
            durations = []
            while True:
                started = time.monotonic()
                db.execute(f"INSERT INTO {table} VALUES(1)")
                db.commit()
                assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] >= 2
                durations.append(time.monotonic() - started)
                if stop.wait(.004):
                    return durations

    with ThreadPoolExecutor(4) as pool:
        writers = [pool.submit(write, name) for name in TABLES]
        ready.wait(timeout=10)
        try:
            results = manager.backup_all()
        finally:
            stop.set()
        for writer in writers:
            assert max(writer.result()) < 2

    assert len(results) == 6
    original = tempfile.TemporaryDirectory
    drills = []

    def track(**kwargs):
        directory = original(**kwargs)
        drills.append(Path(directory.name))
        return directory

    monkeypatch.setattr(backups.tempfile, "TemporaryDirectory", track)
    for name, snapshot in results.items():
        source = tmp_path / name
        before = source.read_bytes()
        assert manager.verify_backup(snapshot)
        report = manager.run_restore_drill(snapshot)
        assert report["ok"]
        assert set(report["row_counts"]) == set(TABLES.get(name, ()))
        assert all(n > 0 for n in report["row_counts"].values())
        assert before == source.read_bytes()
        assert not manager.verify_backup(source)
        assert not drills[-1].is_relative_to(tmp_path)
        assert not drills[-1].exists()
    results["memory.json"].write_bytes(b'{"bad":NaN}')
    assert not manager.run_restore_drill(results["memory.json"])["ok"]
    assert not drills[-1].exists()
    assert not manager.verify_backup(results["memory.json"])
    results["long_memory.db"].write_bytes(results["scheduler.db"].read_bytes())
    assert not manager.verify_backup(results["long_memory.db"])


def test_write_between_backup_pages(tmp_path, monkeypatch):
    path = tmp_path / "long_memory.db"
    make_db(path)
    connect = sqlite3.connect
    writes = []

    class ObservedConnection(sqlite3.Connection):
        def backup(self, dst, *, pages, progress, sleep):
            assert (pages, sleep) == (50, .01)

            def observe(status, remaining, total):
                progress(status, remaining, total)
                if remaining and not writes:
                    with closing(connect(path, timeout=0)) as writer:
                        writer.execute("INSERT INTO facts VALUES(1)")
                        writer.commit()
                        writes.append(True)

            super().backup(dst, pages=pages, sleep=sleep, progress=observe)

    with closing(connect(path)) as db:
        db.execute("PRAGMA journal_mode=DELETE")
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, factory=ObservedConnection, **kw))
    manager = BackupManager(tmp_path)
    snapshot = manager.create_backup(path)
    assert writes and manager.run_restore_drill(snapshot)["row_counts"] == {"facts": 2}


def test_corrupt_and_missing(tmp_path):
    manager = BackupManager(tmp_path)
    path = tmp_path / "long_memory.db"
    missing = tmp_path / "scheduler.db"
    raw = b"damaged" * 500
    path.write_bytes(raw)
    assert manager.audit_databases()[path.name]["status"] == "corrupt"
    assert manager.backup_all() == {path.name: None}
    reports = manager.run_wal_maintenance([path, missing])["databases"]
    assert reports[path.name]["status"] == "corrupt"
    assert reports[missing.name]["status"] == "missing"
    assert path.read_bytes() == raw and not missing.exists()
    assert not list(manager.backup_dir.iterdir())


def test_passive_checkpoint(tmp_path):
    manager = BackupManager(tmp_path)
    path = tmp_path / "llm_budget.db"
    make_db(path)
    with closing(sqlite3.connect(path)) as db:
        db.execute("INSERT INTO attempts VALUES(1)")
        db.commit()
        assert manager.audit_databases()[path.name]["wal_bytes"] > 0
        result = manager.run_wal_maintenance([path])
        item = result["databases"][path.name]
        assert item["checkpoint"][0] == 0
        assert result["free_bytes"] > 0
        assert result["total_bytes"] == item["size_bytes"] + item["wal_bytes"] > 0


@pytest.mark.parametrize("policy", [{"keep_count": 1}, {"max_age_days": 1}, {"max_total_mb": 1}])
def test_prune(tmp_path, policy):
    manager = BackupManager(tmp_path, policy=policy)
    source = tmp_path / "memory.json"
    source.write_text(json.dumps({"x": "a" * 600000}))
    old = manager.create_backup(source)
    if "max_age_days" in policy:
        os.utime(old, (1, 1))
    new = manager.create_backup(source)
    other = tmp_path / "account_modes.json"
    other.write_bytes(b"{}")
    only = manager.create_backup(other)
    unmanaged = manager.backup_dir / "manual-memory.json"
    unmanaged.write_bytes(b"manual")
    original = new.read_bytes()
    new.write_bytes(b"!")
    assert manager.prune_backups() == [] and old.exists()
    new.write_bytes(original)
    assert manager.prune_backups() == [old.name]
    assert not old.exists() and manager.verify_backup(new) and only.exists()
    assert unmanaged.read_bytes() == b"manual"


@pytest.mark.parametrize("bad", [
    {"admin_host": "0.0.0.0"}, {"admin_port": True}, {"group_cooldown_sec": False},
    {"proactive_policy": {"enabled": True}},
    {"proactive_policy": {"hourly_limit": 5, "daily_limit": 4}},
    {"proactive_policy": {"timezone": "Invalid/Zone"}},
    {"quiet_start": "26:30"}, {"quiet_start": "12:00", "quiet_end": "12:00"},
    {"backup_policy": {"max_total_mb": 1}}, {"sticker_prob": float("nan")},
    {"group_policies": {"123": {"digest_time": "24:10"}}},
])
def test_invalid_config_and_rollback(tmp_path, bad):
    assert not validate_cross_field_config(bad)["ok"]
    store = ConfigHistoryStore(tmp_path / "history.json")
    current = {"sticker_enabled": True}
    if "sticker_prob" in bad:
        with pytest.raises(ValueError):
            store.record_change("settings", current, bad)
        assert not store.path.exists()
        return
    store.record_change("settings", current, bad)
    raw = store.path.read_bytes()
    with pytest.raises(ValueError):
        store.prepare_rollback(1, current)
    assert current == {"sticker_enabled": True} and store.path.read_bytes() == raw


def test_runtime_model_and_effect():
    runtime = BridgeConfig(llm_strong_model="costly")
    policy = {"model_cost_classes": {"gemini:costly": "paid"}}
    snapshot = {"llm_policy": policy, "admin_host": "::1", "sticker_enabled": True}
    assert not validate_cross_field_config(snapshot, runtime)["ok"]
    policy["authorized_paid_models"] = ["costly"]
    report = validate_cross_field_config(snapshot, runtime)
    assert report["ok"] and report["restart_fields"] == ["admin_host"]
    assert report["hot_fields"] == ["llm_policy", "sticker_enabled"]


def test_redaction_history_and_patch(tmp_path):
    store = ConfigHistoryStore(tmp_path / "history.json", max_entries=2)
    hidden = {name: "sensitive" for name in ("Token", "apiKEY", "secret", "Password",
                                             "AUTHORIZATION", "cookie", "tts_ref_audio")}
    hidden["note"] = [r"C:\private\sensitive.wav", "/private/sensitive", {"cookie": "sensitive"}]
    assert "sensitive" not in json.dumps(sanitize_config_snapshot(hidden))
    first = {"sticker_enabled": False, "admin_token": "sensitive", "backup_policy": {"keep_count": 2}}
    second = {"sticker_enabled": True, "admin_port": 8787}
    assert store.record_change("prefs", hidden, first, expected_revision=0, summary="copied sensitive") == 1
    assert store.record_change("prefs", first, second, expected_revision=1) == 2
    assert "sensitive" not in store.path.read_text(encoding="utf-8")
    assert store.get_revision(1)["actor"] == "admin"
    assert store.list_history(1, 1)[0]["revision"] == 1
    changes = store.diff_revisions(1, 2)
    assert changes == compute_config_diff(first, second)
    assert [(c["path"], c["effect"]) for c in changes] == [
        ("admin_port", "restart_required"), ("backup_policy.keep_count", "hot_reload"),
        ("sticker_enabled", "hot_reload")]
    assert store.prepare_rollback(1, second) == {"sticker_enabled": False, "backup_policy": {"keep_count": 2}}
    store.record_change("prefs", second, {})
    assert [e["revision"] for e in store.list_history()] == [3, 2]


def test_stale_writes_and_corrupt_history(tmp_path):
    path = tmp_path / "history.json"

    def record(_):
        try:
            return ConfigHistoryStore(path).record_change("x", {}, {}, expected_revision=0)
        except ConfigRevisionConflictError:
            return "conflict"

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(record, range(8)))
    assert results.count("conflict") == 7
    store = ConfigHistoryStore(path)
    assert store.current_revision() == 1
    for raw in (b"{", b"[]", b'[{"revision":1}]', b"\xff"):
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            store.record_change("x", {}, {})
        assert path.read_bytes() == raw


def test_rollback_rejects_masked_list(tmp_path):
    store = ConfigHistoryStore(tmp_path / "history.json")
    store.record_change("access", {}, {"allowed_private_qq": ["/private/example"]})
    assert "/private/example" not in store.path.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        store.prepare_rollback(1, {})


def test_failed_atomic_write_keeps_history(tmp_path, monkeypatch):
    store = ConfigHistoryStore(tmp_path / "history.json")
    store.record_change("prefs", {}, {"sticker_enabled": True})
    original = store.path.read_bytes()
    files = set(tmp_path.iterdir())

    def fail(*args):
        raise OSError

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        store.record_change("prefs", {}, {"admin_port": 9999})
    assert store.path.read_bytes() == original and set(tmp_path.iterdir()) == files
