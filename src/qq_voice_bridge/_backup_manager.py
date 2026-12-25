"""Local snapshots. No operation restores into a live database."""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path

from .soma.store import SOMA_TABLES, SCHEMA_VERSION

_TABLES = {
    "long_memory.db": ("facts",),
    "llm_budget.db": ("attempts",),
    "scheduler.db": ("scheduled_tasks", "task_executions"),
    "soma.db": SOMA_TABLES,
    "proactive_state.db": (),
}
_FILES = (*_TABLES, "account_modes.json", "memory.json")
_NAME = re.compile(r"qvb-(\d{19})-[0-9a-f]{32}-(.+)")
_LOCK = threading.RLock()


def backup_policy_defaults():
    return dict(enabled=True, interval_hours=24, keep_count=5, max_age_days=30, max_total_mb=128)


def validate_backup_policy(policy):
    defaults = backup_policy_defaults()
    if not isinstance(policy, dict) or policy.keys() - defaults.keys():
        raise ValueError("Invalid backup policy")
    result = defaults | policy
    if type(result["enabled"]) is not bool:
        raise ValueError("Invalid enabled flag")
    for key in defaults.keys() - {"enabled"}:
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"Invalid {key}")
    return result


def _open(path, mode="ro"):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode,
                                   uri=True, timeout=2.0))


def _size(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _invalid_number(_):
    raise ValueError("Invalid JSON number")


def _inspect(path, required, *, live=False, counts=False):
    if path.suffix == ".json":
        with path.open(encoding="utf-8") as stream:
            if not isinstance(json.load(stream, parse_constant=_invalid_number), dict):
                raise ValueError("Expected JSON object")
        return {}
    if path.stat().st_size == 0:
        raise ValueError("Empty database")
    # Standalone backups have no WAL. Live reads must see committed WAL frames.
    with _open(path, "ro" if live else "ro&immutable=1") as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        # Live audit favors quick_check so busy writers cannot stall the admin UI.
        # Backups and restore drills still run the full integrity check.
        pragma = "PRAGMA quick_check" if live else "PRAGMA integrity_check"
        if db.execute(pragma).fetchall() != [("ok",)]:
            raise ValueError("Integrity check failed")
        tables = {row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT GLOB 'sqlite_*'"
        )}
        if not tables or not tables.issuperset(required):
            raise ValueError("Missing tables")
        if "soma_meta" in required and "soma_generations" in required:
            row = db.execute("SELECT value FROM soma_meta WHERE key='schema_version'").fetchone()
            try:
                version = int(row[0]) if row is not None else None
            except (TypeError, ValueError):
                version = None
            if version != SCHEMA_VERSION:
                raise ValueError("Unsupported schema")
        rows = {}
        if counts:
            for table in sorted(tables):
                quoted = table.replace('"', '""')
                rows[table] = db.execute(f'SELECT COUNT(*) FROM "{quoted}"').fetchone()[0]
        return rows


def _status(exc):
    code = getattr(exc, "sqlite_errorcode", 0) or 0
    if isinstance(code, int):
        code &= 255
    if isinstance(exc, ValueError) or code in (
        sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_CORRUPT,
    ):
        return "corrupt"
    if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return "busy"
    return "unavailable"


class BackupManager:
    def __init__(self, data_dir, *, policy=None, proactive_tables=(), backup_dir=None, sources=None):
        self.data_dir = Path(data_dir).resolve()
        self.backup_dir = self.data_dir / "backups" if backup_dir is None else Path(backup_dir).absolute()
        if sources is None:
            sources = {name: self.data_dir / name for name in _FILES}
        if sources.keys() - set(_FILES):
            raise ValueError("Unmanaged source")
        self.sources = {k: Path(v).absolute() for k, v in sources.items() if str(v) != ":memory:"}
        self.policy = validate_backup_policy({} if policy is None else policy)
        self.tables = {**_TABLES, "proactive_state.db": tuple(proactive_tables)}

    def _directory(self):
        self.backup_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.backup_dir.resolve() != self.backup_dir:
            raise ValueError("Unsafe backup directory")
        if os.name != "nt":
            self.backup_dir.chmod(0o700)

    def _source(self, path):
        match = _NAME.fullmatch(path.name)
        name = match[2] if match else path.name
        if (name not in _FILES or path.is_symlink() or not path.is_file()
                or path.resolve().parent != self.backup_dir):
            raise ValueError("Unmanaged backup")
        return name

    def create_backup(self, source):
        """Explicit manual snapshot. Only the six registered sources are accepted."""
        source = Path(source)
        if source.parent == Path(".") and source.name in self.sources:
            name = source.name
            source = self.sources[name]
        else:
            name = next((k for k, path in self.sources.items() if path == source.absolute()), None)
        if name is None or source.is_symlink() or source.resolve() != source.absolute():
            raise ValueError("Unmanaged source")
        if not source.is_file() or not source.stat().st_size:
            raise ValueError("Missing or empty source")
        with _LOCK:
            self._directory()
            with tempfile.TemporaryDirectory(dir=self.backup_dir) as tmp:
                stage = Path(tmp) / name
                if name in self.tables:
                    deadline = time.monotonic() + 60

                    def progress(status, remaining, total):
                        if status != sqlite3.SQLITE_DONE and time.monotonic() > deadline:
                            raise TimeoutError("Backup deadline exceeded")

                    with _open(source) as src, closing(sqlite3.connect(stage)) as dst:
                        src.backup(dst, pages=50, sleep=0.01, progress=progress)
                else:
                    shutil.copyfile(source, stage)
                _inspect(stage, self.tables.get(name, ()))
                target = self.backup_dir / f"qvb-{time.time_ns()}-{uuid.uuid4().hex}-{name}"
                os.replace(stage, target)
                return target

    def backup_all(self):
        """Run one enabled cycle. Scheduling is the caller's responsibility."""
        results = {}
        if not self.policy["enabled"]:
            return results
        for name, source in self.sources.items():
            if source.is_file():
                try:
                    results[name] = self.create_backup(name)
                except (OSError, sqlite3.Error, ValueError, RecursionError):
                    results[name] = None
        if results and all(results.values()):
            self.prune_backups()
        return results

    def verify_backup(self, backup_path):
        path = Path(backup_path)
        try:
            name = self._source(path)
            _inspect(path, self.tables.get(name, ()))
            return True
        except (OSError, sqlite3.Error, ValueError, RecursionError):
            return False

    def run_restore_drill(self, backup_path):
        path = Path(backup_path)
        try:
            name = self._source(path)
            with tempfile.TemporaryDirectory(prefix="qvb-drill-") as tmp:
                restored = Path(tmp) / name
                shutil.copyfile(path, restored)
                rows = _inspect(restored, self.tables.get(name, ()), counts=True)
                return {"ok": True, "row_counts": rows}
        except (OSError, sqlite3.Error, ValueError, RecursionError):
            return {"ok": False, "row_counts": {}}

    def prune_backups(self):
        """Keep the newest verified snapshot per source even above the global cap."""
        with _LOCK:
            self._directory()
            groups = {}
            for path in self.backup_dir.iterdir():
                match = _NAME.fullmatch(path.name)
                if match and match[2] in _FILES and path.is_file() and not path.is_symlink():
                    groups.setdefault(match[2], []).append(path)
            total = sum(_size(p) for group in groups.values() for p in group)
            cutoff = time.time() - self.policy["max_age_days"] * 86400
            candidates = []
            for group in groups.values():
                newest, *older = sorted(group, reverse=True)
                if not self.verify_backup(newest):
                    # Skip only this source group; other sources can still be pruned.
                    continue
                for rank, path in enumerate(older, 2):
                    expired = path.stat().st_mtime < cutoff or rank > self.policy["keep_count"]
                    candidates.append((not expired, path))
            removed = []
            for optional, path in sorted(candidates):
                if optional and total <= self.policy["max_total_mb"] * 1024**2:
                    break
                size = path.stat().st_size
                path.unlink()
                total -= size
                removed.append(path.name)
            return removed

    def audit_databases(self, db_paths=None):
        reports = {}
        paths = (p for k, p in self.sources.items() if k in self.tables) if db_paths is None else db_paths
        for path in map(Path, paths):
            if path.name in reports:
                raise ValueError("Ambiguous database name")
            report = reports[path.name] = {"status": "missing", "size_bytes": 0, "wal_bytes": 0}
            try:
                if path.is_symlink() or not path.is_file() or path.suffix != ".db":
                    continue
                report.update(size_bytes=_size(path), wal_bytes=_size(Path(str(path) + "-wal")))
                name = next((k for k, v in self.sources.items() if v == path.absolute()), path.name)
                _inspect(path, self.tables.get(name, ()), live=True)
                report["status"] = "ok"
            except (OSError, sqlite3.Error, ValueError) as exc:
                report["status"] = _status(exc)
        return reports

    def run_wal_maintenance(self, db_paths=None):
        paths = ([p for k, p in self.sources.items() if k in self.tables] if db_paths is None
                 else list(map(Path, db_paths)))
        reports = self.audit_databases(paths)
        for path in paths:
            report = reports[path.name]
            if report["status"] != "ok" or path.suffix != ".db":
                continue
            try:
                with _open(path, "rw") as db:
                    report["checkpoint"] = db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
                report.update(size_bytes=_size(path), wal_bytes=_size(Path(str(path) + "-wal")))
            except (sqlite3.Error, OSError) as exc:
                report["status"] = _status(exc)
        return {"databases": reports, "free_bytes": shutil.disk_usage(self.data_dir).free,
                "total_bytes": sum(r["size_bytes"] + r["wal_bytes"] for r in reports.values())}
