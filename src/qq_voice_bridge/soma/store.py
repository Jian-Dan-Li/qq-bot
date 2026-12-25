"""SQLite persistence. Nested operations share the outer transaction.

Writes use ``BEGIN IMMEDIATE`` while pure reads use ``BEGIN DEFERRED`` so
concurrent readers never contend for the write lock.
"""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sqlite3
import threading

from .models import (ActivityBlock, BodyState, ChatMood, LifeEvent, MindState,
                     RelationState, RhythmPlan, SomaScope, label, number)

SCHEMA_VERSION = 2

SOMA_TABLES = (
    "soma_meta",
    "soma_personas",
    "soma_chat_states",
    "soma_relations",
    "soma_events",
    "soma_timeline",
    "soma_generations",
    "soma_relation_revisions",
    "soma_event_contributions",
    "soma_pending_invalidation",
)

_SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS soma_meta(
 key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS soma_personas(
 account_id TEXT NOT NULL, persona_id TEXT NOT NULL, body_json TEXT NOT NULL,
 mind_json TEXT NOT NULL, rhythm_json TEXT NOT NULL, revision INTEGER NOT NULL,
 reset_generation INTEGER NOT NULL, last_advanced_at REAL NOT NULL, updated_at REAL NOT NULL,
 PRIMARY KEY(account_id,persona_id));
CREATE TABLE IF NOT EXISTS soma_chat_states(
 account_id TEXT NOT NULL, persona_id TEXT NOT NULL, scope_key TEXT NOT NULL, chat_type TEXT NOT NULL,
 valence_offset REAL NOT NULL, arousal_offset REAL NOT NULL, tension_offset REAL NOT NULL,
 activity_density REAL NOT NULL, last_message_at REAL NOT NULL, updated_at REAL NOT NULL,
 PRIMARY KEY(account_id,persona_id,scope_key));
CREATE TABLE IF NOT EXISTS soma_relations(
 account_id TEXT NOT NULL, persona_id TEXT NOT NULL, target_key TEXT NOT NULL, chat_type TEXT NOT NULL,
 familiarity REAL NOT NULL, trust REAL NOT NULL, closeness REAL NOT NULL, comfort REAL NOT NULL,
 hurt REAL NOT NULL, tension REAL NOT NULL, last_interaction REAL NOT NULL, interaction_count INTEGER NOT NULL,
 daily_date TEXT NOT NULL, daily_gain REAL NOT NULL, cooldowns_json TEXT NOT NULL, revision INTEGER NOT NULL,
 reset_generation INTEGER NOT NULL, updated_at REAL NOT NULL,
 PRIMARY KEY(account_id,persona_id,target_key));
CREATE TABLE IF NOT EXISTS soma_events(
 id INTEGER PRIMARY KEY AUTOINCREMENT, account_id TEXT NOT NULL, persona_id TEXT NOT NULL,
 scope_key TEXT NOT NULL, phase TEXT NOT NULL, stable_event_id TEXT NOT NULL,
 event_category TEXT NOT NULL, source_memory_id TEXT NOT NULL, invalidated INTEGER DEFAULT 0,
 created_at REAL NOT NULL, UNIQUE(account_id,persona_id,scope_key,phase,stable_event_id));
CREATE TABLE IF NOT EXISTS soma_timeline(
 id INTEGER PRIMARY KEY AUTOINCREMENT, account_id TEXT NOT NULL, persona_id TEXT NOT NULL,
 timestamp REAL NOT NULL, activity TEXT NOT NULL, event_type TEXT NOT NULL, summary TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS soma_event_time ON soma_events(account_id,persona_id,created_at,id);
CREATE INDEX IF NOT EXISTS soma_life_time ON soma_timeline(account_id,persona_id,timestamp,id);
"""

_SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS soma_generations(
 account_id TEXT NOT NULL, persona_id TEXT NOT NULL, scope_key TEXT NOT NULL, target_key TEXT NOT NULL,
 epoch INTEGER NOT NULL, updated_at REAL NOT NULL,
 PRIMARY KEY(account_id,persona_id,scope_key,target_key));
CREATE TABLE IF NOT EXISTS soma_relation_revisions(
 account_id TEXT NOT NULL, persona_id TEXT NOT NULL, target_key TEXT NOT NULL,
 last_revision INTEGER NOT NULL,
 PRIMARY KEY(account_id,persona_id,target_key));
CREATE TABLE IF NOT EXISTS soma_event_contributions(
 account_id TEXT NOT NULL, persona_id TEXT NOT NULL, scope_key TEXT NOT NULL, target_key TEXT NOT NULL,
 stable_event_id TEXT NOT NULL, source_memory_id TEXT NOT NULL,
 dv REAL NOT NULL, da REAL NOT NULL, dt REAL NOT NULL, created_at REAL NOT NULL,
 invalidated INTEGER DEFAULT 0,
 PRIMARY KEY(account_id,persona_id,scope_key,stable_event_id));
CREATE TABLE IF NOT EXISTS soma_pending_invalidation(
 account_id TEXT NOT NULL, scope_key TEXT NOT NULL, memory_id TEXT NOT NULL,
 created_at REAL NOT NULL,
 PRIMARY KEY(account_id,scope_key,memory_id));
CREATE INDEX IF NOT EXISTS soma_contrib_time ON soma_event_contributions(account_id,persona_id,created_at);
"""

_SCHEMA = _SCHEMA_V1 + _SCHEMA_V2

_MIGRATIONS = {1: _SCHEMA_V1, 2: _SCHEMA_V2}

_REQUIRED_COLUMNS = {
    "soma_meta": ("key", "value"),
    "soma_personas": ("account_id", "persona_id", "body_json", "mind_json", "rhythm_json",
                      "revision", "reset_generation", "last_advanced_at", "updated_at"),
    "soma_chat_states": ("account_id", "persona_id", "scope_key", "chat_type",
                         "valence_offset", "arousal_offset", "tension_offset",
                         "activity_density", "last_message_at", "updated_at"),
    "soma_relations": ("account_id", "persona_id", "target_key", "chat_type", "familiarity",
                       "trust", "closeness", "comfort", "hurt", "tension", "last_interaction",
                       "interaction_count", "scored_count", "daily_date", "daily_gain",
                       "cooldowns_json", "revision", "reset_generation", "updated_at"),
    "soma_events": ("id", "account_id", "persona_id", "scope_key", "phase", "stable_event_id",
                    "event_category", "source_memory_id", "invalidated", "created_at"),
    "soma_timeline": ("id", "account_id", "persona_id", "timestamp", "activity", "event_type", "summary"),
    "soma_generations": ("account_id", "persona_id", "scope_key", "target_key", "epoch", "updated_at"),
    "soma_relation_revisions": ("account_id", "persona_id", "target_key", "last_revision"),
    "soma_event_contributions": ("account_id", "persona_id", "scope_key", "target_key",
                                 "stable_event_id", "source_memory_id", "dv", "da", "dt",
                                 "created_at", "invalidated"),
    "soma_pending_invalidation": ("account_id", "scope_key", "memory_id", "created_at"),
}

_REQUIRED_PK = {
    "soma_meta": ("key",),
    "soma_personas": ("account_id", "persona_id"),
    "soma_chat_states": ("account_id", "persona_id", "scope_key"),
    "soma_relations": ("account_id", "persona_id", "target_key"),
    "soma_events": ("id",),
    "soma_timeline": ("id",),
    "soma_generations": ("account_id", "persona_id", "scope_key", "target_key"),
    "soma_relation_revisions": ("account_id", "persona_id", "target_key"),
    "soma_event_contributions": ("account_id", "persona_id", "scope_key", "stable_event_id"),
    "soma_pending_invalidation": ("account_id", "scope_key", "memory_id"),
}

_REQUIRED_INDEXES = ("soma_event_time", "soma_life_time", "soma_relation_recent")
_REQUIRED_UNIQUE = {
    "soma_events": ("account_id", "persona_id", "scope_key", "phase", "stable_event_id"),
}

_EPOCH_BITS = 15
_EPOCH_MASK = (1 << _EPOCH_BITS) - 1


def _scope_key_for_target(target_key):
    if target_key.startswith("group:") and ":user:" in target_key:
        return target_key.split(":user:", 1)[0]
    return target_key


def _chat_scope_key(target_key):
    return _scope_key_for_target(target_key)


class SomaStorageError(RuntimeError):
    pass


class SomaRevisionConflictError(RuntimeError):
    status_code = 409


def check_revision(expected, actual):
    if expected is not None and number(expected, 0, integer=True) != actual:
        raise SomaRevisionConflictError("Stale Soma revision")


@dataclass(frozen=True)
class PersonaState:
    account_id: str
    persona_id: str
    body: BodyState
    mind: MindState
    rhythm: RhythmPlan
    revision: int = 0
    reset_generation: int = 0
    last_advanced_at: float = 0
    updated_at: float = 0

    @property
    def key(self):
        return self.account_id, self.persona_id

    def __post_init__(self):
        SomaScope(*self.key)
        number(self.revision, 0, integer=True)
        number(self.reset_generation, 0, integer=True)
        number(self.last_advanced_at)
        number(self.updated_at)


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _decode_persona(row):
    data = dict(row)
    plan = json.loads(data.pop("rhythm_json"))
    plan["activities"] = tuple(ActivityBlock(**item) for item in plan["activities"])
    body = BodyState(**json.loads(data.pop("body_json")))
    mind = MindState(**json.loads(data.pop("mind_json")))
    return PersonaState(**data, body=body, mind=mind, rhythm=RhythmPlan(**plan))


def _decode_relation(row):
    data = dict(row)
    del data["account_id"], data["persona_id"]
    data["cooldowns"] = json.loads(data.pop("cooldowns_json"))
    return RelationState(**data)


def _decode(fn, row):
    if row is None:
        return None
    try:
        return fn(row)
    except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
        raise SomaStorageError("Invalid stored state") from None


def _is_corrupt_error(exc):
    code = getattr(exc, "sqlite_errorcode", 0) or 0
    if isinstance(code, int) and code & 255 in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
        return True
    text = str(exc).lower()
    return any(word in text for word in ("malformed", "not a database", "corrupt"))


def _is_busy_error(exc):
    code = getattr(exc, "sqlite_errorcode", 0) or 0
    if isinstance(code, int) and code & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return True
    text = str(exc).lower()
    return "database is locked" in text or "database table is locked" in text or "busy" in text


class SomaStore:
    def __init__(self, path, *, read_only=False):
        self.path = Path(path)
        if self.path.is_dir():
            self.path /= "soma.db"
        self.read_only = bool(read_only)
        self._lock = threading.RLock()
        self._db = None
        self.corrupt_detected = False
        self._depth = 0
        self._read_depth = 0
        self.open()

    # ------------------------------------------------------------------ open/migrate
    def open(self):
        with self._lock:
            if self.corrupt_detected:
                raise SomaStorageError("Corrupt Soma database")
            if self._db is not None:
                return
            try:
                existed = self.path.exists()
                if self.read_only:
                    if not existed:
                        raise SomaStorageError("Storage unavailable")
                    self._open_read_only()
                    return
                if existed:
                    self._preflight()
                else:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
                self._db = db
                db.row_factory = sqlite3.Row
                db.create_function("soma_label", 1, label, deterministic=True)
                db.execute("PRAGMA busy_timeout=5000")
                db.execute("PRAGMA foreign_keys=ON")
                if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    self.corrupt_detected = True
                    raise SomaStorageError("Corrupt Soma database")
                db.execute("PRAGMA journal_mode=WAL")
                with self.transaction() as tx:
                    tx.execute("CREATE TABLE IF NOT EXISTS soma_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
                    row = tx.execute("SELECT value FROM soma_meta WHERE key='schema_version'").fetchone()
                    self._migrate(tx, row[0] if row else "0")
            except (sqlite3.Error, OSError, SomaStorageError) as exc:
                self.close()
                self._fail(exc)

    def _preflight(self):
        """Inspect an existing file without writing or changing journal mode."""
        wal = self.path.with_name(self.path.name + "-wal")
        if wal.exists() and wal.stat().st_size:
            uri = self.path.resolve().as_uri() + "?mode=ro"
        else:
            uri = self.path.resolve().as_uri() + "?mode=ro&immutable=1"
        try:
            with closing(sqlite3.connect(uri, uri=True)) as probe:
                if probe.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    self.corrupt_detected = True
                    raise SomaStorageError("Corrupt Soma database")
                names = {row[0] for row in probe.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
                if "soma_meta" in names:
                    row = probe.execute("SELECT value FROM soma_meta WHERE key='schema_version'").fetchone()
                    if row is not None:
                        try:
                            version = int(row[0])
                        except (TypeError, ValueError):
                            raise SomaStorageError("Invalid stored state") from None
                        if version > SCHEMA_VERSION:
                            raise SomaStorageError("Unsupported schema")
        except sqlite3.Error as exc:
            self._fail(exc)

    def _open_read_only(self):
        uri = self.path.resolve().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True, isolation_level=None, check_same_thread=False)
        self._db = db
        db.row_factory = sqlite3.Row
        db.create_function("soma_label", 1, label, deterministic=True)
        db.execute("PRAGMA busy_timeout=5000")
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            self.corrupt_detected = True
            raise SomaStorageError("Corrupt Soma database")
        names = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "soma_meta" in names:
            row = db.execute("SELECT value FROM soma_meta WHERE key='schema_version'").fetchone()
            if row is not None:
                try:
                    version = int(row[0])
                except (TypeError, ValueError):
                    raise SomaStorageError("Invalid stored state") from None
                if version > SCHEMA_VERSION:
                    raise SomaStorageError("Unsupported schema")

    @staticmethod
    def _migrate(db, version):
        try:
            current = int(version)
        except (TypeError, ValueError):
            raise SomaStorageError("Invalid stored state") from None
        if current < 0 or current > SCHEMA_VERSION:
            raise SomaStorageError("Unsupported schema")
        for step in range(current + 1, SCHEMA_VERSION + 1):
            for statement in _MIGRATIONS[step].split(";"):
                if statement.strip():
                    db.execute(statement)
        # Additive columns/indexes are applied idempotently so existing v1/v2 files
        # upgrade cleanly without bumping the schema version.
        columns = {row[1] for row in db.execute("PRAGMA table_info(soma_relations)").fetchall()}
        if "scored_count" not in columns:
            db.execute("ALTER TABLE soma_relations ADD COLUMN scored_count INTEGER NOT NULL DEFAULT 0")
        db.execute(
            "CREATE INDEX IF NOT EXISTS soma_relation_recent "
            "ON soma_relations(account_id,persona_id,chat_type,last_interaction DESC)"
        )
        db.execute(
            "INSERT INTO soma_meta(key,value) VALUES('schema_version',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(SCHEMA_VERSION),),
        )

    def _fail(self, exc):
        if _is_corrupt_error(exc):
            self.corrupt_detected = True
            raise SomaStorageError("Corrupt Soma database") from None
        text = str(exc).lower()
        if "unsupported schema" in text:
            raise SomaStorageError("Unsupported schema") from None
        if "invalid stored state" in text:
            raise SomaStorageError("Invalid stored state") from None
        if "no such table" in text or "no such column" in text:
            raise SomaStorageError("Schema missing") from None
        if _is_busy_error(exc):
            raise SomaStorageError("Soma storage busy") from None
        raise SomaStorageError("Soma storage unavailable") from None

    # ------------------------------------------------------------------ transactions
    def _require_db(self):
        db = self._db
        if db is None or self.corrupt_detected:
            raise SomaStorageError("Storage unavailable")
        return db

    @contextmanager
    def transaction(self):
        with self._lock:
            if self.read_only:
                raise SomaStorageError("Read-only Soma store")
            db = self._require_db()
            if self._read_depth and not self._depth:
                raise SomaStorageError("Write inside read-only transaction")
            outer = self._depth == 0
            self._depth += 1
            try:
                if outer:
                    db.execute("BEGIN IMMEDIATE")
                try:
                    yield db
                    if outer:
                        db.commit()
                except BaseException:
                    if outer:
                        db.rollback()
                    raise
            except sqlite3.Error as exc:
                self._fail(exc)
            finally:
                self._depth -= 1

    @contextmanager
    def read_transaction(self):
        with self._lock:
            db = self._require_db()
            if self._depth or self._read_depth:
                self._read_depth += 1
                try:
                    yield db
                finally:
                    self._read_depth -= 1
                return
            self._read_depth = 1
            try:
                db.execute("BEGIN DEFERRED")
                try:
                    yield db
                finally:
                    try:
                        db.execute("COMMIT")
                    except sqlite3.Error:
                        try:
                            db.execute("ROLLBACK")
                        except sqlite3.Error:
                            pass
            except sqlite3.Error as exc:
                self._fail(exc)
            finally:
                self._read_depth = 0

    def close(self):
        with self._lock:
            if self._db is not None:
                try:
                    self._db.close()
                except sqlite3.Error as exc:
                    self._fail(exc)
                finally:
                    self._db = None

    # ------------------------------------------------------------------ schema/health
    def schema_report(self):
        report = {
            "ok": False,
            "status": "degraded",
            "code": "storage_unavailable",
            "schema_version": None,
            "expected_version": SCHEMA_VERSION,
            "missing_tables": (),
            "missing_columns": {},
            "missing_indexes": (),
            "missing_unique": {},
            "missing_pk": {},
            "quick_check": False,
            "error": "",
        }
        try:
            with self.read_transaction() as db:
                try:
                    check = [row[0] for row in db.execute("PRAGMA quick_check").fetchall()]
                except sqlite3.Error as exc:
                    if _is_busy_error(exc):
                        report.update(status="busy", code="busy", error="busy")
                    else:
                        report.update(status="corrupt", code="corrupt", error="corrupt")
                    return report
                if check != ["ok"]:
                    report.update(status="corrupt", code="corrupt", error="corrupt")
                    return report
                report["quick_check"] = True
                tables = {row[0] for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
                missing_tables = tuple(name for name in SOMA_TABLES if name not in tables)
                if missing_tables:
                    report.update(
                        status="schema_missing", code="schema_missing",
                        missing_tables=missing_tables, error="schema_missing",
                    )
                    return report
                row = db.execute("SELECT value FROM soma_meta WHERE key='schema_version'").fetchone()
                if row is None:
                    report.update(status="schema_missing", code="schema_version_missing",
                                  error="schema_version_missing")
                    return report
                try:
                    version = int(row[0])
                except (TypeError, ValueError):
                    report.update(status="invalid_data", code="invalid_data", error="invalid_data")
                    return report
                report["schema_version"] = version
                if version > SCHEMA_VERSION:
                    report.update(status="unsupported_schema", code="unsupported_schema",
                                  error="unsupported_schema")
                    return report
                if version < SCHEMA_VERSION:
                    report.update(status="schema_missing", code="schema_version",
                                  error="schema_version")
                    return report
                missing_columns = {}
                missing_pk = {}
                for table, columns in _REQUIRED_COLUMNS.items():
                    info = db.execute(f"PRAGMA table_info({table})").fetchall()
                    actual = {item[1] for item in info}
                    absent = tuple(column for column in columns if column not in actual)
                    if absent:
                        missing_columns[table] = absent
                    pk = tuple(item[1] for item in sorted(
                        (item for item in info if item[5]), key=lambda item: item[5]))
                    if pk != _REQUIRED_PK[table]:
                        missing_pk[table] = pk
                index_names = {row[0] for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'")}
                missing_indexes = tuple(name for name in _REQUIRED_INDEXES if name not in index_names)
                missing_unique = {}
                for table, columns in _REQUIRED_UNIQUE.items():
                    found = False
                    for index in db.execute(f"PRAGMA index_list({table})").fetchall():
                        if not index[2]:
                            continue
                        names = tuple(item[2] for item in sorted(
                            db.execute(f"PRAGMA index_info({index[1]})").fetchall(),
                            key=lambda item: item[0]))
                        if names == columns:
                            found = True
                            break
                    if not found:
                        missing_unique[table] = columns
                report.update(
                    missing_columns=missing_columns, missing_indexes=missing_indexes,
                    missing_unique=missing_unique, missing_pk=missing_pk,
                )
                if missing_columns or missing_indexes or missing_unique or missing_pk:
                    report.update(status="schema_missing", code="schema_missing", error="schema_missing")
                    return report
                report.update(ok=True, status="ok", code="ok", error="")
                return report
        except SomaStorageError as exc:
            text = str(exc).lower()
            if "corrupt" in text:
                report.update(status="corrupt", code="corrupt", error="corrupt")
            elif "unsupported" in text:
                report.update(status="unsupported_schema", code="unsupported_schema",
                              error="unsupported_schema")
            elif "invalid stored" in text:
                report.update(status="invalid_data", code="invalid_data", error="invalid_data")
            else:
                report.update(status="degraded", code="storage_unavailable",
                              error="storage_unavailable")
            return report

    def verify_health(self):
        return bool(self.schema_report().get("ok"))

    # ------------------------------------------------------------------ reads
    def get_persona(self, account_id, persona_id):
        with self.read_transaction() as db:
            row = db.execute("SELECT * FROM soma_personas WHERE account_id=? AND persona_id=?",
                             (account_id, persona_id)).fetchone()
            return _decode(_decode_persona, row)

    def list_personas(self, account_id=None):
        with self.read_transaction() as db:
            rows = db.execute("SELECT * FROM soma_personas WHERE (? IS NULL OR account_id=?) "
                              "ORDER BY account_id,persona_id", (account_id, account_id))
            return tuple(_decode(_decode_persona, row) for row in rows)

    def list_persona_ids(self, account_id):
        with self.read_transaction() as db:
            return tuple(row[0] for row in db.execute(
                "SELECT persona_id FROM soma_personas WHERE account_id=? "
                "UNION SELECT persona_id FROM soma_relations WHERE account_id=? ORDER BY persona_id",
                (account_id, account_id),
            ))

    def get_chat(self, scope):
        with self.read_transaction() as db:
            row = db.execute("SELECT valence_offset,arousal_offset,tension_offset,activity_density,"
                             "last_message_at,updated_at FROM soma_chat_states WHERE account_id=? "
                             "AND persona_id=? AND scope_key=?", (*scope.persona_key, scope.scope_key)).fetchone()
            return _decode(lambda r: ChatMood(**dict(r)), row)

    def get_relation(self, account_id, persona_id, target_key):
        with self.read_transaction() as db:
            row = db.execute("SELECT * FROM soma_relations WHERE account_id=? AND persona_id=? AND target_key=?",
                             (account_id, persona_id, target_key)).fetchone()
            return _decode(_decode_relation, row)

    def list_relations(self, account_id, persona_id, *, chat_type="", search="", page=1, page_size=20):
        number(page, 1, 10**9, integer=True)
        number(page_size, 1, 200, integer=True)
        with self.read_transaction() as db:
            rows = db.execute("SELECT * FROM soma_relations WHERE account_id=? AND persona_id=? "
                              "AND (?='' OR chat_type=?) AND instr(target_key,?)>0 "
                              "ORDER BY last_interaction DESC,target_key LIMIT ? OFFSET ?",
                              (account_id, persona_id, chat_type, chat_type, search, page_size, (page-1)*page_size))
            return tuple(_decode(_decode_relation, row) for row in rows)

    def relation_page(self, account_id, persona_id, *, chat_type, search, page, page_size):
        with self.read_transaction() as db:
            where = ("FROM soma_relations WHERE account_id=? AND persona_id=? "
                     "AND (?='' OR chat_type=?) AND (instr(target_key,?)>0 OR instr(soma_label(target_key),?)>0)")
            args = (account_id, persona_id, chat_type, chat_type, search, search.lower())
            total = db.execute("SELECT count(*) " + where, args).fetchone()[0]
            rows = db.execute(
                "SELECT * " + where + " ORDER BY last_interaction DESC,target_key LIMIT ? OFFSET ?",
                (*args, page_size, (page - 1) * page_size),
            ).fetchall()
            return total, tuple(_decode(_decode_relation, row) for row in rows), self._relation_revision(
                db, (account_id, persona_id),
            )

    def input_event(self, scope, stable_event_id):
        with self.read_transaction() as db:
            return db.execute("SELECT event_category,source_memory_id FROM soma_events WHERE account_id=? "
                              "AND persona_id=? AND scope_key=? AND phase='input' AND stable_event_id=? "
                              "AND invalidated=0", (*scope.persona_key, scope.target_key, stable_event_id)).fetchone()

    def recent_deliveries(self, key, now):
        with self.read_transaction() as db:
            return db.execute("SELECT count(*) FROM soma_events WHERE account_id=? AND persona_id=? "
                              "AND created_at>? AND phase='delivery'", (*key, number(now)-60)).fetchone()[0]

    def timeline(self, key):
        with self.read_transaction() as db:
            rows = db.execute("SELECT CAST(id AS TEXT),timestamp,activity,event_type,summary FROM soma_timeline "
                              "WHERE account_id=? AND persona_id=? ORDER BY timestamp DESC,id DESC LIMIT 48", key)
            return tuple(_decode(lambda r: LifeEvent(*r), row) for row in rows)

    def counts(self):
        with self.read_transaction() as db:
            return tuple(db.execute(
                "SELECT (SELECT count(*) FROM soma_personas),(SELECT count(*) FROM soma_relations),"
                "(SELECT count(*) FROM soma_events i WHERE i.phase='input' AND i.invalidated=0 "
                "AND NOT EXISTS (SELECT 1 FROM soma_events d WHERE d.account_id=i.account_id "
                "AND d.persona_id=i.persona_id AND d.scope_key=i.scope_key AND d.phase='delivery' "
                "AND d.stable_event_id=i.stable_event_id))").fetchone())

    def resource_counts(self, account_id=None):
        """Count personas, relations, pending inputs, chats, events and invalidations."""
        with self.read_transaction() as db:
            if account_id is None:
                row = db.execute(
                    "SELECT (SELECT count(*) FROM soma_personas),(SELECT count(*) FROM soma_relations),"
                    "(SELECT count(*) FROM soma_events i WHERE i.phase='input' AND i.invalidated=0 "
                    "AND NOT EXISTS (SELECT 1 FROM soma_events d WHERE d.account_id=i.account_id "
                    "AND d.persona_id=i.persona_id AND d.scope_key=i.scope_key AND d.phase='delivery' "
                    "AND d.stable_event_id=i.stable_event_id)),"
                    "(SELECT count(*) FROM soma_chat_states),(SELECT count(*) FROM soma_events),"
                    "(SELECT count(*) FROM soma_pending_invalidation)").fetchone()
            else:
                row = db.execute(
                    "SELECT (SELECT count(*) FROM soma_personas WHERE account_id=?),"
                    "(SELECT count(*) FROM soma_relations WHERE account_id=?),"
                    "(SELECT count(*) FROM soma_events i WHERE i.account_id=? AND i.phase='input' "
                    "AND i.invalidated=0 AND NOT EXISTS (SELECT 1 FROM soma_events d "
                    "WHERE d.account_id=i.account_id AND d.persona_id=i.persona_id "
                    "AND d.scope_key=i.scope_key AND d.phase='delivery' "
                    "AND d.stable_event_id=i.stable_event_id)),"
                    "(SELECT count(*) FROM soma_chat_states WHERE account_id=?),"
                    "(SELECT count(*) FROM soma_events WHERE account_id=?),"
                    "(SELECT count(*) FROM soma_pending_invalidation WHERE account_id=?)",
                    (account_id,) * 6).fetchone()
            return tuple(int(value) for value in row)

    def active_persona_keys(self, now, *, window_sec=3600):
        """Personas with recent events or relation activity (used to bound tick writes)."""
        number(now)
        number(window_sec, 0, 10**9)
        floor = now - window_sec
        with self.read_transaction() as db:
            rows = db.execute(
                "SELECT DISTINCT account_id,persona_id FROM soma_events WHERE created_at>=? "
                "UNION SELECT DISTINCT account_id,persona_id FROM soma_relations WHERE last_interaction>=?",
                (floor, floor)).fetchall()
            return {(row[0], row[1]) for row in rows}

    def release_input_event(self, scope, stable_event_id):
        """Drop a pending input event that never reached confirmed delivery."""
        if (not scope.target_key or not isinstance(stable_event_id, str) or not stable_event_id):
            raise ValueError("Invalid event")
        with self.transaction() as db:
            return db.execute(
                "DELETE FROM soma_events WHERE account_id=? AND persona_id=? AND scope_key=? "
                "AND phase='input' AND stable_event_id=? AND NOT EXISTS ("
                "SELECT 1 FROM soma_events d WHERE d.account_id=soma_events.account_id "
                "AND d.persona_id=soma_events.persona_id AND d.scope_key=soma_events.scope_key "
                "AND d.phase='delivery' AND d.stable_event_id=soma_events.stable_event_id)",
                (*scope.persona_key, scope.target_key, stable_event_id)).rowcount

    def list_pending_invalidations(self, limit=512):
        number(limit, 1, 4096, integer=True)
        with self.read_transaction() as db:
            rows = db.execute("SELECT account_id,scope_key,memory_id,created_at FROM soma_pending_invalidation "
                              "ORDER BY created_at,account_id,scope_key,memory_id LIMIT ?", (limit,)).fetchall()
            return tuple(tuple(row) for row in rows)

    def target_generation(self, account_id, persona_id, target_key, scope_key=None):
        with self.read_transaction() as db:
            scope = scope_key if scope_key is not None else _scope_key_for_target(target_key)
            return self._epoch(db, account_id, persona_id, scope, target_key)

    # ------------------------------------------------------------------ writes
    def save_persona(self, state, *, expected_revision=None):
        with self.transaction() as db:
            old = self.get_persona(*state.key)
            revision = old.revision if old else 0
            check_revision(state.revision if expected_revision is None else expected_revision, revision)
            if old and state.reset_generation < old.reset_generation:
                raise SomaRevisionConflictError("Stale generation")
            saved = replace(state, revision=revision+1)
            db.execute(
                "INSERT OR REPLACE INTO soma_personas(account_id,persona_id,body_json,mind_json,"
                "rhythm_json,revision,reset_generation,last_advanced_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (*state.key, _dump(asdict(state.body)), _dump(asdict(state.mind)),
                 _dump(asdict(state.rhythm)), saved.revision, state.reset_generation,
                 state.last_advanced_at, state.updated_at))
            return saved

    def save_chat(self, scope, mood):
        with self.transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO soma_chat_states(account_id,persona_id,scope_key,chat_type,"
                "valence_offset,arousal_offset,tension_offset,activity_density,last_message_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (*scope.persona_key, scope.scope_key, scope.chat_type, mood.valence_offset,
                 mood.arousal_offset, mood.tension_offset, mood.activity_density,
                 mood.last_message_at, mood.updated_at))

    def save_relation(self, account_id, persona_id, state, *, expected_revision=None):
        key = (account_id, persona_id)
        with self.transaction() as db:
            old = self.get_relation(*key, state.target_key)
            revision = old.revision if old else 0
            check_revision(expected_revision, revision)
            persona = self.get_persona(*key)
            if persona and state.reset_generation < persona.reset_generation:
                raise SomaRevisionConflictError("Stale generation")
            # A recreated relationship must never reuse a revision issued before its reset.
            high_water = self._target_relation_revision(db, key, state.target_key)
            revision = max(revision, high_water) + 1
            s = replace(state, revision=revision)
            db.execute(
                "INSERT OR REPLACE INTO soma_relations(account_id,persona_id,target_key,chat_type,"
                "familiarity,trust,closeness,comfort,hurt,tension,last_interaction,interaction_count,"
                "scored_count,daily_date,daily_gain,cooldowns_json,revision,reset_generation,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (*key, s.target_key, s.chat_type, s.familiarity, s.trust, s.closeness, s.comfort,
                 s.hurt, s.tension, s.last_interaction, s.interaction_count, s.scored_count, s.daily_date,
                 s.daily_gain, _dump(dict(s.cooldowns)), s.revision, s.reset_generation, s.updated_at))
            self._set_relation_revision(db, key, revision)
            self._set_target_relation_revision(db, key, s.target_key, revision)
            return s

    @staticmethod
    def _relation_revision(db, key):
        row = db.execute("SELECT value FROM soma_meta WHERE key=?", (_dump(["relations", *key]),)).fetchone()
        return _decode(lambda entry: int(entry[0]), row) or 0

    @staticmethod
    def _set_relation_revision(db, key, revision):
        db.execute(
            "INSERT INTO soma_meta(key,value) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (_dump(["relations", *key]), str(revision)))

    @staticmethod
    def _target_relation_revision(db, key, target_key):
        row = db.execute(
            "SELECT last_revision FROM soma_relation_revisions WHERE account_id=? AND persona_id=? "
            "AND target_key=?", (*key, target_key)).fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _set_target_relation_revision(db, key, target_key, revision):
        db.execute(
            "INSERT INTO soma_relation_revisions(account_id,persona_id,target_key,last_revision) "
            "VALUES(?,?,?,?) ON CONFLICT(account_id,persona_id,target_key) "
            "DO UPDATE SET last_revision=excluded.last_revision",
            (*key, target_key, int(revision)))

    @staticmethod
    def _epoch(db, account_id, persona_id, scope_key, target_key):
        row = db.execute(
            "SELECT epoch FROM soma_generations WHERE account_id=? AND persona_id=? "
            "AND scope_key=? AND target_key=?",
            (account_id, persona_id, scope_key, target_key)).fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _bump_epoch(db, account_id, persona_id, scope_key, target_key, now=0.0):
        epoch = SomaStore._epoch(db, account_id, persona_id, scope_key, target_key) + 1
        db.execute(
            "INSERT INTO soma_generations(account_id,persona_id,scope_key,target_key,epoch,updated_at) "
            "VALUES(?,?,?,?,?,?) ON CONFLICT(account_id,persona_id,scope_key,target_key) "
            "DO UPDATE SET epoch=excluded.epoch,updated_at=excluded.updated_at",
            (account_id, persona_id, scope_key, target_key, epoch, float(now)))
        return epoch

    @staticmethod
    def _pack_token(account_epoch, persona_epoch, scope_epoch, target_epoch):
        return (((account_epoch & _EPOCH_MASK) << (3 * _EPOCH_BITS))
                | ((persona_epoch & _EPOCH_MASK) << (2 * _EPOCH_BITS))
                | ((scope_epoch & _EPOCH_MASK) << _EPOCH_BITS)
                | (target_epoch & _EPOCH_MASK))

    def generation(self, scope, persona):
        with self.read_transaction() as db:
            account_id, persona_id = scope.persona_key
            scope_key = scope.scope_key or "*"
            target_key = scope.target_key or "*"
            account_epoch = self._epoch(db, account_id, "*", "*", "*")
            persona_epoch = self._epoch(db, account_id, persona_id, "*", "*")
            if persona is not None:
                persona_epoch = max(persona_epoch, int(persona.reset_generation))
            scope_epoch = max(
                self._epoch(db, account_id, persona_id, scope_key, "*"),
                self._epoch(db, account_id, "*", scope_key, "*"),
            )
            target_epoch = max(
                self._epoch(db, account_id, persona_id, scope_key, target_key),
                self._epoch(db, account_id, "*", scope_key, target_key),
            )
            # Offset by one so an unmodified (all-zero epoch) scope still gets a non-zero,
            # truthy token distinct from failure/unavailable sentinels.
            return self._pack_token(account_epoch, persona_epoch, scope_epoch, target_epoch) + 1

    def bump_generation(self, persona, *, reset=False):
        with self.transaction() as db:
            if reset:
                db.execute("DELETE FROM soma_chat_states WHERE account_id=? AND persona_id=?", persona.key)
                db.execute("DELETE FROM soma_timeline WHERE account_id=? AND persona_id=?", persona.key)
                db.execute("UPDATE soma_event_contributions SET invalidated=1 WHERE account_id=? "
                           "AND persona_id=? AND invalidated=0", persona.key)
            self._invalidate_persona_pending(db, *persona.key)
            self._bump_epoch(db, *persona.key, "*", "*", persona.updated_at)
            return self.save_persona(replace(persona, reset_generation=persona.reset_generation+1))

    @staticmethod
    def _invalidate_persona_pending(db, account_id, persona_id):
        db.execute("UPDATE soma_events SET invalidated=1 WHERE account_id=? AND persona_id=? "
                   "AND phase='input' AND invalidated=0 AND NOT EXISTS "
                   "(SELECT 1 FROM soma_events d WHERE d.account_id=soma_events.account_id "
                   "AND d.persona_id=soma_events.persona_id AND d.scope_key=soma_events.scope_key "
                   "AND d.stable_event_id=soma_events.stable_event_id AND d.phase='delivery')",
                   (account_id, persona_id))

    @staticmethod
    def _invalidate_target_pending(db, account_id, persona_id, target_key):
        db.execute("UPDATE soma_events SET invalidated=1 WHERE account_id=? AND persona_id=? "
                   "AND scope_key=? AND phase='input' AND invalidated=0 AND NOT EXISTS "
                   "(SELECT 1 FROM soma_events d WHERE d.account_id=soma_events.account_id "
                   "AND d.persona_id=soma_events.persona_id AND d.scope_key=soma_events.scope_key "
                   "AND d.stable_event_id=soma_events.stable_event_id AND d.phase='delivery')",
                   (account_id, persona_id, target_key))

    def _bump_scope_generation_rows(self, db, account_id, scope_key, now=0.0):
        personas = set()
        for query in (
            "SELECT persona_id FROM soma_personas WHERE account_id=?",
            "SELECT persona_id FROM soma_relations WHERE account_id=?",
            "SELECT DISTINCT persona_id FROM soma_events WHERE account_id=?",
            "SELECT DISTINCT persona_id FROM soma_generations WHERE account_id=? AND persona_id<>'*'",
        ):
            personas.update(row[0] for row in db.execute(query, (account_id,)).fetchall())
        for persona_id in personas:
            self._bump_epoch(db, account_id, persona_id, scope_key, "*", now)
        self._bump_epoch(db, account_id, "*", scope_key, "*", now)

    def record_event(self, scope, phase, stable_event_id, event_category, created_at, source_memory_id=""):
        number(created_at)
        if (not scope.target_key or phase not in ("input", "delivery")
                or not isinstance(stable_event_id, str) or not stable_event_id
                or not isinstance(source_memory_id, str)):
            raise ValueError("Invalid event")
        with self.transaction() as db:
            inserted = db.execute(
                "INSERT INTO soma_events(account_id,persona_id,scope_key,phase,stable_event_id,"
                "event_category,source_memory_id,created_at) VALUES(?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                (*scope.persona_key, scope.target_key, phase, stable_event_id, event_category,
                 source_memory_id, created_at)).rowcount
            return bool(inserted)

    def record_contribution(self, scope, *, stable_event_id, source_memory_id, dv, da, dt, created_at):
        number(dv, -1000, 1000)
        number(da, -1000, 1000)
        number(dt, -1000, 1000)
        number(created_at)
        if not isinstance(stable_event_id, str) or not stable_event_id:
            raise ValueError("Invalid event")
        if not isinstance(source_memory_id, str):
            raise ValueError("Invalid source")
        with self.transaction() as db:
            inserted = db.execute(
                "INSERT INTO soma_event_contributions(account_id,persona_id,scope_key,target_key,"
                "stable_event_id,source_memory_id,dv,da,dt,created_at,invalidated) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,0) ON CONFLICT DO NOTHING",
                (*scope.persona_key, scope.scope_key, scope.target_key, stable_event_id,
                 source_memory_id, float(dv), float(da), float(dt), created_at)).rowcount
            return bool(inserted)

    def list_contributions(self, account_id, persona_id=None, scope_key=None, *, include_invalidated=False):
        clauses = ["account_id=?"]
        args = [account_id]
        if persona_id is not None:
            clauses.append("persona_id=?")
            args.append(persona_id)
        if scope_key is not None:
            clauses.append("scope_key=?")
            args.append(scope_key)
        if not include_invalidated:
            clauses.append("invalidated=0")
        with self.read_transaction() as db:
            rows = db.execute(
                "SELECT account_id,persona_id,scope_key,target_key,stable_event_id,source_memory_id,"
                "dv,da,dt,created_at,invalidated FROM soma_event_contributions WHERE "
                + " AND ".join(clauses) + " ORDER BY created_at,stable_event_id", args).fetchall()
            return tuple(tuple(row) for row in rows)

    def queue_pending_invalidation(self, account_id, scope_key, memory_id, created_at):
        number(created_at)
        with self.transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO soma_pending_invalidation(account_id,scope_key,memory_id,created_at) "
                "VALUES(?,?,?,?)", (account_id, scope_key or "", memory_id or "", created_at))

    def delete_pending_invalidation(self, account_id, scope_key, memory_id):
        with self.transaction() as db:
            db.execute(
                "DELETE FROM soma_pending_invalidation WHERE account_id=? AND scope_key=? AND memory_id=?",
                (account_id, scope_key or "", memory_id or ""))

    def invalidate_events_by_memory(self, account_id, memory_id, *, chat_key="", now=0.0):
        if not memory_id:
            raise ValueError("Missing memory id")
        number(now)
        with self.transaction() as db:
            scope_cond = "(?='' OR scope_key=? OR instr(scope_key, ?||':user:')=1)"
            args = (account_id, memory_id, chat_key, chat_key, chat_key)
            event_rows = db.execute(
                "SELECT persona_id,scope_key FROM soma_events WHERE account_id=? AND source_memory_id=? "
                "AND invalidated=0 AND " + scope_cond, args).fetchall()
            contrib_rows = db.execute(
                "SELECT persona_id,scope_key,target_key,dv,da,dt FROM soma_event_contributions "
                "WHERE account_id=? AND source_memory_id=? AND invalidated=0 AND (?='' OR scope_key=?)",
                (account_id, memory_id, chat_key, chat_key)).fetchall()
            event_count = db.execute(
                "UPDATE soma_events SET invalidated=1 WHERE account_id=? AND source_memory_id=? "
                "AND invalidated=0 AND " + scope_cond, args).rowcount
            if contrib_rows:
                db.execute(
                    "UPDATE soma_event_contributions SET invalidated=1 WHERE account_id=? "
                    "AND source_memory_id=? AND invalidated=0 AND (?='' OR scope_key=?)",
                    (account_id, memory_id, chat_key, chat_key))
            affected = {}
            for row in contrib_rows:
                key = (row["persona_id"], row["scope_key"])
                entry = affected.setdefault(
                    key, {"dv": 0.0, "da": 0.0, "dt": 0.0, "has_contrib": True, "targets": set()})
                entry["dv"] += row["dv"]
                entry["da"] += row["da"]
                entry["dt"] += row["dt"]
                entry["targets"].add(row["target_key"])
            for row in event_rows:
                target = row["scope_key"]
                scope_key = _chat_scope_key(target)
                key = (row["persona_id"], scope_key)
                entry = affected.setdefault(
                    key, {"dv": 0.0, "da": 0.0, "dt": 0.0, "has_contrib": False, "targets": set()})
                entry["targets"].add(target)
            for (persona_id, scope_key), info in affected.items():
                mood = db.execute(
                    "SELECT valence_offset,arousal_offset,tension_offset,updated_at FROM soma_chat_states "
                    "WHERE account_id=? AND persona_id=? AND scope_key=?",
                    (account_id, persona_id, scope_key)).fetchone()
                if mood is not None:
                    if info["has_contrib"]:
                        v = max(-100.0, min(100.0, mood["valence_offset"] - info["dv"]))
                        a = max(-100.0, min(100.0, mood["arousal_offset"] - info["da"]))
                        t = max(-100.0, min(100.0, mood["tension_offset"] - info["dt"]))
                    else:
                        # Legacy rows without contribution data cannot be replayed exactly.
                        v = a = t = 0.0
                    db.execute(
                        "UPDATE soma_chat_states SET valence_offset=?,arousal_offset=?,tension_offset=?,"
                        "updated_at=? WHERE account_id=? AND persona_id=? AND scope_key=?",
                        (v, a, t, max(mood["updated_at"], now), account_id, persona_id, scope_key))
                for target in info["targets"]:
                    self._bump_epoch(db, account_id, persona_id, scope_key, target, now)
                if not info["targets"] and chat_key:
                    self._bump_epoch(db, account_id, persona_id, scope_key, "*", now)
            if chat_key:
                self._bump_scope_generation_rows(db, account_id, chat_key, now)
            return event_count

    def invalidate_scope_events(self, account_id, chat_key):
        if not chat_key:
            raise ValueError("Missing scope")
        with self.transaction() as db:
            db.execute("DELETE FROM soma_chat_states WHERE account_id=? AND scope_key=?", (account_id, chat_key))
            db.execute("UPDATE soma_event_contributions SET invalidated=1 WHERE account_id=? "
                       "AND invalidated=0 AND scope_key=?", (account_id, chat_key))
            db.execute(
                "INSERT INTO soma_meta(key,value) VALUES(?, '1') "
                "ON CONFLICT(key) DO UPDATE SET value=CAST(value AS INTEGER)+1",
                (_dump([account_id, chat_key]),))
            count = db.execute(
                "UPDATE soma_events SET invalidated=1 WHERE account_id=? AND invalidated=0 "
                "AND (scope_key=? OR instr(scope_key,?||':user:')=1)",
                (account_id, chat_key, chat_key)).rowcount
            self._bump_scope_generation_rows(db, account_id, chat_key, 0.0)
            return count

    def invalidate_account_events(self, account_id):
        with self.transaction() as db:
            db.execute("DELETE FROM soma_chat_states WHERE account_id=?", (account_id,))
            db.execute("UPDATE soma_event_contributions SET invalidated=1 WHERE account_id=? "
                       "AND invalidated=0", (account_id,))
            count = db.execute("UPDATE soma_events SET invalidated=1 WHERE account_id=? AND invalidated=0",
                               (account_id,)).rowcount
            self._bump_epoch(db, account_id, "*", "*", "*", 0.0)
            return count

    def clear_relations(self, account_id, persona_id, *, chat_type=None, target_key=None,
                        expected_revision=None, scope_revision=False):
        key = account_id, persona_id
        with self.transaction() as db:
            persona = self.get_persona(*key)
            current = self.get_relation(*key, target_key) if target_key else persona
            revision = self._relation_revision(db, key)
            check_revision(expected_revision, revision if scope_revision else current.revision if current else 0)
            now = persona.updated_at if persona else 0.0
            if target_key:
                deleted = db.execute(
                    "SELECT target_key,chat_type,revision FROM soma_relations WHERE account_id=? "
                    "AND persona_id=? AND target_key=?", (*key, target_key)).fetchall()
                count = db.execute(
                    "DELETE FROM soma_relations WHERE account_id=? AND persona_id=? AND target_key=?",
                    (*key, target_key)).rowcount
                highest = max((row["revision"] for row in deleted), default=0)
                self._set_target_relation_revision(
                    db, key, target_key, max(self._target_relation_revision(db, key, target_key), highest))
                if count or persona:
                    self._set_relation_revision(db, key, max(revision, highest or 0) + 1)
                scope_key = _scope_key_for_target(target_key)
                self._bump_epoch(db, account_id, persona_id, scope_key, target_key, now)
                self._invalidate_target_pending(db, account_id, persona_id, target_key)
                relation_type = (deleted[0]["chat_type"] if deleted
                                 else "private" if target_key.startswith("private:") else "group")
                if relation_type == "private" or target_key.startswith("private:"):
                    db.execute("DELETE FROM soma_chat_states WHERE account_id=? AND persona_id=? AND scope_key=?",
                               (account_id, persona_id, scope_key))
                    db.execute("UPDATE soma_event_contributions SET invalidated=1 WHERE account_id=? "
                               "AND persona_id=? AND invalidated=0 AND (target_key=? OR scope_key=?)",
                               (account_id, persona_id, target_key, scope_key))
                else:
                    db.execute("UPDATE soma_event_contributions SET invalidated=1 WHERE account_id=? "
                               "AND persona_id=? AND invalidated=0 AND target_key=?",
                               (account_id, persona_id, target_key))
                return count
            condition = (" WHERE account_id=? AND persona_id=? "
                         "AND (? IS NULL OR chat_type=?)")
            args = (*key, chat_type, chat_type)
            deleted = db.execute(
                "SELECT target_key,chat_type,revision FROM soma_relations" + condition, args).fetchall()
            highest = max((row["revision"] for row in deleted), default=0)
            count = db.execute("DELETE FROM soma_relations" + condition, args).rowcount
            if count or persona:
                self._set_relation_revision(db, key, max(revision, highest or 0) + 1)
            deleted_by_target = {}
            for row in deleted:
                entry = deleted_by_target.setdefault(row["target_key"], {"chat_type": row["chat_type"],
                                                                         "revision": 0})
                entry["revision"] = max(entry["revision"], row["revision"])
            targets = dict((target, info["chat_type"]) for target, info in deleted_by_target.items())
            if chat_type in ("private", "group"):
                pattern = "private:%" if chat_type == "private" else "group:%"
                event_rows = db.execute(
                    "SELECT DISTINCT scope_key FROM soma_events WHERE account_id=? AND persona_id=? "
                    "AND phase='input' AND invalidated=0 AND scope_key LIKE ?",
                    (account_id, persona_id, pattern)).fetchall()
                for row in event_rows:
                    targets.setdefault(row[0], chat_type)
            if chat_type is None:
                if persona:
                    self.bump_generation(persona)
                for target, info in deleted_by_target.items():
                    self._set_target_relation_revision(
                        db, key, target, max(self._target_relation_revision(db, key, target),
                                             info["revision"]))
                return count
            for target, ctype in targets.items():
                scope_key = _scope_key_for_target(target)
                self._bump_epoch(db, account_id, persona_id, scope_key, target, now)
                self._invalidate_target_pending(db, account_id, persona_id, target)
                info = deleted_by_target.get(target)
                if info is not None:
                    self._set_target_relation_revision(
                        db, key, target, max(self._target_relation_revision(db, key, target),
                                             info["revision"]))
            if chat_type == "private":
                db.execute("DELETE FROM soma_chat_states WHERE account_id=? AND persona_id=? "
                           "AND scope_key LIKE 'private:%'", (account_id, persona_id))
                db.execute("UPDATE soma_event_contributions SET invalidated=1 WHERE account_id=? "
                           "AND persona_id=? AND invalidated=0 AND scope_key LIKE 'private:%'",
                           (account_id, persona_id))
            else:
                for target in targets:
                    db.execute("UPDATE soma_event_contributions SET invalidated=1 WHERE account_id=? "
                               "AND persona_id=? AND invalidated=0 AND target_key=?",
                               (account_id, persona_id, target))
            return count

    def append_timeline(self, key, event):
        with self.transaction() as db:
            db.execute("INSERT INTO soma_timeline(account_id,persona_id,timestamp,activity,event_type,summary) "
                       "VALUES(?,?,?,?,?,?)", (*key, event.timestamp, event.activity, event.event_type, event.summary))
            db.execute("DELETE FROM soma_timeline WHERE id IN (SELECT id FROM soma_timeline WHERE account_id=? "
                       "AND persona_id=? ORDER BY timestamp DESC,id DESC LIMIT -1 OFFSET 48)", key)

    def cleanup(self, now, *, limit=10000, batch_size=500):
        """Bounded historical cleanup in separate short ``LIMIT 500`` transactions.

        Persistent ``soma_relations`` are never auto-deleted. In-flight pending
        inputs (no matching delivery) are protected from age-based hard deletion.
        """
        number(now)
        number(limit, 1, 10**9, integer=True)
        number(batch_size, 1, 500, integer=True)
        cutoff = now - 30 * 86400
        state_cutoff = now - 14 * 86400
        size = min(500, batch_size)

        def run_batches(statement, args):
            for _ in range(1000):
                with self.transaction() as db:
                    changed = db.execute(statement, (*args, size)).rowcount
                if changed < size:
                    break

        # Stale neutral chat states only, batched.
        run_batches(
            "DELETE FROM soma_chat_states WHERE rowid IN (SELECT rowid FROM soma_chat_states "
            "WHERE updated_at<? AND abs(valence_offset)<0.5 AND abs(arousal_offset)<0.5 "
            "AND abs(tension_offset)<0.5 AND activity_density<0.5 LIMIT ?)",
            (state_cutoff,),
        )
        # A pending input can still commit only if its persona exists. Protect
        # these rows from both expiry and the per-persona retention limit.
        removable = (
            "(e.phase!='input' OR e.invalidated=1 "
            "OR NOT EXISTS (SELECT 1 FROM soma_personas p WHERE p.account_id=e.account_id "
            "AND p.persona_id=e.persona_id) "
            "OR EXISTS (SELECT 1 FROM soma_events d WHERE d.account_id=e.account_id "
            "AND d.persona_id=e.persona_id AND d.scope_key=e.scope_key AND d.phase='delivery' "
            "AND d.stable_event_id=e.stable_event_id))"
        )
        # Remove inputs before receipts, even when the two fall in different batches.
        for phase in ("input", "delivery"):
            run_batches(
                "DELETE FROM soma_events WHERE id IN (SELECT e.id FROM soma_events e "
                f"WHERE e.phase=? AND e.created_at<? AND {removable} LIMIT ?)",
                (phase, cutoff),
            )
        run_batches(
            "DELETE FROM soma_event_contributions WHERE rowid IN (SELECT rowid FROM "
            "soma_event_contributions WHERE created_at<? LIMIT ?)",
            (cutoff,),
        )
        # Per-persona active-history retention: already-invalidated rows are deleted;
        # remaining excess active rows are invalidated oldest-first in bounded batches.
        for _ in range(1000):
            changed = False
            with self.transaction() as db:
                keys = [tuple(row) for row in db.execute(
                    "SELECT account_id,persona_id FROM soma_events GROUP BY account_id,persona_id "
                    "HAVING count(*)>?", (limit,)).fetchall()]
                for account_id, persona_id in keys:
                    total = db.execute(
                        "SELECT count(*) FROM soma_events WHERE account_id=? AND persona_id=?",
                        (account_id, persona_id)).fetchone()[0]
                    excess = total - limit
                    if excess <= 0:
                        continue
                    batch = min(excess, size)
                    deleted = db.execute(
                        "DELETE FROM soma_events WHERE id IN (SELECT id FROM soma_events "
                        "WHERE account_id=? AND persona_id=? AND invalidated=1 "
                        "ORDER BY created_at ASC,id ASC LIMIT ?)",
                        (account_id, persona_id, batch)).rowcount
                    remaining = excess - deleted
                    if remaining > 0:
                        retired = db.execute(
                            "UPDATE soma_events SET invalidated=1 WHERE id IN ("
                            "SELECT e.id FROM soma_events e WHERE e.account_id=? AND e.persona_id=? "
                            f"AND e.invalidated=0 AND {removable} ORDER BY e.created_at,e.id LIMIT ?)",
                            (account_id, persona_id, min(remaining, size))).rowcount
                    else:
                        retired = 0
                    if deleted or retired:
                        changed = True
            if not changed:
                break
