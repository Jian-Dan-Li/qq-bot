from __future__ import annotations

import math
import sqlite3
import threading
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, time as day_time, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    SHANGHAI = ZoneInfo("Asia/Shanghai")
except ZoneInfoNotFoundError:
    SHANGHAI = timezone(timedelta(hours=8), "Asia/Shanghai")

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
DEFAULT_RETENTION_DAYS = 90
MAX_RETENTION_DAYS = 3650
_MIN_DETAIL_DAYS = 8


def validate_retention_days(value: int) -> int:
    if type(value) is not int or not 1 <= value <= MAX_RETENTION_DAYS:
        raise ValueError("LLM budget retention must be an integer from 1 to 3650 days")
    return value


def _valid_token_count(value) -> bool:
    return type(value) is int and 0 <= value <= 2**53 - 1


def _shanghai_time(timestamp: float) -> datetime:
    return (_EPOCH + timedelta(seconds=timestamp)).astimezone(SHANGHAI)


@dataclass(frozen=True)
class UsageReport:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    source: Literal["actual", "estimated", "unknown"] = "unknown"
    cache_source: Literal["actual", "estimated", "unavailable"] = "unavailable"

    def __post_init__(self):
        counts = (self.input_tokens, self.output_tokens, self.cached_input_tokens)
        if not all(map(_valid_token_count, counts)):
            raise ValueError("Token counts must be nonnegative integers")
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError("Cached tokens exceed input tokens")
        if self.source not in ("actual", "estimated", "unknown"):
            raise ValueError("Invalid usage source")
        if self.cache_source not in ("actual", "estimated", "unavailable"):
            raise ValueError("Invalid cache usage source")
        if self.cached_input_tokens and self.cache_source == "unavailable":
            # Preserve the original four-argument constructor for reports with known cache tokens.
            object.__setattr__(self, "cache_source", "actual" if self.source == "actual" else "estimated")


def estimate_tokens(text: str) -> int:
    non_ascii = sum(not char.isascii() for char in text)
    return non_ascii + (len(text) - non_ascii + 3) // 4


def parse_usage(data: dict, provider: str = "") -> UsageReport | None:
    if not isinstance(data, dict):
        return None
    if provider == "agy":
        result = data.get("result")
        result = result if isinstance(result, dict) else {}
        outer_usage = data.get("usage")
        inner_usage = result.get("usage")
        usage = {**data, **result}
        for candidate in (outer_usage, inner_usage):
            if isinstance(candidate, dict):
                usage.update(candidate)
    else:
        usage = data.get("usageMetadata" if provider == "gemini" else "usage")
        if not isinstance(usage, dict):
            return None

    input_tokens = usage.get("promptTokenCount", usage.get("input_tokens", usage.get("prompt_tokens")))
    output = usage.get("candidatesTokenCount", usage.get("output_tokens", usage.get("completion_tokens")))
    if provider == "gemini" and "thoughtsTokenCount" in usage:
        thoughts = usage["thoughtsTokenCount"]
        output = 0 if output is None else output
        if not _valid_token_count(thoughts) or not _valid_token_count(output):
            return None
        output += thoughts
    if not _valid_token_count(input_tokens) or not _valid_token_count(output):
        return None

    # An absent or malformed cache field does not invalidate the actual token totals.
    for fields, key in (
        (usage, "cachedContentTokenCount"),
        (usage, "cached_input_tokens"),
        (usage, "prompt_cache_hit_tokens"),
        (usage.get("input_tokens_details"), "cached_tokens"),
        (usage.get("prompt_tokens_details"), "cached_tokens"),
    ):
        if isinstance(fields, dict) and key in fields:
            cached = fields[key]
            if _valid_token_count(cached) and cached <= input_tokens:
                return UsageReport(input_tokens, output, cached, "actual", "actual")
            break
    return UsageReport(input_tokens, output, source="actual")


BUDGET_LIMIT_MESSAGE = "\u4eca\u65e5\u5bf9\u8bdd\u989d\u5ea6\u5df2\u8fbe\u4e0a\u9650\uff0c\u7a0d\u540e\u518d\u804a\u5440\u3002"


class BudgetDeniedError(RuntimeError):
    def __init__(self, dimension: str, metric: str):
        self.dimension = dimension
        self.metric = metric
        super().__init__(f"LLM budget exceeded: {dimension}.{metric}")


_ROLLUP_COUNTERS = (
    "logical_requests", "upstream_attempts", "actual_input_tokens", "actual_output_tokens",
    "estimated_input_tokens", "estimated_output_tokens", "cached_input_tokens",
    "actual_cached_input_tokens", "estimated_cached_input_tokens", "cache_reported_attempts",
    "cache_estimated_attempts", "cache_unavailable_attempts", "actual_upstream_cache_hits",
    "upstream_cache_hits", "application_cache_hits", "coalesced", "failed_requests",
    "failed_attempts", "alert_count",
)
_ROLLUP_FIELDS = (*_ROLLUP_COUNTERS, "latency_ms_sum")
_ROLLUP_SCHEMA = ", ".join(f"{name} INTEGER NOT NULL DEFAULT 0" for name in _ROLLUP_COUNTERS)
_ROLLUP_UPSERT = (
    "INSERT INTO daily_rollups(day, account, model, " + ", ".join(_ROLLUP_FIELDS) + ") VALUES("
    + ", ".join("?" for _ in range(3 + len(_ROLLUP_FIELDS))) + ") "
    "ON CONFLICT(day, account, model) DO UPDATE SET "
    + ", ".join(f"{name}=daily_rollups.{name}+excluded.{name}" for name in _ROLLUP_FIELDS)
)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, ts REAL NOT NULL, day TEXT NOT NULL, account TEXT NOT NULL,
    group_id TEXT NOT NULL, user_id TEXT NOT NULL, model TEXT NOT NULL, purpose TEXT NOT NULL,
    input INTEGER NOT NULL, output INTEGER NOT NULL, cached INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'estimated', status TEXT NOT NULL DEFAULT 'reserved',
    cache_source TEXT NOT NULL DEFAULT 'unavailable',
    committed INTEGER NOT NULL DEFAULT 0, latency REAL NOT NULL DEFAULT 0,
    cache_hit INTEGER NOT NULL DEFAULT 0, coalesced INTEGER NOT NULL DEFAULT 0,
    logical_id TEXT NOT NULL DEFAULT '', submitted INTEGER NOT NULL DEFAULT 0,
    error_kind TEXT NOT NULL DEFAULT '', degraded_from TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS attempts_day ON attempts(day, status);
CREATE INDEX IF NOT EXISTS attempts_ts ON attempts(ts);
CREATE INDEX IF NOT EXISTS attempts_prunable_ts ON attempts(ts) WHERE status!='reserved';
CREATE TABLE IF NOT EXISTS logical_requests (
    id TEXT PRIMARY KEY, ts REAL NOT NULL, account TEXT NOT NULL, model TEXT NOT NULL,
    cache_hit INTEGER NOT NULL, coalesced INTEGER NOT NULL, failed INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    ts REAL NOT NULL, account TEXT NOT NULL, kind TEXT NOT NULL, reason TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1, last_ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS logical_ts ON logical_requests(ts);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
"""

_EVENT_KINDS = {"budget_denied", "circuit_open", "paid_blocked", "unknown_outcome"}
_ERROR_KINDS = {
    "", "network", "rate_limited", "quota_exhausted", "model_unavailable",
    "unknown_outcome", "invalid_request", "other",
}


_EVENT_REASONS = _ERROR_KINDS | {"global", "models", "groups", "users", "authorization_required"}


class BudgetLedger:
    """Reserve daily tokens and calls using global caps and per-ID model/group/user maps.

    Caps use "tokens" and "calls". Group and user usage is scoped to the active bot account.
    A durable submission marker conservatively protects uncertain usage during recovery.
    """
    def __init__(self, path: str | Path = ":memory:", *, clock=time.time, dedup_window_sec=60):
        self._dedup_window_sec = self._validate_dedup_window(dedup_window_sec)
        self._clock = clock
        self._instance_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._maintenance_lock = threading.Lock()
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        try:
            self._db.executescript(_SCHEMA)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS daily_rollups ("
                "day TEXT NOT NULL, account TEXT NOT NULL, model TEXT NOT NULL, "
                + _ROLLUP_SCHEMA + ", latency_ms_sum REAL NOT NULL DEFAULT 0, PRIMARY KEY(day, account, model))"
            )
            self._migrate_schema()
            self.recover_stale_reservations(include_foreign_instances=True)
        except BaseException:
            self._db.close()
            raise

    def _migrate_schema(self) -> None:
        with self._transaction():
            attempts = {row["name"] for row in self._db.execute("PRAGMA table_info(attempts)")}
            if "instance_id" not in attempts:
                self._db.execute("ALTER TABLE attempts ADD COLUMN instance_id TEXT NOT NULL DEFAULT ''")
            if "cache_source" not in attempts:
                self._db.execute(
                    "ALTER TABLE attempts ADD COLUMN cache_source TEXT NOT NULL DEFAULT 'unavailable'"
                )
                # Legacy rows did not distinguish an absent cache field from an explicit zero.
                self._db.execute(
                    "UPDATE attempts SET cache_source=CASE source WHEN 'actual' THEN 'actual' "
                    "ELSE 'estimated' END WHERE cached>0"
                )
            columns = {row["name"] for row in self._db.execute("PRAGMA table_info(events)")}
            if "count" not in columns:
                self._db.execute("ALTER TABLE events ADD COLUMN count INTEGER NOT NULL DEFAULT 1")
            if "last_ts" not in columns:
                self._db.execute("ALTER TABLE events ADD COLUMN last_ts REAL")
                self._db.execute("UPDATE events SET last_ts=ts")
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS event_buckets ON events(account, kind, reason, ts)"
            )
            self._db.execute("CREATE INDEX IF NOT EXISTS events_last_ts ON events(last_ts)")

    @staticmethod
    def _validate_dedup_window(value):
        if type(value) not in (int, float) or value < 0 or not math.isfinite(value):
            raise ValueError("Deduplication window must be a finite nonnegative duration")
        return value

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _transaction(self):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._db.commit()
            except BaseException:
                self._db.rollback()
                raise

    def reserve(self, attempt_id, *, account_id, scope_group_id, scope_user_id, model_id,
                purpose, estimated_input_tokens, estimated_output_tokens, limits, logical_id=""):
        usage = UsageReport(estimated_input_tokens, estimated_output_tokens)
        total = usage.input_tokens + usage.output_tokens
        group_id, user_id = scope_group_id or "", scope_user_id or ""
        with self._transaction():
            if self._db.execute("SELECT 1 FROM attempts WHERE id=?", (attempt_id,)).fetchone():
                raise ValueError("Duplicate LLM attempt ID")
            now = self._clock()
            day = _shanghai_time(now).date().isoformat()
            dimensions = (
                ("global", limits.get("global", {}), "", ()),
                ("models", limits.get("models", {}).get(model_id, {}), " AND model=?", (model_id,)),
                ("groups", limits.get("groups", {}).get(group_id, {}) if group_id else {},
                 " AND account=? AND group_id=?", (account_id, group_id)),
                ("users", limits.get("users", {}).get(user_id, {}) if user_id else {},
                 " AND account=? AND user_id=?", (account_id, user_id)),
            )
            for name, cap, clause, params in dimensions:
                if not cap or all(n is None for n in cap.values()):
                    continue
                tokens, calls = self._db.execute(
                    "SELECT COALESCE(SUM(input + output), 0), COUNT(*) FROM attempts "
                    "WHERE day=? AND status NOT IN ('released', 'application_cache')" + clause,
                    (day, *params),
                ).fetchone()
                for metric, current, added in (("tokens", tokens, total), ("calls", calls, 1)):
                    maximum = cap.get(metric)
                    if maximum is not None and (maximum == 0 or current + added > maximum):
                        raise BudgetDeniedError(name, metric)
            self._db.execute(
                "INSERT INTO attempts(id, ts, day, account, group_id, user_id, model, purpose, input, output, logical_id, instance_id)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (attempt_id, now, day, account_id, group_id, user_id, model_id, purpose,
                 usage.input_tokens, usage.output_tokens, logical_id, self._instance_id),
            )

    def mark_committed(self, attempt_id: str) -> None:
        with self._transaction():
            updated = self._db.execute(
                "UPDATE attempts SET committed=1, submitted=1 WHERE id=? AND status='reserved'", (attempt_id,)
            )
            if not updated.rowcount:
                raise ValueError("LLM reservation is no longer active")

    def settle(self, attempt_id, *, usage, status, latency_ms, error_kind="", cache_hit=False,
               coalesced=False, degraded_from="", committed=True):
        if status not in {"success", "failed", "unknown_outcome"}:
            raise ValueError("Invalid settlement status")
        with self._transaction():
            self._db.execute(
                "UPDATE attempts SET input=?, output=?, cached=?, source=?, cache_source=?, status=?, latency=?, "
                "error_kind=?, cache_hit=?, coalesced=?, degraded_from=?, committed=?, submitted=? "
                "WHERE id=? AND status='reserved'",
                (usage.input_tokens, usage.output_tokens, usage.cached_input_tokens, usage.source, usage.cache_source,
                 "application_cache" if cache_hit else status, latency_ms,
                 error_kind if error_kind in _ERROR_KINDS else "other",
                 cache_hit, coalesced, degraded_from, committed and not cache_hit, committed and not cache_hit, attempt_id),
            )

    def release(self, attempt_id, *, reason="", committed=False, submitted=False, latency_ms=0):
        with self._transaction():
            self._db.execute(
                "UPDATE attempts SET status=?, committed=?, submitted=?, latency=?, error_kind=? WHERE id=? AND status='reserved'",
                ("unknown_outcome" if committed else "released", committed, submitted or committed, latency_ms,
                 "unknown_outcome" if committed else reason if reason in _ERROR_KINDS else "other",
                 attempt_id),
            )

    def recover_stale_reservations(self, max_age_sec=300, *, include_foreign_instances=False):
        with self._transaction():
            return self._db.execute(
                "UPDATE attempts SET status=CASE committed WHEN 1 THEN 'unknown_outcome' ELSE 'released' END,"
                " error_kind=CASE committed WHEN 1 THEN 'unknown_outcome' ELSE '' END"
                " WHERE status='reserved' AND (ts<=? OR (? AND instance_id!='' AND instance_id!=?))",
                (self._clock() - max_age_sec, include_foreign_instances, self._instance_id),
            ).rowcount

    def record_logical(
        self, request_id, *, account_id, model_id="", cache_hit=False, coalesced=False, failed=False,
    ):
        with self._transaction():
            self._db.execute(
                "INSERT OR IGNORE INTO logical_requests VALUES(?,?,?,?,?,?,?)",
                (request_id, self._clock(), account_id, model_id, cache_hit, coalesced, failed),
            )

    def record_event(self, kind, *, account_id="", reason="", dedup_window_sec=None):
        if kind not in _EVENT_KINDS:
            raise ValueError("Invalid LLM event")
        reason = reason if reason in _EVENT_REASONS else ""
        window = (self._dedup_window_sec if dedup_window_sec is None
                  else self._validate_dedup_window(dedup_window_sec))
        with self._transaction():
            now = self._clock()
            if window:
                updated = self._db.execute(
                    "UPDATE events SET count=count+1, last_ts=MAX(last_ts, ?) WHERE rowid=("
                    "SELECT rowid FROM events WHERE account=? AND kind=? AND reason=? AND ts>? AND ts<=?"
                    " ORDER BY ts DESC, rowid DESC LIMIT 1)",
                    (now, account_id, kind, reason, now - window, now),
                )
                if updated.rowcount:
                    return
            self._db.execute(
                "INSERT INTO events(ts, account, kind, reason, count, last_ts) VALUES(?,?,?,?,1,?)",
                (now, account_id, kind, reason, now),
            )

    def prune_expired_history(
        self, *, retention_days=DEFAULT_RETENTION_DAYS, batch_size=200, max_batches=50,
        batch_yield_sec=0.0, _stop_event: threading.Event | None = None, _retention_days_fn=None,
    ) -> dict[str, int | bool]:
        validate_retention_days(retention_days)
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Maintenance batch size must be a positive integer")
        if type(max_batches) is not int or max_batches <= 0:
            raise ValueError("Maintenance batch count must be a positive integer")
        self._validate_dedup_window(batch_yield_sec)
        result = dict(skipped_busy=False, batches=0, attempts=0, logical_requests=0, events=0)
        if not self._maintenance_lock.acquire(blocking=False):
            result["skipped_busy"] = True
            return result
        try:
            for _ in range(max_batches):
                if _stop_event is not None and _stop_event.is_set():
                    break
                days = validate_retention_days(_retention_days_fn()) if _retention_days_fn else retention_days
                cutoff = _shanghai_time(self._clock()).date() - timedelta(days=max(days, _MIN_DETAIL_DAYS))
                cutoff_ts = datetime.combine(cutoff, day_time.min, tzinfo=SHANGHAI).timestamp()
                with self._transaction():
                    deleted = self._archive_batch(cutoff.isoformat(), cutoff_ts, batch_size)
                if not any(deleted.values()):
                    break
                result["batches"] += 1
                for table, count in deleted.items():
                    result[table] += count
                if _stop_event is None:
                    time.sleep(batch_yield_sec)
                elif _stop_event.wait(batch_yield_sec):
                    break
            return result
        finally:
            self._maintenance_lock.release()

    def _archive_batch(self, cutoff_day, cutoff_ts, batch_size):
        queries = (
            ("attempts", "day<? AND ts<? AND status!='reserved'", (cutoff_day, cutoff_ts), "ts"),
            ("logical_requests", "ts<?", (cutoff_ts,), "ts"),
            ("events", "last_ts<?", (cutoff_ts,), "last_ts"),
        )
        batches = {}
        remaining = batch_size
        for table, where, params, order in queries:
            rows = self._db.execute(
                f"SELECT rowid AS prune_id, * FROM {table} WHERE {where} ORDER BY {order}, rowid LIMIT ?",
                (*params, remaining),
            ).fetchall() if remaining else []
            batches[table] = rows
            remaining -= len(rows)

        attempts, logical, alerts = defaultdict(list), defaultdict(list), defaultdict(int)
        for row in batches["attempts"]:
            attempts[row["day"], row["account"], row["model"]].append(row)
        for row in batches["logical_requests"]:
            date = _shanghai_time(row["ts"]).date().isoformat()
            logical[date, row["account"], row["model"]].append(row)
        for row in batches["events"]:
            date = _shanghai_time(row["last_ts"]).date().isoformat()
            alerts[date, row["account"], ""] += row["count"]
        for key in attempts.keys() | logical.keys() | alerts.keys():
            totals = self._totals(attempts[key], logical[key])
            totals["alert_count"] = alerts[key]
            self._db.execute(_ROLLUP_UPSERT, (*key, *(totals[field] for field in _ROLLUP_FIELDS)))
        for table, rows in batches.items():
            if rows:
                self._db.executemany(f"DELETE FROM {table} WHERE rowid=?",
                                     ((row["prune_id"],) for row in rows))
        return {table: len(rows) for table, rows in batches.items()}

    def get_historical_rollups(self, days=365, *, account_id=None) -> list[dict]:
        """Read archived Shanghai-day totals. Recent detail remains in query_metrics."""
        if type(days) is not int or not 1 <= days <= 36500:
            raise ValueError("Historical range must be between 1 and 36500 days")
        today = _shanghai_time(self._clock()).date()
        start = (today - timedelta(days=days - 1)).isoformat()
        scope = " AND account=?" if account_id is not None else ""
        parameters = (start, today.isoformat()) if account_id is None else (start, today.isoformat(), account_id)
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM daily_rollups WHERE day>=? AND day<=?" + scope + " ORDER BY day, account, model",
                parameters,
            ).fetchall()
        return [{**dict(row), **self._rates(row)} for row in rows]

    def ops_usage(self, hours=None, account_id=None):
        """Aggregate in SQLite so a month of detail never enters the HTTP process heap."""
        now = self._clock()
        day = _shanghai_time(now).date().isoformat()
        clause = "" if account_id is None else " AND account=?"
        scope = () if account_id is None else (account_id,)
        with self._lock:
            tokens, calls = self._db.execute(
                "SELECT COALESCE(SUM(input+output),0), COUNT(*) FROM attempts "
                "WHERE day=? AND status NOT IN ('released','application_cache')", (day,),
            ).fetchone()
            usage = dict(tokens=tokens, calls=calls)
            if hours is None:
                return usage, []
            rows = self._db.execute(
                "SELECT model, purpose, COUNT(*), SUM(input+output) FROM attempts "
                "WHERE ts>? AND ts<=? AND submitted=1 AND status!='reserved'" + clause +
                " GROUP BY model, purpose", (now - hours * 3600, now, *scope),
            ).fetchall()
            if hours > _MIN_DETAIL_DAYS * 24:
                # Archived records only have day/model granularity. Exclude partial
                # boundary days and keep their missing purpose explicit.
                start = (_shanghai_time(now).date() - timedelta(days=hours // 24 - 1)).isoformat()
                rows.extend(self._db.execute(
                    "SELECT model, 'archived', SUM(upstream_attempts), "
                    "SUM(actual_input_tokens+actual_output_tokens+estimated_input_tokens+estimated_output_tokens) "
                    "FROM daily_rollups WHERE day>=? AND day<=? AND upstream_attempts>0" + clause +
                    " GROUP BY model", (start, day, *scope),
                ).fetchall())
        return usage, rows

    def ops_usage_detailed(self, hours=None, account_id=None):
        """Return per-model totals for all history or a rolling window, excluding partial archived days."""
        now = self._clock()
        start = None if hours is None else now - hours * 3600
        first_day = None
        if start is not None:
            boundary = _shanghai_time(start)
            first_day = (boundary.date() + timedelta(days=boundary.time() != day_time.min)).isoformat()
        # Archiving transfers rows atomically. Read both sides in the same snapshot,
        # including days for which only part of the detail has been transferred.
        with self._lock:
            rows = self._db.execute("""
                WITH usage(model, calls, ai, ao, ei, eo, cached, reported) AS (
                    SELECT model, COUNT(*),
                        SUM(CASE WHEN source='actual' THEN input ELSE 0 END),
                        SUM(CASE WHEN source='actual' THEN output ELSE 0 END),
                        SUM(CASE WHEN committed AND source='estimated' THEN input ELSE 0 END),
                        SUM(CASE WHEN committed AND source='estimated' THEN output ELSE 0 END),
                        SUM(cached), SUM(cache_source='actual')
                    FROM attempts WHERE submitted=1 AND status!='reserved'
                        AND (:start IS NULL OR ts>:start) AND ts<=:now
                        AND (:account IS NULL OR account=:account)
                    GROUP BY model
                    UNION ALL
                    SELECT model, upstream_attempts, actual_input_tokens, actual_output_tokens,
                        estimated_input_tokens, estimated_output_tokens, cached_input_tokens,
                        cache_reported_attempts
                    FROM daily_rollups WHERE upstream_attempts>0
                        AND (:first IS NULL OR day>=:first) AND day<=:today
                        AND (:account IS NULL OR account=:account)
                )
                SELECT model, SUM(calls), SUM(ai+ei), SUM(ao+eo), SUM(cached),
                       SUM(ai), SUM(ao), SUM(ei), SUM(eo), SUM(reported)
                FROM usage GROUP BY model ORDER BY model
            """, dict(start=start, now=now, first=first_day,
                      today=_shanghai_time(now).date().isoformat(), account=account_id))
            return [tuple(row) for row in rows]

    def query_metrics(self, range_key="24h", account_id=None, *, compact=False):
        if range_key not in {"24h", "7d"}:
            raise ValueError("Invalid metrics range")
        hours = 24 if range_key == "24h" else 168
        now = self._clock()
        start = now - hours * 3600
        clause = "" if account_id is None else " AND account=?"
        params = (start, now) if account_id is None else (start, now, account_id)
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM attempts WHERE ts>? AND ts<=? AND status!='reserved'" + clause, params
            ).fetchall()
            logical = self._db.execute(
                "SELECT * FROM logical_requests WHERE ts>? AND ts<=?" + clause, params
            ).fetchall()
            if compact:
                alerts = self._db.execute(
                    "SELECT kind, SUM(count) FROM events WHERE last_ts>? AND last_ts<=?" + clause + " GROUP BY kind",
                    params,
                ).fetchall()
                return {
                    **self._aggregate(rows, logical), "range_key": range_key,
                    "alert_counts": {kind: total for kind, total in alerts if kind in _EVENT_KINDS},
                }
            events = self._db.execute(
                "SELECT ts, last_ts, kind, reason, count FROM events WHERE last_ts>? AND last_ts<=?" + clause
                + " ORDER BY last_ts DESC, rowid DESC LIMIT 100", params
            ).fetchall()

        def bucket(ts):
            date = _shanghai_time(ts)
            return date.strftime("%Y-%m-%dT%H:00+08:00" if hours == 24 else "%Y-%m-%d")

        by_model, by_time, logical_by_time = defaultdict(list), defaultdict(list), defaultdict(list)
        for row in rows:
            by_model[row["model"]].append(row)
            by_time[bucket(row["ts"])].append(row)
        logical_by_model = defaultdict(list)
        for row in logical:
            if row["model"]:
                logical_by_model[row["model"]].append(row)
            logical_by_time[bucket(row["ts"])].append(row)
        step = 3600 if hours == 24 else 86400
        buckets = sorted({bucket(now - offset * step) for offset in range(hours * 3600 // step)}
                         | by_time.keys() | logical_by_time.keys())
        return {
            **self._aggregate(rows, logical),
            "range_key": range_key,
            "trend": [
                {"bucket": key, **self._aggregate(by_time[key],
                    logical_by_time[key])} for key in buckets
            ],
            "by_model": {
                model: self._aggregate(by_model[model], logical_by_model[model])
                for model in sorted(by_model.keys() | logical_by_model.keys())
            },
            "alerts": [
                {"ts": event["ts"], "last_ts": event["last_ts"], "kind": event["kind"], "count": event["count"],
                 "reason": event["reason"] if event["reason"] in _EVENT_REASONS else ""}
                for event in events if event["kind"] in _EVENT_KINDS
            ],
        }

    @staticmethod
    def _totals(rows, logical):
        upstream = [row for row in rows if row["submitted"]]
        standalone = rows if logical is None else [row for row in rows if not row["logical_id"]]
        logical = logical or []
        requests = [*standalone, *logical]
        actual_cache = [row for row in upstream if row["cache_source"] == "actual"]
        estimated_cache = [row for row in upstream if row["cache_source"] == "estimated"]
        failures = sum(row["status"] not in {"success", "application_cache"} for row in standalone)
        failures += sum(row["failed"] for row in logical)
        return dict(
            logical_requests=len(requests), upstream_attempts=len(upstream),
            actual_input_tokens=sum(row["input"] for row in upstream if row["source"] == "actual"),
            actual_output_tokens=sum(row["output"] for row in upstream if row["source"] == "actual"),
            estimated_input_tokens=sum(row["input"] for row in upstream if row["committed"] and row["source"] == "estimated"),
            estimated_output_tokens=sum(row["output"] for row in upstream if row["committed"] and row["source"] == "estimated"),
            cached_input_tokens=sum(row["cached"] for row in upstream),
            actual_cached_input_tokens=sum(row["cached"] for row in actual_cache),
            estimated_cached_input_tokens=sum(row["cached"] for row in estimated_cache),
            cache_reported_attempts=len(actual_cache),
            cache_estimated_attempts=len(estimated_cache),
            cache_unavailable_attempts=len(upstream) - len(actual_cache) - len(estimated_cache),
            actual_upstream_cache_hits=sum(row["cached"] > 0 for row in actual_cache),
            upstream_cache_hits=sum(row["cached"] > 0 for row in upstream),
            application_cache_hits=sum(row["cache_hit"] for row in requests),
            coalesced=sum(row["coalesced"] for row in requests),
            latency_ms_sum=sum(row["latency"] for row in upstream),
            failed_requests=failures,
            failed_attempts=sum(row["status"] != "success" for row in upstream),
        )

    @staticmethod
    def _rates(totals):
        app = totals["application_cache_hits"]
        hits = app + totals["upstream_cache_hits"]
        attempts = totals["upstream_attempts"]
        reported = totals["cache_reported_attempts"]
        requests = totals["logical_requests"]
        return dict(
            cache_hits=hits,
            cache_hit_rate=hits / (attempts + app) if attempts or app else 0,
            upstream_cache_hit_rate=totals["actual_upstream_cache_hits"] / reported if reported else None,
            average_latency_ms=totals["latency_ms_sum"] / attempts if attempts else 0,
            failure_rate=totals["failed_requests"] / requests if requests else 0,
        )

    @classmethod
    def _aggregate(cls, rows, logical=None):
        totals = cls._totals(rows, logical)
        return {**totals, **cls._rates(totals)}

    def overview_snapshot(self, account_id=None, *, compact=False):
        return self.query_metrics("24h", account_id, compact=compact)
