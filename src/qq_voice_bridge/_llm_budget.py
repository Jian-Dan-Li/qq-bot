from __future__ import annotations

import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    SHANGHAI = ZoneInfo("Asia/Shanghai")
except ZoneInfoNotFoundError:
    SHANGHAI = timezone(timedelta(hours=8), "Asia/Shanghai")

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _shanghai_time(timestamp: float) -> datetime:
    return (_EPOCH + timedelta(seconds=timestamp)).astimezone(SHANGHAI)


@dataclass(frozen=True)
class UsageReport:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    source: Literal["actual", "estimated", "unknown"] = "unknown"

    def __post_init__(self):
        counts = (self.input_tokens, self.output_tokens, self.cached_input_tokens)
        if any(type(n) is not int or not 0 <= n <= 2**53 - 1 for n in counts):
            raise ValueError("Token counts must be nonnegative integers")
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError("Cached tokens exceed input tokens")
        if self.source not in ("actual", "estimated", "unknown"):
            raise ValueError("Invalid usage source")


def estimate_tokens(text: str) -> int:
    non_ascii = sum(not char.isascii() for char in text)
    return non_ascii + (len(text) - non_ascii + 3) // 4


def parse_usage(data: dict, provider: str = "") -> UsageReport | None:
    usage = data.get("usageMetadata" if provider == "gemini" else "usage")
    if not isinstance(usage, dict):
        return None
    details = usage.get("input_tokens_details", usage.get("prompt_tokens_details"))
    cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
    output = usage.get("candidatesTokenCount", usage.get("output_tokens", usage.get("completion_tokens")))
    if provider == "gemini" and "thoughtsTokenCount" in usage:
        thoughts = usage["thoughtsTokenCount"]
        if type(thoughts) is not int or thoughts < 0:
            return None
        if output is None:
            output = 0
        if type(output) is not int or output < 0:
            return None
        output += thoughts
    try:
        return UsageReport(
            usage.get("promptTokenCount", usage.get("input_tokens", usage.get("prompt_tokens"))),
            output,
            usage.get("cachedContentTokenCount", usage.get("cached_input_tokens",
                      usage.get("prompt_cache_hit_tokens", cached))),
            "actual",
        )
    except ValueError:
        return None


BUDGET_LIMIT_MESSAGE = "\u4eca\u65e5\u5bf9\u8bdd\u989d\u5ea6\u5df2\u8fbe\u4e0a\u9650\uff0c\u7a0d\u540e\u518d\u804a\u5440\u3002"


class BudgetDeniedError(RuntimeError):
    def __init__(self, dimension: str, metric: str):
        self.dimension = dimension
        self.metric = metric
        super().__init__(f"LLM budget exceeded: {dimension}.{metric}")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, ts REAL NOT NULL, day TEXT NOT NULL, account TEXT NOT NULL,
    group_id TEXT NOT NULL, user_id TEXT NOT NULL, model TEXT NOT NULL, purpose TEXT NOT NULL,
    input INTEGER NOT NULL, output INTEGER NOT NULL, cached INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'estimated', status TEXT NOT NULL DEFAULT 'reserved',
    committed INTEGER NOT NULL DEFAULT 0, latency REAL NOT NULL DEFAULT 0,
    cache_hit INTEGER NOT NULL DEFAULT 0, coalesced INTEGER NOT NULL DEFAULT 0,
    logical_id TEXT NOT NULL DEFAULT '', submitted INTEGER NOT NULL DEFAULT 0,
    error_kind TEXT NOT NULL DEFAULT '', degraded_from TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS attempts_day ON attempts(day, status);
CREATE INDEX IF NOT EXISTS attempts_ts ON attempts(ts);
CREATE TABLE IF NOT EXISTS logical_requests (
    id TEXT PRIMARY KEY, ts REAL NOT NULL, account TEXT NOT NULL, model TEXT NOT NULL,
    cache_hit INTEGER NOT NULL, coalesced INTEGER NOT NULL, failed INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    ts REAL NOT NULL, account TEXT NOT NULL, kind TEXT NOT NULL, reason TEXT NOT NULL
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
    def __init__(self, path: str | Path = ":memory:", *, clock=time.time):
        self._clock = clock
        self._lock = threading.RLock()
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self.recover_stale_reservations()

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
                "INSERT INTO attempts(id, ts, day, account, group_id, user_id, model, purpose, input, output, logical_id)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (attempt_id, now, day, account_id, group_id, user_id, model_id, purpose,
                 usage.input_tokens, usage.output_tokens, logical_id),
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
                "UPDATE attempts SET input=?, output=?, cached=?, source=?, status=?, latency=?, "
                "error_kind=?, cache_hit=?, coalesced=?, degraded_from=?, committed=?, submitted=? "
                "WHERE id=? AND status='reserved'",
                (usage.input_tokens, usage.output_tokens, usage.cached_input_tokens, usage.source,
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

    def recover_stale_reservations(self, max_age_sec=300):
        with self._transaction():
            return self._db.execute(
                "UPDATE attempts SET status=CASE committed WHEN 1 THEN 'unknown_outcome' ELSE 'released' END,"
                " error_kind=CASE committed WHEN 1 THEN 'unknown_outcome' ELSE '' END"
                " WHERE status='reserved' AND ts<=?", (self._clock() - max_age_sec,),
            ).rowcount

    def record_logical(
        self, request_id, *, account_id, model_id="", cache_hit=False, coalesced=False, failed=False,
    ):
        with self._transaction():
            self._db.execute(
                "INSERT OR IGNORE INTO logical_requests VALUES(?,?,?,?,?,?,?)",
                (request_id, self._clock(), account_id, model_id, cache_hit, coalesced, failed),
            )

    def record_event(self, kind, *, account_id="", reason=""):
        if kind not in _EVENT_KINDS:
            raise ValueError("Invalid LLM event")
        with self._transaction():
            self._db.execute("INSERT INTO events VALUES(?,?,?,?)",
                             (self._clock(), account_id, kind, reason if reason in _EVENT_REASONS else ""))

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
                    "SELECT kind, COUNT(*) FROM events WHERE ts>? AND ts<=?" + clause + " GROUP BY kind",
                    params,
                ).fetchall()
                return {
                    **self._aggregate(rows, logical), "range_key": range_key,
                    "alert_counts": {kind: total for kind, total in alerts if kind in _EVENT_KINDS},
                }
            events = self._db.execute(
                "SELECT ts, kind, reason FROM events WHERE ts>? AND ts<=?" + clause
                + " ORDER BY ts DESC LIMIT 100", params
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
                {"ts": event["ts"], "kind": event["kind"],
                 "reason": event["reason"] if event["reason"] in _EVENT_REASONS else ""}
                for event in events if event["kind"] in _EVENT_KINDS
            ],
        }

    @staticmethod
    def _aggregate(rows, logical=None):
        upstream = [row for row in rows if row["submitted"]]
        standalone = rows if logical is None else [row for row in rows if not row["logical_id"]]
        logical = logical or []
        requests = [*standalone, *logical]
        application_hits = sum(row["cache_hit"] for row in requests)
        upstream_hits = sum(row["cached"] > 0 for row in upstream)
        failures = sum(row["status"] not in {"success", "application_cache"} for row in standalone)
        failures += sum(row["failed"] for row in logical)
        return dict(
            logical_requests=len(requests), upstream_attempts=len(upstream),
            actual_input_tokens=sum(row["input"] for row in upstream if row["source"] == "actual"),
            actual_output_tokens=sum(row["output"] for row in upstream if row["source"] == "actual"),
            estimated_input_tokens=sum(row["input"] for row in upstream if row["committed"] and row["source"] == "estimated"),
            estimated_output_tokens=sum(row["output"] for row in upstream if row["committed"] and row["source"] == "estimated"),
            cached_input_tokens=sum(row["cached"] for row in upstream),
            cache_hits=application_hits + upstream_hits, application_cache_hits=application_hits,
            upstream_cache_hits=upstream_hits,
            cache_hit_rate=(application_hits + upstream_hits) / (len(upstream) + application_hits)
            if upstream or application_hits else 0,
            coalesced=sum(row["coalesced"] for row in requests),
            average_latency_ms=sum(row["latency"] for row in upstream) / len(upstream) if upstream else 0,
            failure_rate=failures / len(requests) if requests else 0,
        )

    def overview_snapshot(self, account_id=None, *, compact=False):
        return self.query_metrics("24h", account_id, compact=compact)
