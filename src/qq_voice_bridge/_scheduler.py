"""Durable scheduling with at-most-once dispatch per task occurrence."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone as fixed_timezone, tzinfo
from pathlib import Path
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ._llm_budget import SHANGHAI

DEFAULT_TIMEZONE = "Asia/Shanghai"
KINDS = frozenset({"reminder", "morning_greeting", "night_greeting", "important_date",
                   "study_plan", "follow_up", "custom_schedule"})
_TERMINAL = ("sent", "failed", "unknown", "skipped")
_ONE_SHOT = ("once", "date")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS scheduled_tasks (
    task_id TEXT PRIMARY KEY NOT NULL, account_id TEXT NOT NULL,
    chat_type TEXT NOT NULL CHECK(chat_type IN ('private','group')),
    target_id TEXT NOT NULL, creator_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('reminder','morning_greeting','night_greeting',
        'important_date','study_plan','follow_up','custom_schedule')),
    title TEXT NOT NULL, content TEXT NOT NULL,
    schedule_type TEXT NOT NULL CHECK(schedule_type IN ('once','daily','weekly','date','interval')),
    schedule_spec TEXT NOT NULL, timezone TEXT NOT NULL DEFAULT 'Asia/Shanghai',
    next_run_at REAL, status TEXT NOT NULL CHECK(status IN ('active','paused','completed','cancelled')),
    missed_policy TEXT NOT NULL DEFAULT 'skip' CHECK(missed_policy IN ('skip','catch_up_once')),
    max_catchup_sec INTEGER NOT NULL DEFAULT 3600 CHECK(max_catchup_sec >= 0),
    use_llm INTEGER NOT NULL DEFAULT 0 CHECK(use_llm IN (0,1)),
    last_run_at REAL, last_status TEXT, last_error TEXT,
    created_at REAL NOT NULL, updated_at REAL NOT NULL,
    claim_token TEXT, claim_expires_at REAL, run_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS scheduler_due ON scheduled_tasks(status, next_run_at, task_id);
CREATE INDEX IF NOT EXISTS scheduler_scope ON scheduled_tasks(account_id, chat_type, target_id, status);
CREATE INDEX IF NOT EXISTS scheduler_leases ON scheduled_tasks(claim_expires_at) WHERE claim_token IS NOT NULL;
CREATE TABLE IF NOT EXISTS task_executions (
    exec_id TEXT PRIMARY KEY NOT NULL, task_id TEXT NOT NULL REFERENCES scheduled_tasks(task_id),
    scheduled_for REAL NOT NULL, instance_id TEXT NOT NULL, claimed_at REAL NOT NULL,
    finished_at REAL, status TEXT NOT NULL CHECK(status IN ('claimed','sent','failed','unknown','skipped')),
    error TEXT NOT NULL DEFAULT '', llm_used INTEGER NOT NULL DEFAULT 0 CHECK(llm_used IN (0,1)),
    UNIQUE(task_id, scheduled_for)
);
"""

logger = logging.getLogger(__name__)


def resolve_timezone(name: str) -> tzinfo:
    if not isinstance(name, str) or not 1 <= len(name) <= 128:
        raise ValueError(f"Invalid timezone: {name!r}")
    if name == DEFAULT_TIMEZONE:
        return SHANGHAI
    offset = re.fullmatch(r"(?:UTC)?([+-])([01]?\d|2[0-3])(?::([0-5]\d))?", name, re.ASCII)
    if offset:
        sign, hours, minutes = offset.groups()
        delta = timedelta(hours=int(hours), minutes=int(minutes or 0))
        return fixed_timezone(delta if sign == "+" else -delta)
    if name in {"UTC", "Etc/UTC"}:
        return fixed_timezone.utc
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        hint = " On Windows, install tzdata for IANA zones." if "/" in name else ""
        raise ValueError(f"Invalid or unavailable timezone: {name!r}.{hint}") from None
    except (ValueError, OSError):
        raise ValueError(f"Invalid or unavailable timezone: {name!r}") from None


def _number(value: object) -> float:
    if type(value) not in (int, float) or not -10**12 < value < 10**12:
        raise ValueError("Expected a finite number")
    return float(value)


def _integer(value: object, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Integer out of range")
    return value


def _text(value: object, maximum: int, *, empty: bool = False) -> str:
    if (not isinstance(value, str) or len(value) > maximum or
            (not empty and not value.strip()) or "\0" in value or
            any("\ud800" <= char <= "\udfff" for char in value)):
        raise ValueError("Invalid text")
    return value


def _local_timestamp(wall: datetime, zone: tzinfo) -> float:
    # Always select the earlier occurrence of a repeated wall time.
    wall = wall.replace(tzinfo=None)
    first = wall.replace(tzinfo=zone, fold=0).timestamp()
    if datetime.fromtimestamp(first, zone).replace(tzinfo=None) == wall:
        return first
    # In a gap the two hypothetical offsets bracket the transition. TZif
    # transitions have second precision, including non-hour offset changes.
    lo = math.floor(wall.replace(tzinfo=zone, fold=1).timestamp())
    hi = math.ceil(first)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if datetime.fromtimestamp(mid, zone).replace(tzinfo=None) < wall:
            lo = mid
        else:
            hi = mid
    return float(hi)


def _next_run(schedule_type: str, spec: Mapping, zone: tzinfo, after: float) -> float | None:
    """Return the first occurrence strictly after an epoch timestamp.

    once: run_at (epoch); date: ISO date, hour, minute; daily: hour, minute;
    weekly: weekday (Monday = 0), hour, minute; interval: seconds, start_at (first run, epoch).
    """
    if not isinstance(spec, dict):
        raise ValueError("Invalid schedule specification")
    keys = {"once": {"run_at"}, "date": {"date", "hour", "minute"},
            "daily": {"hour", "minute"}, "weekly": {"weekday", "hour", "minute"},
            "interval": {"seconds", "start_at"}}
    if schedule_type not in keys or spec.keys() != keys[schedule_type]:
        raise ValueError("Invalid schedule specification")
    if schedule_type == "once":
        candidate = _number(spec["run_at"])
        return candidate if candidate > after else None
    if schedule_type == "interval":
        start = _number(spec["start_at"])
        seconds = _integer(spec["seconds"], 1, 10**9)
        if start > after:
            return start
        steps = math.floor((after - start) / seconds) + 1
        candidate = start + steps * seconds
        return candidate if candidate > after else candidate + seconds
    hour = _integer(spec["hour"], 0, 23)
    minute = _integer(spec["minute"], 0, 59)
    if schedule_type == "date":
        day = date.fromisoformat(_text(spec["date"], 10))
        candidate = _local_timestamp(datetime.combine(day, datetime.min.time()).replace(
            hour=hour, minute=minute), zone)
        return candidate if candidate > after else None

    local_day = datetime.fromtimestamp(after, zone).date()
    period = 1
    if schedule_type == "weekly":
        weekday = _integer(spec["weekday"], 0, 6)
        local_day += timedelta(days=(weekday - local_day.weekday()) % 7)
        period = 7
    wall = datetime(local_day.year, local_day.month, local_day.day, hour, minute)
    candidate = _local_timestamp(wall, zone)
    if candidate <= after:
        wall += timedelta(days=period)
        candidate = _local_timestamp(wall, zone)
    return candidate


@dataclass(frozen=True, kw_only=True)
class TaskScope:
    """Trusted identity supplied by the authenticated caller, independent of tool arguments."""

    account_id: str
    chat_type: Literal["private", "group"]
    target_id: str
    creator_id: str
    is_owner: bool = False
    is_admin: bool = False

    def __post_init__(self) -> None:
        for value in (self.account_id, self.target_id, self.creator_id):
            _text(value, 128)
        if (self.chat_type not in ("private", "group") or type(self.is_owner) is not bool or
                type(self.is_admin) is not bool):
            raise ValueError("Invalid task scope")
        if self.chat_type == "private" and self.target_id != self.creator_id:
            raise ValueError("Invalid private session")

    @property
    def elevated(self) -> bool:
        return self.is_owner or self.is_admin


def mask_task_content(text: str | None) -> str:
    """Redact free-form text, including short strings and unrecognizable secret formats."""
    return "[已隐藏]" if text else ""


def task_to_public_dict(task: Mapping, mask_sensitive: bool = True) -> dict:
    result = dict(task)
    for key in ("claim_token", "claim_expires_at"):
        result.pop(key, None)
    if mask_sensitive:
        for key in ("title", "content", "last_error", "account_id", "target_id", "creator_id"):
            if key in result:
                result[key] = mask_task_content(result[key])
    if isinstance(result.get("schedule_spec"), str):
        result["schedule_spec"] = json.loads(result["schedule_spec"])
    return result


@dataclass(frozen=True)
class DispatchResult:
    status: Literal["sent", "failed", "unknown", "skipped"]
    error: str = ""
    llm_used: bool = False


class ScheduledTaskStore:
    def __init__(self, path: str | Path = ":memory:", *, clock=time.time):
        self._clock = clock
        self._lock = threading.RLock()
        self._listeners: set[Callable[[], None]] = set()
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(_SCHEMA)
        except BaseException:
            self._db.close()
            raise

    def now(self) -> float:
        value = self._clock()
        if isinstance(value, datetime):
            if value.utcoffset() is None:
                raise ValueError("The scheduler clock must return an aware datetime")
            value = value.timestamp()
        return _number(value)

    def close(self) -> None:
        with self._lock:
            self._listeners.clear()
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

    def _notify(self) -> None:
        with self._lock:
            for listener in self._listeners:
                listener()

    @staticmethod
    def _scope(scope: TaskScope) -> tuple[str, tuple]:
        if scope.elevated:
            return "account_id=?", (scope.account_id,)
        return ("account_id=? AND chat_type=? AND target_id=? AND creator_id=? AND kind='reminder'",
                (scope.account_id, scope.chat_type, scope.target_id, scope.creator_id))

    def get_task(self, task_id: str, *, scope: TaskScope) -> dict | None:
        clause, parameters = self._scope(scope)
        with self._lock:
            row = self._db.execute(f"SELECT * FROM scheduled_tasks WHERE {clause} AND task_id=?",
                                   (*parameters, task_id)).fetchone()
        return dict(row) if row is not None else None

    def count_tasks(self, *, scope: TaskScope) -> int:
        clause, parameters = self._scope(scope)
        with self._lock:
            return self._db.execute(
                f"SELECT COUNT(*) FROM scheduled_tasks WHERE {clause} AND status!='cancelled'",
                parameters,
            ).fetchone()[0]

    def list_tasks(self, *, scope: TaskScope, kind: str | None = None,
                   limit: int = 100, offset: int = 0) -> list[dict]:
        limit = _integer(limit, 1, 1000)
        offset = _integer(offset, 0, 2**63 - 1)
        clause, parameters = self._scope(scope)
        if kind is not None:
            clause += " AND kind=?"
            parameters += (kind,)
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM scheduled_tasks WHERE {clause} AND status!='cancelled' "
                "ORDER BY created_at DESC, task_id LIMIT ? OFFSET ?", (*parameters, limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _validate_settings(settings: dict, now: float) -> tuple[str, float | None]:
        _text(settings["title"], 120, empty=True)
        _text(settings["content"], 1000)
        if settings["missed_policy"] not in ("skip", "catch_up_once"):
            raise ValueError("Invalid missed policy")
        _integer(settings["max_catchup_sec"], 0, 2**31 - 1)
        if type(settings["use_llm"]) is not bool:
            raise ValueError("Invalid use_llm flag")
        spec = settings["schedule_spec"]
        if (settings["schedule_type"] == "interval" and isinstance(spec, dict) and
                spec.keys() == {"seconds"}):
            seconds = _integer(spec["seconds"], 1, 10**9)
            spec = {"seconds": seconds, "start_at": now + seconds}
        zone = resolve_timezone(settings["timezone"])
        try:
            next_run = _next_run(settings["schedule_type"], spec, zone, now)
        except (TypeError, OverflowError, OSError):
            raise ValueError("Invalid schedule") from None
        return json.dumps(spec, allow_nan=False, sort_keys=True), next_run

    def create_task(self, *, scope: TaskScope, content: str, schedule_type: str, schedule_spec: dict,
                    title: str = "", kind: str = "reminder", timezone: str = DEFAULT_TIMEZONE,
                    missed_policy: str = "skip", max_catchup_sec: int = 3600,
                    use_llm: bool = False) -> dict:
        if kind not in KINDS:
            raise ValueError("Invalid task kind")
        if not scope.elevated and (kind != "reminder" or use_llm):
            raise PermissionError("Task configuration is restricted")
        fields = dict(content=content, title=title, schedule_type=schedule_type, schedule_spec=schedule_spec,
                      timezone=timezone, missed_policy=missed_policy, max_catchup_sec=max_catchup_sec,
                      use_llm=use_llm)
        with self._transaction():
            now = self.now()
            fields["schedule_spec"], next_run = self._validate_settings(fields, now)
            if next_run is None:
                raise ValueError("Scheduled time must be in the future")
            task_id = uuid4().hex
            self._db.execute(
                "INSERT INTO scheduled_tasks(task_id, account_id, chat_type, target_id, creator_id, kind, "
                "content, title, schedule_type, schedule_spec, timezone, missed_policy, max_catchup_sec, "
                "use_llm, next_run_at, status, created_at, updated_at) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)",
                (task_id, scope.account_id, scope.chat_type, scope.target_id, scope.creator_id, kind,
                 *fields.values(), next_run, now, now),
            )
            result = self.get_task(task_id, scope=scope)
        self._notify()
        return result

    def _editable(self, task_id: str, scope: TaskScope) -> dict:
        task = self.get_task(task_id, scope=scope)
        if task is None:
            raise PermissionError("Task unavailable")
        if task["claim_token"] or task["status"] not in ("active", "paused"):
            raise ValueError("Task cannot be changed in its current state")
        return task

    def update_task(self, task_id: str, *, scope: TaskScope, **changes) -> dict:
        allowed = ("content", "title", "schedule_type", "schedule_spec", "timezone",
                   "missed_policy", "max_catchup_sec", "use_llm")
        if not changes or changes.keys() - set(allowed):
            raise ValueError("Invalid task changes")
        if not scope.elevated and "use_llm" in changes:
            raise PermissionError("Task configuration is restricted")
        with self._transaction():
            task = self._editable(task_id, scope)
            now = self.now()
            fields = {key: task[key] for key in allowed}
            fields["use_llm"] = bool(fields["use_llm"])
            fields["schedule_spec"] = json.loads(fields["schedule_spec"])
            fields.update(changes)
            fields["schedule_spec"], next_run = self._validate_settings(fields, now)
            if changes.keys().isdisjoint({"schedule_type", "schedule_spec", "timezone"}):
                next_run = task["next_run_at"]
            elif next_run is None:
                raise ValueError("Scheduled time must be in the future")
            assignments = ", ".join(f"{key}=?" for key in allowed)
            self._db.execute(f"UPDATE scheduled_tasks SET {assignments}, next_run_at=?, updated_at=? WHERE task_id=?",
                             (*fields.values(), next_run, now, task_id))
            result = self.get_task(task_id, scope=scope)
        self._notify()
        return result

    def _set_status(self, task_id: str, scope: TaskScope, status: str) -> dict:
        with self._transaction():
            task = self._editable(task_id, scope)
            now = self.now()
            next_run = task["next_run_at"]
            if status == "cancelled":
                next_run = None
            elif status == "active" and task["status"] == "paused" and (next_run is None or next_run <= now):
                next_run = self._task_next(task, now)
                if next_run is None:
                    raise ValueError("Reschedule the one-time task before resuming it")
            self._db.execute("UPDATE scheduled_tasks SET status=?, next_run_at=?, updated_at=? WHERE task_id=?",
                             (status, next_run, now, task_id))
            result = self.get_task(task_id, scope=scope)
        self._notify()
        return result

    def pause_task(self, task_id: str, *, scope: TaskScope) -> dict:
        return self._set_status(task_id, scope, "paused")

    def resume_task(self, task_id: str, *, scope: TaskScope) -> dict:
        return self._set_status(task_id, scope, "active")

    def cancel_task(self, task_id: str, *, scope: TaskScope) -> dict:
        return self._set_status(task_id, scope, "cancelled")

    # Keep the cancellation tombstone and the occurrence ledger for deduplication.
    delete_task = cancel_task

    @staticmethod
    def _task_next(task: Mapping, after: float, *, zone: tzinfo | None = None) -> float | None:
        if task["schedule_type"] in _ONE_SHOT:
            return None
        return _next_run(task["schedule_type"], json.loads(task["schedule_spec"]),
                         zone or resolve_timezone(task["timezone"]), after)

    def _advance(self, task: Mapping, now: float, status: str, error: str, *, claimed: bool) -> None:
        try:
            zone = resolve_timezone(task["timezone"])
        except ValueError:
            # Keep the occurrence ledger intact even when a host loses its zone database.
            next_run = task["next_run_at"]
            task_status = "paused"
            error = "invalid_or_unavailable_timezone"
        else:
            next_run = self._task_next(task, max(now, task["next_run_at"]), zone=zone)
            task_status = "completed" if next_run is None else "active"
        self._db.execute(
            "UPDATE scheduled_tasks SET next_run_at=?, status=?, updated_at=?, last_status=?, last_error=?, "
            "last_run_at=CASE WHEN ? THEN ? ELSE last_run_at END, run_count=run_count+?, "
            "claim_token=NULL, claim_expires_at=NULL WHERE task_id=?",
            (next_run, task_status, now, status, error,
             claimed, now, claimed, task["task_id"]),
        )

    def _skip_reason(self, task: Mapping, now: float, grace: float) -> str:
        lateness = now - task["next_run_at"]
        if lateness <= grace:
            return ""
        if task["missed_policy"] == "skip" or lateness > task["max_catchup_sec"]:
            return "missed_window"
        return ""

    def _skip(self, task: Mapping, now: float, reason: str, instance_id: str) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO task_executions(exec_id, task_id, scheduled_for, instance_id, "
            "claimed_at, finished_at, status, error) VALUES(?, ?, ?, ?, ?, ?, 'skipped', ?)",
            (uuid4().hex, task["task_id"], task["next_run_at"], instance_id, now, now, reason),
        )
        self._advance(task, now, "skipped", reason, claimed=False)

    def handle_overdue(self, now: float | None = None) -> int:
        """Advance expired occurrences without consuming eligible catch-up deliveries."""
        with self._transaction():
            now = self.now() if now is None else _number(now)
            rows = self._db.execute(
                "SELECT * FROM scheduled_tasks WHERE status='active' AND next_run_at<? "
                "AND claim_token IS NULL AND (missed_policy='skip' OR next_run_at+max_catchup_sec<?)",
                (now, now),
            ).fetchall()
            for task in rows:
                self._skip(task, now, "missed_window", "maintenance")
        return len(rows)

    def claim_due_tasks(self, instance_id: str, *, now: float | None = None, lease_sec: float = 60,
                        limit: int = 32, max_catchups_per_tick: int = 5, due_grace_sec: float = 0,
                        claimed_at: float | None = None) -> list[dict]:
        _text(instance_id, 128)
        limit = _integer(limit, 1, 1000)
        catchup_limit = _integer(max_catchups_per_tick, 0, 1000)
        lease_sec = _number(lease_sec)
        grace = _number(due_grace_sec)
        if lease_sec <= 0 or grace < 0:
            raise ValueError("Invalid claim timing")
        claims = []
        with self._transaction():
            now = self.now() if now is None else _number(now)
            claimed_at = now if claimed_at is None else max(now, _number(claimed_at))
            # Keyset batches keep the index traversal bounded in memory while rows advance.
            cursor = (-math.inf, "")
            catchups = 0
            while len(claims) < limit:
                rows = self._db.execute(
                    "SELECT * FROM scheduled_tasks WHERE status='active' AND claim_token IS NULL "
                    "AND next_run_at<=? AND (next_run_at, task_id)>(?, ?) ORDER BY next_run_at, task_id LIMIT 64",
                    (now, *cursor),
                ).fetchall()
                if not rows:
                    break
                for task in rows:
                    scheduled_for = task["next_run_at"]
                    cursor = (scheduled_for, task["task_id"])
                    catchup = now - scheduled_for > grace
                    reason = self._skip_reason(task, now, grace)
                    if catchup and claimed_at - scheduled_for > task["max_catchup_sec"]:
                        reason = "missed_window"
                    if not reason and catchup and catchups >= catchup_limit:
                        reason = "catchup_limit"
                    if reason:
                        self._skip(task, claimed_at, reason, instance_id)
                        continue
                    exec_id = uuid4().hex
                    inserted = self._db.execute(
                        "INSERT OR IGNORE INTO task_executions(exec_id, task_id, scheduled_for, instance_id, "
                        "claimed_at, status) VALUES(?, ?, ?, ?, ?, 'claimed')",
                        (exec_id, task["task_id"], scheduled_for, instance_id, claimed_at),
                    ).rowcount
                    if not inserted:
                        # A time edit or a wall-clock rewind can revisit a finalized slot.
                        self._advance(task, claimed_at, "skipped", "duplicate_occurrence", claimed=False)
                        continue
                    expires_at = claimed_at + lease_sec
                    self._db.execute(
                        "UPDATE scheduled_tasks SET claim_token=?, claim_expires_at=? WHERE task_id=?",
                        (exec_id, expires_at, task["task_id"]),
                    )
                    claims.append(dict(task, exec_id=exec_id, scheduled_for=scheduled_for, catchup=catchup,
                                       claim_token=exec_id, claim_expires_at=expires_at))
                    catchups += catchup
                    if len(claims) == limit:
                        break
        return claims

    def _finish(self, task: Mapping, exec_id: str, now: float, status: str, error: str, llm_used: bool) -> None:
        self._db.execute("UPDATE task_executions SET finished_at=?, status=?, error=?, llm_used=? WHERE exec_id=?",
                         (now, status, error, llm_used, exec_id))
        self._advance(task, now, status, error, claimed=True)

    def complete_execution(self, exec_id: str, *, status: str, error: str = "", llm_used: bool = False,
                           now: float | None = None) -> bool:
        if status not in _TERMINAL or type(llm_used) is not bool:
            raise ValueError("Invalid execution result")
        _text(error, 512, empty=True)
        with self._transaction():
            task = self._db.execute(
                "SELECT t.* FROM task_executions e JOIN scheduled_tasks t ON t.task_id=e.task_id "
                "WHERE e.exec_id=? AND e.status='claimed' AND t.claim_token=e.exec_id", (exec_id,),
            ).fetchone()
            if task is None:
                return False
            self._finish(task, exec_id, self.now() if now is None else _number(now), status, error, llm_used)
        return True

    def recover_stale_claims(self, now: float | None = None) -> int:
        with self._transaction():
            now = self.now() if now is None else _number(now)
            rows = self._db.execute("SELECT * FROM scheduled_tasks WHERE claim_token IS NOT NULL "
                                    "AND claim_expires_at<=?", (now,)).fetchall()
            for task in rows:
                self._finish(task, task["claim_token"], now, "unknown", "lease_expired", False)
        return len(rows)

    def next_wake_at(self) -> float | None:
        with self._lock:
            due = self._db.execute("SELECT next_run_at FROM scheduled_tasks WHERE status='active' "
                                   "AND next_run_at IS NOT NULL AND claim_token IS NULL "
                                   "ORDER BY next_run_at LIMIT 1").fetchone()
            lease = self._db.execute("SELECT MIN(claim_expires_at) FROM scheduled_tasks "
                                     "WHERE claim_token IS NOT NULL").fetchone()[0]
        return min((value for value in (due[0] if due else None, lease) if value is not None), default=None)


class TaskScheduler:
    """Run one dispatcher per scheduler. Dispatchers return a confirmed terminal result.

    Exceptions and interrupted I/O have an unknown delivery outcome. An optional
    renderer is only called when a task explicitly enables use_llm.
    """

    def __init__(self, store: ScheduledTaskStore, *, dispatcher: Callable[[dict], Awaitable[DispatchResult]],
                 clock=None, render_with_llm: Callable[[dict], Awaitable[str]] | None = None,
                 instance_id: str | None = None, max_catchups_per_tick: int = 5,
                 dispatch_timeout_sec: float = 30):
        self.store = store
        self._clock = clock or store.now
        self._dispatcher = dispatcher
        self._render = render_with_llm
        self._instance_id = instance_id or uuid4().hex
        self._max_catchups = _integer(max_catchups_per_tick, 0, 1000)
        self._dispatch_timeout = _number(dispatch_timeout_sec)
        if self._dispatch_timeout <= 0:
            raise ValueError("Invalid dispatcher timeout")
        self._event = asyncio.Event()
        self._tick_lock = asyncio.Lock()
        self._runner: asyncio.Task | None = None
        self._delivery: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    def wake(self) -> None:
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(self._event.set)

    async def _dispatch(self, claim: dict) -> None:
        exec_id = claim["exec_id"]
        llm_used = False
        delivery_started = False
        status, error = "unknown", "dispatch_outcome_unknown"
        try:
            async with asyncio.timeout(self._dispatch_timeout):
                if claim["use_llm"] and self._render is not None:
                    llm_used = True
                    claim = dict(claim, content=_text(await self._render(claim.copy()), 1000))
                delivery_started = True
                result = await self._dispatcher(claim)
                if (not isinstance(result, DispatchResult) or result.status not in _TERMINAL or
                        type(result.llm_used) is not bool):
                    raise ValueError("Invalid dispatch result")
                error = _text(result.error, 512, empty=True)
                status = result.status
                llm_used = llm_used or result.llm_used
        except asyncio.CancelledError:
            status, error = ("unknown" if delivery_started else "failed"), "scheduler_stopped"
            raise
        except Exception:
            if not delivery_started:
                status, error = "failed", "render_failed"
        finally:
            self.store.complete_execution(exec_id, status=status, error=error, llm_used=llm_used, now=self._now())

    def _now(self) -> float:
        value = self._clock()
        if isinstance(value, datetime) and value.utcoffset() is not None:
            value = value.timestamp()
        return _number(value)

    async def tick(self, *, due_grace_sec: float = 0) -> int:
        async with self._tick_lock:
            if self._closed:
                return 0
            now = self._now()
            self.store.recover_stale_claims(now)
            remaining = self._max_catchups
            count = 0
            while not self._closed:
                claims = self.store.claim_due_tasks(
                    self._instance_id, now=now, limit=1, max_catchups_per_tick=remaining,
                    lease_sec=self._dispatch_timeout + 30, due_grace_sec=due_grace_sec, claimed_at=self._now(),
                )
                if not claims:
                    break
                claim = claims[0]
                remaining -= claim["catchup"]
                self._delivery = asyncio.create_task(self._dispatch(claim))
                try:
                    await self._delivery
                finally:
                    # A cancellation before the coroutine starts leaves its finally unentered.
                    if self._delivery.cancelled():
                        self.store.complete_execution(claim["exec_id"], status="unknown",
                                                      error="scheduler_stopped", now=self._now())
                    self._delivery = None
                count += 1
            return count

    def start(self) -> asyncio.Task:
        if self._closed:
            raise RuntimeError("Scheduler is closed")
        if self._runner is None or self._runner.done():
            self._runner = asyncio.create_task(self.run())
        return self._runner

    async def run(self) -> None:
        current = asyncio.current_task()
        if self._closed:
            return
        if self._runner is not None and self._runner is not current and not self._runner.done():
            raise RuntimeError("Scheduler already running")
        self._runner = current
        self._loop = asyncio.get_running_loop()
        with self.store._lock:
            self.store._listeners.add(self.wake)
        # Startup is strict. An armed timer gets a small allowance for event-loop jitter.
        armed_for = None
        try:
            while not self._closed:
                self._event.clear()
                try:
                    now = self._now()
                    grace = 1 if armed_for is not None and 0 <= now - armed_for <= 1 else 0
                    await self.tick(due_grace_sec=grace)
                    armed_for = self.store.next_wake_at()
                    delay = 60 if armed_for is None else min(60, max(0, armed_for - self._now()))
                except Exception:
                    logger.warning("Scheduled task processing failed")
                    armed_for, delay = None, 60
                try:
                    await asyncio.wait_for(self._event.wait(), timeout=delay)
                except TimeoutError:
                    pass
        finally:
            with self.store._lock:
                self.store._listeners.discard(self.wake)
            self._loop = None

    async def stop(self) -> None:
        if asyncio.current_task() in (self._runner, self._delivery):
            raise RuntimeError("Stop the scheduler from outside its dispatcher")
        self._closed = True
        if self._runner is not None and not self._runner.done():
            self._runner.cancel()
            await asyncio.gather(self._runner, return_exceptions=True)
        if self._delivery is not None and not self._delivery.done():
            self._delivery.cancel()
        async with self._tick_lock:
            self.store.close()
