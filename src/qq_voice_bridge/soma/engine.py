"""Synchronous coordinator. The host owns scheduling and message delivery."""
import asyncio
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial, wraps
import sqlite3
import threading
from pathlib import Path

from .body import BodyEngine
from .clock import SomaClock, resolve_timezone
from .expression import SomaExpressionBuilder
from .heart import CARING, CASUAL, POSITIVE, RELATION_STAGES, SERIOUS, SKIP, HeartEngine
from .mind import MindEngine
from .models import (EMOTIONS, EXPRESSION_FACTORS, BodyState, ChatMood, MindState, RelationState,
                     SomaDecisionRecord, SomaExpressionPlan, SomaHealth, SomaScope, SomaSnapshot,
                     label, number)
from .policy import (MODES, default_soma_rollout, normalize_soma_policy, normalize_soma_rollout,
                     validate_soma_policy_patch)
from .rhythm import RhythmEngine
from .store import PersonaState, SomaStorageError, SomaStore, check_revision

_ERRORS = (SomaStorageError, sqlite3.Error, OSError)
_PENDING_LIMIT = 512
_UNSET = object()
_RHYTHM_FIELDS = (
    "timezone", "weekday_wake", "weekday_sleep", "weekend_wake", "weekend_sleep",
    "daily_jitter_minutes", "nap_enabled", "nap_start", "nap_duration_minutes",
    "sleep_simulation_mode",
)
_EXPLICIT_CODES = {"ok", "disabled", "uninitialized", "busy", "degraded", "schema_missing",
                   "invalid_data", "corrupt", "unsupported_schema", "stopped"}


def _guard(fallback=None):
    """Keep I/O failures local. Validation and revision conflicts are caller-visible."""
    def decorate(fn):
        @wraps(fn)
        def call(self, *args, **kwargs):
            with self._lock:
                try:
                    result = fn(self, *args, **kwargs)
                except _ERRORS as exc:
                    self._degrade(exc)
                    return fallback(self, *args, **kwargs) if callable(fallback) else fallback
                if self._failed and not self._stopped and not self._corrupt:
                    self._verify_recovery()
                return result
        return call
    return decorate


class SomaEngine:
    def __init__(self, store, *, clock=None, policy=None, policy_provider=None, persona_resolver=None,
                 rollout_provider=None, access_checker=None):
        """Accept an open SomaStore or a path. Provider supplies initial hot policy.

        The optional resolver maps (account_id, persona_id) to a stable label source.
        Only its digest leaves this boundary.
        """
        self._lock = threading.RLock()
        self.clock = clock or SomaClock()
        self._path = None if isinstance(store, SomaStore) else store
        self.store = store if self._path is None else None
        self._ro_store = None
        self._policy = normalize_soma_policy(policy_provider() if policy_provider else policy)
        self._rollout = normalize_soma_rollout(rollout_provider() if rollout_provider else None)
        self._rollout_provider = rollout_provider
        self._access_checker = access_checker
        self._resolver = persona_resolver
        self.policy_revision = 0
        self.rollout_revision = 0
        self._corrupt = self._failed = self._stopped = False
        self._health_code = ""
        self._pending_invalidations = deque(maxlen=_PENDING_LIMIT)
        self._pending_flush = False
        self._last_tick = 0.
        self._cleanup_at = None
        self._decisions = deque(maxlen=512)
        self._history = OrderedDict()
        self._shadow_history = OrderedDict()
        self._executor = None
        self._ensure_executor()
        self.start()

    # ------------------------------------------------------------------ lifecycle
    def _ensure_executor(self):
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="soma")
        return self._executor

    async def run_async(self, fn, *args, **kwargs):
        """Run blocking Soma work on the dedicated executor (never the event loop)."""
        executor = self._executor
        if executor is None:
            return await asyncio.to_thread(fn, *args, **kwargs)
        loop = asyncio.get_running_loop()
        try:
            return await loop.run_in_executor(executor, partial(fn, *args, **kwargs))
        except RuntimeError:
            return await asyncio.to_thread(fn, *args, **kwargs)

    def request_stop(self):
        """Fast, non-blocking stop flag used during application shutdown."""
        self._stopped = True
        return True

    def _close_ro(self):
        if self._ro_store is not None:
            try:
                self._ro_store.close()
            except _ERRORS:
                pass
            self._ro_store = None

    def _degrade(self, exc):
        self._failed = True
        text = str(exc).lower()
        code = self._health_code or "degraded"
        if (self.store and self.store.corrupt_detected) or any(
                word in text for word in ("corrupt", "malformed", "not a database")):
            self._corrupt = True
            code = "corrupt"
        elif "unsupported schema" in text:
            code = "unsupported_schema"
        elif "invalid stored" in text:
            code = "invalid_data"
        elif "schema missing" in text or "no such table" in text or "no such column" in text:
            code = "schema_missing"
        elif "busy" in text or "locked" in text:
            code = "busy"
        self._health_code = code if code in _EXPLICIT_CODES else "degraded"

    def _verify_recovery(self):
        if self._stopped or self._corrupt or self.store is None:
            return False
        if self._pending_invalidations or self._pending_flush:
            return False
        try:
            healthy = self.store.verify_health()
            if healthy:
                self._failed = False
                self._health_code = ""
                return True
            report = self.store.schema_report()
        except _ERRORS as exc:
            self._degrade(exc)
            return False
        status = report.get("status", "degraded")
        if report.get("ok") or status not in _EXPLICIT_CODES:
            status = "degraded"
        if status == "corrupt":
            self._corrupt = True
        self._failed = True
        self._health_code = status
        return False

    def _try_reopen(self):
        """Attempt verified recovery from a previously corrupt database file."""
        if self._path is None:
            return False
        path = Path(self._path)
        if path.is_dir():
            path /= "soma.db"
        if not path.exists():
            return False
        try:
            with self._lock:
                if self.store is not None:
                    try:
                        self.store.close()
                    except _ERRORS:
                        pass
                self._close_ro()
                store = SomaStore(self._path)
                if not store.verify_health():
                    store.close()
                    return False
                self.store = store
                self._corrupt = False
                self._failed = False
                self._health_code = ""
                self._pending_flush = True
                self._flush_pending_safe(store)
                return True
        except _ERRORS:
            self._corrupt = True
            return False

    def _db(self):
        if self._stopped:
            raise SomaStorageError("Unavailable")
        if self._corrupt and not self._try_reopen():
            raise SomaStorageError("Corrupt Soma database")
        if self.store is None:
            self._close_ro()
            store = SomaStore(self._path)
            self.store = store
            self._pending_flush = True
            self._flush_pending_safe(store)
        else:
            if getattr(self.store, "_db", None) is None:
                self.store.open()
            if self._pending_invalidations or self._pending_flush:
                self._flush_pending_safe(self.store)
        return self.store

    def _existing_db(self, *, write=False):
        if self._stopped:
            return None
        if self._corrupt and not self._try_reopen():
            return None
        if self.store is not None:
            return self._db()
        if self._path is None:
            return None
        path = Path(self._path)
        if path.is_dir():
            path /= "soma.db"
        if not path.exists():
            return None
        if write:
            self._close_ro()
            store = SomaStore(self._path)
            self.store = store
            self._pending_flush = True
            self._flush_pending_safe(store)
            return store
        if self._ro_store is None:
            self._ro_store = SomaStore(self._path, read_only=True)
        return self._ro_store

    def _queue_pending(self, account_id, chat_key, memory_id):
        record = (str(account_id), str(chat_key or ""), str(memory_id or ""), float(self.clock.now()))
        if record not in self._pending_invalidations:
            self._pending_invalidations.append(record)
        self._failed = True
        if self._health_code in ("", "ok", "disabled", "uninitialized"):
            self._health_code = "degraded"
        store = self.store
        if store is not None and not store.read_only and not self._corrupt:
            try:
                with store.transaction() as tx:
                    tx.execute(
                        "INSERT OR IGNORE INTO soma_pending_invalidation"
                        "(account_id,scope_key,memory_id,created_at) VALUES(?,?,?,?)",
                        record)
            except _ERRORS:
                self._pending_flush = True

    def _flush_pending_safe(self, db):
        if db is None or db.read_only:
            return
        if not self._pending_invalidations and not self._pending_flush:
            return
        try:
            records = list(self._pending_invalidations)
            if records:
                with db.transaction() as tx:
                    for account_id, scope_key, memory_id, created_at in records:
                        tx.execute(
                            "INSERT OR IGNORE INTO soma_pending_invalidation"
                            "(account_id,scope_key,memory_id,created_at) VALUES(?,?,?,?)",
                            (account_id, scope_key, memory_id, created_at))
                self._pending_invalidations.clear()
            for account_id, scope_key, memory_id, _created in db.list_pending_invalidations():
                try:
                    with db.transaction() as tx:
                        if memory_id:
                            db.invalidate_events_by_memory(
                                account_id, memory_id, chat_key=scope_key, now=self.clock.now())
                        elif scope_key:
                            db.invalidate_scope_events(account_id, scope_key)
                        else:
                            db.invalidate_account_events(account_id)
                        tx.execute(
                            "DELETE FROM soma_pending_invalidation WHERE account_id=? AND scope_key=? "
                            "AND memory_id=?", (account_id, scope_key, memory_id))
                except _ERRORS as exc:
                    self._degrade(exc)
                    self._pending_flush = True
                    return
            self._pending_flush = bool(db.list_pending_invalidations())
        except _ERRORS as exc:
            self._degrade(exc)
            self._pending_flush = True

    @_guard(False)
    def start(self):
        self._stopped = False
        self._ensure_executor()
        if self._policy.mode != "off":
            self._db().open()
        elif self._pending_invalidations:
            path = Path(self._path) if self._path is not None else None
            if path is not None:
                if path.is_dir():
                    path /= "soma.db"
                if path.exists():
                    self._existing_db(write=True)
        if self.store is None:
            if self._policy.mode == "off" and not self._pending_invalidations:
                self._failed = False
                self._health_code = ""
        else:
            self._verify_recovery()
        return True

    def stop(self):
        self._stopped = True
        with self._lock:
            self._history.clear()
            self._shadow_history.clear()
            try:
                if (self._pending_invalidations and self.store is not None
                        and not self.store.read_only and not self._corrupt):
                    with self.store.transaction() as tx:
                        for record in self._pending_invalidations:
                            tx.execute(
                                "INSERT OR IGNORE INTO soma_pending_invalidation"
                                "(account_id,scope_key,memory_id,created_at) VALUES(?,?,?,?)",
                                record)
                if self.store is not None:
                    self.store.close()
            except _ERRORS as exc:
                self._degrade(exc)
            self._close_ro()
        executor = self._executor
        self._executor = None
        if executor is not None:
            try:
                if not threading.current_thread().name.startswith("soma"):
                    executor.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
        return True

    def get_policy(self):
        return self._policy

    # ------------------------------------------------------------------ rollout
    def get_rollout(self):
        with self._lock:
            return normalize_soma_rollout(self._rollout)

    def _rollout_account(self, account_id):
        accounts = self._rollout.get("accounts", {})
        return accounts.get(str(account_id), {})

    def _rollout_fault(self, account_id=None):
        """Return (global_invalid, account_invalid, error_reason) for fail-closed gating."""
        global_invalid = bool(self._rollout.get("_global_invalid"))
        invalid_accounts = self._rollout.get("_invalid_accounts") or ()
        account_invalid = account_id is not None and str(account_id) in invalid_accounts
        reason = str(self._rollout.get("_error_reason") or "")
        return global_invalid, account_invalid, reason

    def _rollout_target(self, scope, account):
        """Match rollout targets; explicit user/group targets must pass access checks."""
        if not account:
            return False
        if scope.persona_id in account.get("active_personas", ()):
            return True
        if scope.chat_type == "group":
            group_id = scope.scope_key.removeprefix("group:")
            return (bool(group_id) and group_id in account.get("active_groups", ())
                    and self._access_allowed(scope))
        if scope.chat_type == "private":
            user_id = scope.scope_key.removeprefix("private:") or scope.sender_id
            return (bool(user_id) and user_id in account.get("active_private_users", ())
                    and self._access_allowed(scope))
        return False

    def _access_allowed(self, scope):
        checker = self._access_checker
        if checker is None:
            return True
        try:
            return bool(checker(scope))
        except Exception:
            return False

    def effective_mode(self, scope):
        """Resolve the effective mode for one scope from global policy and rollout.

        Fail-closed guarantee: corrupt rollout configuration NEVER expands Active
        scope. Global corruption blocks formal injection across all accounts
        (degrading to shadow); single-account corruption blocks formal injection
        for that account while leaving unrelated valid accounts intact.
        """
        p = self._policy
        if p.mode == "off":
            return "off"
        if scope.chat_type == "group" and not p.group_state_enabled:
            return "off"
        global_invalid, account_invalid, _ = self._rollout_fault(scope.account_id)
        if global_invalid or account_invalid:
            return "shadow"
        account = self._rollout_account(scope.account_id)
        if p.mode == "shadow":
            if self._rollout_target(scope, account):
                return "active"
            return "shadow"
        # Global active: keep 100% compatibility unless the account opted into scoped rollout.
        if account.get("scope_mode", "global") == "scoped":
            if self._rollout_target(scope, account):
                return "active"
            return account.get("fallback_mode", "off")
        return "active"

    def effective_scope_info(self, account_id, persona_id=""):
        """Structured, redacted scope breakdown shared by Admin API and summaries."""
        p = self._policy
        global_invalid, account_invalid, error_reason = self._rollout_fault(account_id)
        rollout_invalid = global_invalid or account_invalid
        account = {} if rollout_invalid else self._rollout_account(account_id)
        users = len(account.get("active_private_users", ()))
        personas = len(account.get("active_personas", ()))
        configured_groups = len(account.get("active_groups", ()))
        groups = configured_groups if p.group_state_enabled else 0
        fallback_mode = account.get("fallback_mode", "off")
        if rollout_invalid:
            account_scope_mode = "corrupt"
        elif account.get("scope_mode", "global") == "scoped":
            account_scope_mode = "scoped"
        elif p.mode == "shadow" and (users or personas or configured_groups):
            account_scope_mode = "scoped"
        else:
            account_scope_mode = "global"

        parts = []
        if users:
            parts.append(f"{users} 个私聊对象")
        if groups:
            parts.append(f"{groups} 个群聊")
        if personas:
            parts.append(f"{personas} 个指定角色")
        active_text = "、".join(parts)

        persona_in_list = bool(persona_id) and persona_id in account.get("active_personas", ())
        has_chat_targets = bool(users or groups)

        if p.mode == "off":
            current_persona_mode = "off"
            current_persona_label = "关闭"
            has_active_targets = False
            summary = "当前 Soma 处于关闭状态。"
            effective_fallback = "off"
        elif rollout_invalid:
            current_persona_mode = "shadow"
            current_persona_label = "异常降级（影子）"
            has_active_targets = False
            effective_fallback = "shadow"
            summary = (
                "灰度配置存在异常，已安全降级为影子模式并阻止全部正式 Soma 注入，请修复后重新保存。"
                if global_invalid
                else "当前账号灰度配置存在异常，已安全降级为影子模式并阻止正式 Soma 注入，请修复后重新保存。"
            )
        elif p.mode == "shadow":
            effective_fallback = "shadow"
            has_active_targets = bool(users or groups or personas)
            if persona_in_list:
                current_persona_mode = "active"
                current_persona_label = "正式"
            elif has_chat_targets:
                current_persona_mode = "per_session"
                current_persona_label = "按会话生效"
            else:
                current_persona_mode = "shadow"
                current_persona_label = "影子"
            if active_text:
                summary = f"全局为影子模式，当前账号按配置条目对 {active_text} 正式启用，其他会话为影子模式。"
            else:
                summary = "当前全部会话为影子模式。"
        elif account.get("scope_mode", "global") == "scoped":
            effective_fallback = fallback_mode
            fallback_label = "影子模式" if fallback_mode == "shadow" else "关闭状态"
            has_active_targets = bool(users or groups or personas)
            if persona_in_list:
                current_persona_mode = "active"
                current_persona_label = "正式"
            elif has_chat_targets:
                current_persona_mode = "per_session"
                current_persona_label = "按会话生效"
            else:
                current_persona_mode = fallback_mode
                current_persona_label = "影子" if fallback_mode == "shadow" else "关闭"
            if active_text:
                summary = f"当前仅对配置条目中的 {active_text} 正式启用，其他会话为{fallback_label}。"
            else:
                summary = f"当前所有会话为{fallback_label}。"
        else:
            effective_fallback = "active"
            has_active_targets = True
            current_persona_mode = "active"
            current_persona_label = "正式"
            summary = (
                "当前私聊会话全部正式启用，群聊状态已关闭。"
                if not p.group_state_enabled
                else "当前全部会话正式启用。"
            )

        quick_off_hint = (
            "当前存在正式启用对象，切换到关闭模式可停止全部 Soma 状态注入。"
            if has_active_targets else ""
        )
        return {
            "global_mode": p.mode,
            "account_scope_mode": account_scope_mode,
            "current_persona_mode": current_persona_mode,
            "current_persona_mode_label": current_persona_label,
            "active_private_count": users,
            "active_group_count": groups,
            "configured_group_count": configured_groups,
            "active_persona_count": personas,
            "has_active_targets": has_active_targets,
            "fallback_mode": effective_fallback,
            "group_state_enabled": p.group_state_enabled,
            "rollout_invalid": rollout_invalid,
            "rollout_global_invalid": global_invalid,
            "rollout_account_invalid": account_invalid,
            "rollout_error_reason": error_reason if rollout_invalid else "",
            "summary": summary,
            "quick_off_hint": quick_off_hint,
        }

    def effective_scope_summary(self, account_id):
        """Redacted Chinese summary for admin display; never exposes raw QQ numbers."""
        return self.effective_scope_info(account_id)["summary"]

    @_guard(lambda self, *a, **kw: self.get_rollout())
    def update_rollout(self, rollout, *, expected_revision=None):
        """Hot-apply scoped rollout. Changes invalidate affected in-flight generations."""
        check_revision(expected_revision, self.rollout_revision)
        old = self._rollout
        new = normalize_soma_rollout(rollout)
        if old == new:
            return new
        self._rollout = new
        self.rollout_revision += 1
        old_invalid = set(old.get("_invalid_accounts") or ())
        new_invalid = set(new.get("_invalid_accounts") or ())
        global_fault_changed = bool(old.get("_global_invalid")) != bool(new.get("_global_invalid"))
        accounts = (old.get("accounts", {}).keys() | new.get("accounts", {}).keys()
                    | old_invalid | new_invalid)
        now = self.clock.now()
        try:
            db = self._existing_db(write=True) if self._policy.mode != "off" else None
        except _ERRORS:
            db = None
        if db is None:
            with self._lock:
                self._history.clear()
                self._shadow_history.clear()
            return new
        try:
            with db.transaction() as tx:
                if global_fault_changed:
                    for state in db.list_personas():
                        accounts.add(state.account_id)
                for account_id in accounts:
                    before = old.get("accounts", {}).get(account_id, {})
                    after = new.get("accounts", {}).get(account_id, {})
                    fault_changed = (
                        global_fault_changed
                        or (account_id in old_invalid) != (account_id in new_invalid)
                    )
                    if not fault_changed and before == after:
                        continue
                    if (fault_changed
                            or before.get("scope_mode", "global") != after.get("scope_mode", "global")
                            or before.get("fallback_mode", "off") != after.get("fallback_mode", "off")):
                        SomaStore._bump_epoch(tx, account_id, "*", "*", "*", now)
                        continue
                    for key, scope_prefix in (
                        ("active_personas", "persona"), ("active_groups", "group"),
                        ("active_private_users", "private"),
                    ):
                        changed = set(before.get(key, ())) ^ set(after.get(key, ()))
                        for value in changed:
                            if scope_prefix == "persona":
                                SomaStore._bump_epoch(tx, account_id, value, "*", "*", now)
                            else:
                                db._bump_scope_generation_rows(
                                    tx, account_id, f"{scope_prefix}:{value}", now)
        except _ERRORS as exc:
            self._degrade(exc)
        with self._lock:
            self._history.clear()
            self._shadow_history.clear()
        return new

    @_guard(lambda self, *a, **kw: self._policy)
    def update_policy(self, patch, expected_revision=None):
        check_revision(expected_revision, self.policy_revision)
        old = self._policy
        new = replace(old, **validate_soma_policy_patch(patch))
        if old == new:
            return old
        # Settings remain effective even when simulation storage is degraded.
        self._policy = new
        self.policy_revision += 1
        self._history.clear()
        self._shadow_history.clear()
        mode_changed = old.mode != new.mode
        off_transition = (old.mode == "off") != (new.mode == "off")
        rhythm_changed = any(getattr(old, field) != getattr(new, field) for field in _RHYTHM_FIELDS)
        if (off_transition or rhythm_changed) and (old.mode != "off" or new.mode != "off"):
            db = self._existing_db(write=True) if new.mode == "off" else self._db()
            if db is not None:
                db.open()
                now = self.clock.now()
                with db.transaction():
                    for state in db.list_personas():
                        if off_transition and mode_changed:
                            state = db.bump_generation(state)
                        if new.mode != "off" and (rhythm_changed or (off_transition and old.mode == "off")):
                            if off_transition and old.mode == "off":
                                # Freeze physiology during disabled time. Avoid replaying months of missed ticks.
                                state = replace(state, body=replace(state.body, updated_at=now),
                                                mind=replace(state.mind, updated_at=now),
                                                last_advanced_at=now)
                            rhythm = self._roll_plan(state, now, new)
                            if rhythm != state.rhythm:
                                db.save_persona(replace(state, rhythm=rhythm, updated_at=now))
            if new.mode == "off":
                # Reopen read-only on demand while disabled so no write metadata is touched.
                with self._lock:
                    if self.store is not None:
                        try:
                            self.store.close()
                        except _ERRORS as exc:
                            self._degrade(exc)
                        self.store = None
        if self._failed:
            self._verify_recovery()
        return new

    def set_mode(self, mode, expected_revision=None):
        return self.update_policy({"mode": mode}, expected_revision)

    def _local(self, now, policy=None):
        return datetime.fromtimestamp(now, resolve_timezone((policy or self._policy).timezone))

    def _plan(self, key, now, policy=None, nonce=0, previous_sleep_minute=None, date_key=None):
        p = policy or self._policy
        return RhythmEngine(p).plan_for(
            *key, date_key or self._local(now, p).date().isoformat(), nonce=nonce,
            previous_sleep_minute=previous_sleep_minute)

    def _new(self, key, now):
        return PersonaState(*key, BodyState(updated_at=now), MindState(updated_at=now),
                            self._plan(key, now), last_advanced_at=now, updated_at=now)

    def _roll_plan(self, state, now, policy=None):
        """Advance the persisted rhythm plan across midnight without losing a regenerated bedtime."""
        p = policy or self._policy
        plan = state.rhythm
        local = self._local(now, p)
        today_key = local.date().isoformat()
        yesterday = (local.date() - timedelta(days=1)).isoformat()
        if plan.timezone != p.timezone:
            return self._plan(state.key, now, p, nonce=plan.nonce)
        if policy is not None and plan.date_key == today_key:
            return self._plan(state.key, now, p, nonce=plan.nonce,
                              previous_sleep_minute=plan.previous_sleep_minute)
        if plan.date_key != today_key:
            previous = plan.sleep_minute if plan.date_key == yesterday else None
            return self._plan(state.key, now, p, nonce=plan.nonce, previous_sleep_minute=previous)
        return plan

    def _advance(self, state, now, *, persist=False):
        p = self._policy
        wall_time = now
        now = max(now, state.last_advanced_at)
        elapsed = now-state.last_advanced_at
        rhythm = RhythmEngine(p)
        plan = self._roll_plan(state, wall_time)
        local = self._local(wall_time)
        activity = rhythm.current_activity(local, plan)
        body = BodyEngine(p).advance(state.body, elapsed, plan=plan, persona_key=state.key)
        body = replace(body, asleep=activity in ("睡眠", "午休"))
        mind = MindEngine(p).advance(state.mind, body, elapsed, activity=activity)
        updated = replace(state, body=body, mind=mind, rhythm=plan, updated_at=now, last_advanced_at=now)
        if persist and (state.revision == 0 or updated != state):
            old = rhythm.current_activity(self._local(state.last_advanced_at), state.rhythm)
            if not state.revision or activity != old or state.rhythm.date_key != plan.date_key:
                self.store.append_timeline(state.key, rhythm.life_event(now, activity))
            return self.store.save_persona(updated)
        return updated

    def _tick_persona(self, state, now, *, active):
        """Persist only meaningful changes or periodic active updates; dormant personas stay lazy."""
        p = self._policy
        rhythm = RhythmEngine(p)
        if not active:
            return 0
        old_activity = (
            rhythm.current_activity(self._local(state.last_advanced_at), state.rhythm)
            if state.last_advanced_at else ""
        )
        updated = self._advance(state, now, persist=False)
        new_local = self._local(now)
        new_activity = rhythm.current_activity(new_local, updated.rhythm)
        date_rolled = (
            state.rhythm.date_key != updated.rhythm.date_key
            or state.rhythm.timezone != updated.rhythm.timezone
        )
        transition = bool(state.revision) and new_activity != old_activity
        elapsed = max(now, state.last_advanced_at) - state.last_advanced_at
        if not (state.revision == 0 or date_rolled or transition or (active and elapsed >= 300)):
            return 0
        if updated == state:
            return 0
        if not state.revision or transition or date_rolled:
            self.store.append_timeline(state.key, rhythm.life_event(now, new_activity))
        self.store.save_persona(updated)
        return 1

    @_guard(0)
    def tick_once(self):
        if self._stopped or self._policy.mode == "off":
            return 0
        db = self._db()
        now = self.clock.now()
        mono = self.clock.monotonic()
        with db.transaction():
            states = db.list_personas()
            active = db.active_persona_keys(now, window_sec=3600)
            for state in states:
                self._tick_persona(state, now, active=state.key in active)
        if self._cleanup_at is None or mono-self._cleanup_at >= 3600:
            db.cleanup(now)
            self._cleanup_at = mono
        self._last_tick = now
        # Recovery is only allowed after full schema/health verification.
        self._verify_recovery()
        return len(states)

    def _enabled(self, scope):
        return not self._stopped and self.effective_mode(scope) != "off"

    @_guard((0, ""))
    def on_user_input(self, scope, *, stable_event_id, text, intent, directed_at_bot=True,
                      is_quoted=False, has_quote=False, is_forwarded=False, is_bot_text=False,
                      task_kind="chat", source_memory_id="", emotion_enabled=True):
        if not self._enabled(scope) or not scope.target_key or not stable_event_id:
            return 0, ""
        category = HeartEngine.classify(text, intent, directed_at_bot=directed_at_bot, is_quoted=is_quoted,
                                        has_quote=has_quote, is_forwarded=is_forwarded,
                                        is_bot_text=is_bot_text, task_kind=task_kind)
        if not category:
            return 0, ""
        db = self._db()
        now = self.clock.now()
        with db.transaction():
            state = db.get_persona(*scope.persona_key) or self._new(scope.persona_key, now)
            generation = db.generation(scope, state)
            if not db.record_event(scope, "input", stable_event_id, category, now, source_memory_id):
                existing = db.input_event(scope, stable_event_id)
                return generation, existing[0] if existing else ""
            self._advance(state, now, persist=True)
            if emotion_enabled:
                mood = db.get_chat(scope) or ChatMood()
                updated, (dv, da, dt) = MindEngine(self._policy).react_with_delta(mood, category, intent, now)
                db.save_chat(scope, updated)
                db.record_contribution(
                    scope, stable_event_id=stable_event_id, source_memory_id=source_memory_id,
                    dv=dv, da=da, dt=dt, created_at=now)
            return generation, category

    def _view(self, scope, now, state, health, *, mood=None, relation=None, timeline=(), generation=0):
        p = self._policy
        local = self._local(now)
        rhythm = RhythmEngine(p)
        tomorrow = rhythm.plan_for(
            *scope.persona_key, (local.date()+timedelta(days=1)).isoformat(),
            previous_sleep_minute=state.rhythm.sleep_minute, nonce=state.rhythm.nonce,
        )
        transition, upcoming = rhythm.next_transition(local, state.rhythm, tomorrow=tomorrow)
        activity = rhythm.current_activity(local, state.rhythm)
        mind = state.mind
        if mood:
            model = MindEngine(p)
            mood = model.decay_local(mood, now)
            mind = model.project(mind, mood, state.body)
        if relation:
            relation = HeartEngine.decay(relation, now)
        name = self._resolver(*scope.persona_key) if self._resolver else scope.persona_id
        mode = self.effective_mode(scope) if not self._stopped else "off"
        return SomaSnapshot(mode, health, scope, now, p.timezone,
                            state.body, mind, state.rhythm, activity, transition.timestamp(), upcoming,
                            relation, mood, timeline, state.revision, generation, label(str(name)))

    def _empty(self, scope, **kwargs):
        now = self.clock.now()
        return self._view(scope, now, self._new(scope.persona_key, now), self._status())

    @_guard(_empty)
    def snapshot(self, scope, *, advance=True):
        if not self._enabled(scope):
            return self._empty(scope)
        db = self._db()
        with db.read_transaction():
            now = self.clock.now()
            state = db.get_persona(*scope.persona_key) or self._new(scope.persona_key, now)
            if advance:
                state = self._advance(state, now)
            return self._view(scope, now, state, self._status(), mood=db.get_chat(scope),
                              relation=db.get_relation(*state.key, scope.target_key),
                              timeline=db.timeline(state.key), generation=db.generation(scope, state))

    @_guard(lambda self, scope: (self._empty(scope), (), 0))
    def admin_status(self, scope):
        """Inspect stored state, including while off, without advancing or creating a persona."""
        now = self.clock.now()
        db = self._existing_db()
        if db is None:
            return self._empty(scope), (), 0
        with db.read_transaction():
            saved = db.get_persona(*scope.persona_key)
            state = saved or self._new(scope.persona_key, now)
            plan = self._roll_plan(state, now)
            if plan != state.rhythm:
                state = replace(state, rhythm=plan)
            view = self._view(scope, now, state, self._status(db.resource_counts(scope.account_id)),
                              timeline=db.timeline(state.key),
                              generation=state.reset_generation)
            return view, db.list_persona_ids(scope.account_id), saved.updated_at if saved else 0

    @_guard((0, (), 0))
    def admin_relation_page(self, account_id, persona_id, **filters):
        db = self._existing_db()
        if not db:
            return 0, (), 0
        total, items, revision = db.relation_page(account_id, persona_id, **filters)
        now = self.clock.now()
        return total, tuple(HeartEngine.decay(item, now) for item in items), revision

    @_guard(SomaExpressionPlan(skip_reason="unavailable"))
    def build_expression(self, snapshot, *, intent, task_kind="chat", is_raw_mode=False,
                         emotion_enabled=True, available_voice_emotions=()):
        if not self._enabled(snapshot.scope) or self._failed:
            return SomaExpressionPlan(skip_reason="disabled")
        history = (self._shadow_history if snapshot.mode == "shadow" else self._history)
        return SomaExpressionBuilder(self._policy).build(
            snapshot, intent=intent, task_kind=task_kind, is_raw_mode=is_raw_mode,
            emotion_enabled=emotion_enabled, available_voice_emotions=available_voice_emotions,
            recent_history=history.get(snapshot.scope, ()))

    @_guard(False)
    def on_delivery_committed(self, scope, *, stable_event_id, expected_generation, delivered=True,
                              delivery_status="ok", intent="casual_chat", task_kind="chat",
                              expression_plan=None, emotion_enabled=True):
        if (not self._enabled(scope) or delivered is not True
                or delivery_status not in ("ok", "fallback_text", "partial")
                or task_kind != "chat" or intent in SKIP or not stable_event_id):
            return False
        number(expected_generation, 0, 2**63-1, integer=True)
        db = self._db()
        now = self.clock.now()
        key = scope.persona_key
        with db.transaction():
            state = db.get_persona(*key)
            if not state or expected_generation != db.generation(scope, state):
                return False
            event = db.input_event(scope, stable_event_id)
            if not event:
                return False
            category, memory_id = event
            recent = db.recent_deliveries(key, now)
            if not db.record_event(scope, "delivery", stable_event_id, category, now, memory_id):
                return False
            state = self._advance(state, now, persist=True)
            relation = db.get_relation(*key, scope.target_key) or RelationState(
                target_key=scope.target_key, chat_type=scope.chat_type)
            changed = HeartEngine(self._policy).apply(relation, category, now)
            # Distinct confirmed deliveries always advance interaction stats; cooldown and
            # daily cap (enforced inside HeartEngine.apply) only gate score increments.
            changed = replace(
                changed, interaction_count=relation.interaction_count + 1,
                last_interaction=max(relation.last_interaction, now),
                updated_at=max(changed.updated_at, now),
            )
            if changed != relation:
                db.save_relation(*key, replace(changed, reset_generation=state.reset_generation),
                                 expected_revision=relation.revision)
            body = BodyEngine(self._policy).interact(state.body, positive=category in POSITIVE,
                                                    group=scope.chat_type == "group", recent_count=recent)
            if body != state.body:
                db.save_persona(replace(state, body=body))
        plan = expression_plan or SomaExpressionPlan()
        mode = self.effective_mode(scope)
        if mode == "shadow":
            # Shadow commit touches ONLY shadow history, never active history.
            shadow = self._shadow_history.setdefault(scope, deque(maxlen=3))
            if plan.would_inject:
                candidate = replace(
                    plan, inject=True, guidance=plan.candidate_guidance,
                    expression_tendency=plan.would_expression_tendency,
                    body_summary=plan.would_body_summary,
                    relation_summary=plan.would_relation_summary,
                    voice_emotion_hint=plan.would_use_voice_hint,
                )
            else:
                candidate = None
            shadow.append(candidate)
            self._shadow_history.move_to_end(scope)
            if len(self._shadow_history) > 256:
                self._shadow_history.popitem(last=False)
        elif mode == "active":
            if plan.inject or scope in self._history:
                history = self._history.setdefault(scope, deque(maxlen=3))
                history.append(plan if plan.inject else None)
                self._history.move_to_end(scope)
                if len(self._history) > 256:
                    self._history.popitem(last=False)
        actual_injected = bool(plan.inject and plan.estimated_tokens > 0)
        actual_tokens = plan.estimated_tokens if actual_injected else 0
        self.record_decision(SomaDecisionRecord(
            now, *key, scope.chat_type, intent, plan.primary_emotion,
            plan.body_summary, plan.relation_summary, plan.expression_tendency,
            plan.voice_emotion_hint, actual_injected, actual_tokens,
            delivery_status, mode, plan.skip_reason,
            plan.would_inject, plan.would_use_voice_hint, plan.would_expression_tendency,
            plan.would_body_summary, plan.would_relation_summary, plan.estimated_candidate_tokens,
            actual_injected, actual_tokens, plan.factors,
        ))
        return True

    def record_decision(self, record):
        """Whitelist diagnostic vocabulary, hash identifiers before retention."""
        def safe(value, allowed):
            return value if isinstance(value, str) and value in allowed else ""
        r = record
        number(r.timestamp)
        number(r.estimated_tokens, 0, 100000, integer=True)
        number(r.estimated_candidate_tokens, 0, 100000, integer=True)
        number(r.actual_tokens, 0, 100000, integer=True)
        tendencies = ("clear", "caring", "gentle", "brief", "expressive", "warm", "restrained")
        voices = EMOTIONS + ("happy", "neutral", "calm", "caring", "gentle", "excited", "温柔")
        relations = frozenset(code for code, _, _ in RELATION_STAGES)
        def safe_factors(value):
            if not isinstance(value, str):
                return ""
            return ",".join(dict.fromkeys(
                tag for tag in value.split(",") if tag in EXPRESSION_FACTORS))
        clean = SomaDecisionRecord(
            r.timestamp, label(r.account_id), label(r.persona_id), safe(r.chat_type, ("private", "group")),
            safe(r.intent, CASUAL | SERIOUS | CARING | SKIP), safe(r.primary_emotion, EMOTIONS),
            safe(r.body_impact, ("sleepy", "hungry")), safe(r.relation_impact, relations),
            safe(r.expression_tendency, tendencies), safe(r.voice_hint, voices),
            r.injected is True, r.estimated_tokens,
            safe(r.delivery_result, ("ok", "failed", "uncertain", "cancelled", "fallback_text",
                                     "partial", "unavailable")),
            safe(r.mode, MODES),
            safe(r.skip_reason, ("filtered", "disabled", "repeated", "low_salience", "shadow",
                                 "unavailable")),
            r.would_inject is True, safe(r.would_use_voice_hint, voices),
            safe(r.would_expression_tendency, tendencies),
            safe(r.would_body_summary, ("sleepy", "hungry")),
            safe(r.would_relation_summary, relations), r.estimated_candidate_tokens,
            r.actual_injected is True, r.actual_tokens, safe_factors(r.factors),
        )
        with self._lock:
            self._decisions.append(clean)

    def get_recent_decisions(self, account_id, *, persona_id="", limit=50):
        number(limit, 0, 512, integer=True)
        with self._lock:
            return tuple(r for r in reversed(self._decisions) if r.account_id == label(account_id)
                         and (not persona_id or r.persona_id == label(persona_id)))[:limit]

    def _clear_expression_history(self, account_id=None, *, persona_id=None, chat_key=None, target_key=None):
        for store in (self._history, self._shadow_history):
            for scope in tuple(store):
                if account_id is not None and scope.account_id != account_id:
                    continue
                if persona_id is not None and scope.persona_id != persona_id:
                    continue
                if chat_key is not None and scope.scope_key != chat_key:
                    continue
                if target_key is not None and scope.target_key != target_key:
                    continue
                del store[scope]

    def _queue_invalidations(self, account_id, chat_key, ids, scope_clear):
        if ids:
            for value in ids:
                self._queue_pending(account_id, chat_key, value)
        elif scope_clear:
            self._queue_pending(account_id, chat_key, "")

    def invalidate_memory_events(self, account_id, *, chat_key="", memory_id=_UNSET, memory_ids=(),
                                 scope_clear=False):
        # Omitted memory_id keeps legacy chat/account clear behavior; an explicitly
        # supplied empty memory_id (legacy source_memory_id on single-message delete)
        # never clears a whole chat scope unless scope_clear=True is explicit.
        clear_scope = bool(scope_clear or (memory_id is _UNSET and not memory_ids))
        ids = []
        if memory_id is not _UNSET and memory_id:
            ids.append(str(memory_id))
        if memory_ids and not clear_scope:
            ids.extend(str(value) for value in memory_ids if value)
        ids = list(dict.fromkeys(ids))
        if clear_scope:
            ids.clear()
        if not ids and not clear_scope:
            return 0
        with self._lock:
            self._clear_expression_history(account_id, chat_key=chat_key or None)
            try:
                db = self._existing_db(write=True)
            except _ERRORS as exc:
                self._degrade(exc)
                self._queue_invalidations(account_id, chat_key, ids, clear_scope)
                return 0
            if db is None:
                self._queue_invalidations(account_id, chat_key, ids, clear_scope)
                return 0
            try:
                count = 0
                with db.transaction():
                    if clear_scope:
                        if chat_key:
                            count = db.invalidate_scope_events(account_id, chat_key)
                        else:
                            count = db.invalidate_account_events(account_id)
                    else:
                        for value in ids:
                            count += db.invalidate_events_by_memory(
                                account_id, value, chat_key=chat_key, now=self.clock.now())
                if self._failed:
                    self._verify_recovery()
                return count
            except _ERRORS as exc:
                self._degrade(exc)
                self._queue_invalidations(account_id, chat_key, ids, clear_scope)
                return 0

    def invalidate_memory_events_status(self, account_id, *, chat_key="", memory_id=_UNSET,
                                        memory_ids=(), scope_clear=False):
        """Return an explicit invalidation status so callers never assume success."""
        with self._lock:
            before = len(self._pending_invalidations)
            count = self.invalidate_memory_events(
                account_id, chat_key=chat_key, memory_id=memory_id,
                memory_ids=memory_ids, scope_clear=scope_clear,
            )
            queued = (len(self._pending_invalidations) > before
                      or bool(self._pending_invalidations) or bool(self._pending_flush))
            return {
                "ok": not queued and not self._failed,
                "invalidated": count,
                "queued": queued,
                "degraded": bool(self._failed),
                "code": self._health_code or "ok",
            }

    def pending_invalidations(self):
        with self._lock:
            return tuple(self._pending_invalidations)

    @_guard()
    def reset_persona_state(self, account_id, persona_id, *, expected_revision=None):
        db = self._existing_db(write=True) if self._policy.mode == "off" else self._db()
        if db is None:
            return None
        key = account_id, persona_id
        with db.transaction():
            new = self._new(key, self.clock.now())
            old = db.get_persona(*key) or new
            check_revision(expected_revision, old.revision)
            self._clear_expression_history(account_id, persona_id=persona_id)
            return db.bump_generation(replace(new, revision=old.revision,
                                              reset_generation=old.reset_generation), reset=True)

    @_guard(0)
    def reset_relation(self, account_id, persona_id, target_key, *, expected_revision=None):
        if not target_key:
            raise ValueError("Missing target")
        db = self._existing_db(write=True) if self._policy.mode == "off" else self._db()
        if db is None:
            return 0
        count = db.clear_relations(account_id, persona_id, target_key=target_key,
                                   expected_revision=expected_revision)
        self._clear_expression_history(account_id, persona_id=persona_id, target_key=target_key)
        return count

    @_guard(0)
    def clear_relations(self, account_id, persona_id, *, chat_type=None, expected_revision=None,
                        scope_revision=False):
        if chat_type not in (None, "private", "group"):
            raise ValueError("Invalid chat type")
        db = self._existing_db(write=True) if self._policy.mode == "off" else self._db()
        if db is None:
            return 0
        count = db.clear_relations(account_id, persona_id, chat_type=chat_type,
                                   expected_revision=expected_revision, scope_revision=scope_revision)
        if chat_type == "private":
            self._clear_expression_history(account_id, persona_id=persona_id)
        elif chat_type == "group":
            self._clear_expression_history(account_id, persona_id=persona_id)
        elif chat_type is None:
            self._clear_expression_history(account_id, persona_id=persona_id)
        return count

    @_guard()
    def regenerate_today_rhythm(self, account_id, persona_id, *, expected_revision=None):
        db = self._existing_db(write=True) if self._policy.mode == "off" else self._db()
        if db is None:
            return None
        key = account_id, persona_id
        with db.transaction():
            now = self.clock.now()
            state = db.get_persona(*key) or self._new(key, now)
            check_revision(expected_revision, state.revision)
            today = self._local(now).date()
            if state.rhythm.date_key == today.isoformat():
                previous = state.rhythm.previous_sleep_minute
            elif state.rhythm.date_key == (today - timedelta(days=1)).isoformat():
                previous = state.rhythm.sleep_minute
            else:
                previous = None
            plan = self._plan(key, now, nonce=min(state.rhythm.nonce + 1, 2**63 - 1),
                              previous_sleep_minute=previous)
            return db.save_persona(replace(state, rhythm=plan, updated_at=now))

    @_guard(0)
    def release_pending_turn(self, scope, stable_event_id):
        """Release a pending input event for a turn that never committed."""
        if not scope.target_key or not stable_event_id:
            return 0
        db = self._existing_db(write=True)
        if db is None:
            return 0
        return db.release_input_event(scope, stable_event_id)

    @_guard(())
    def list_relations(self, account_id, persona_id, *, chat_type="", search="", page=1, page_size=20):
        db = self._existing_db()
        if db is None:
            return ()
        items = db.list_relations(account_id, persona_id, chat_type=chat_type,
                                  search=search, page=page, page_size=page_size)
        now = self.clock.now()
        return tuple(HeartEngine.decay(item, now) for item in items)

    @_guard(())
    def list_personas(self, account_id):
        db = self._existing_db()
        return db.list_personas(account_id) if db else ()

    def generation_token(self, scope):
        """Composite 4-level generation token; any ancestor reset invalidates it."""
        with self._lock:
            try:
                db = self._existing_db()
                if db is None:
                    return 0
                with db.read_transaction():
                    state = db.get_persona(*scope.persona_key)
                    return db.generation(scope, state)
            except _ERRORS as exc:
                self._degrade(exc)
                raise SomaStorageError("Soma storage unavailable") from None

    def verify_health(self):
        """Re-verify the complete Soma schema; the only path back to ``ok``."""
        with self._lock:
            if self._stopped:
                return False
            if self._corrupt and not self._try_reopen():
                return False
            return self._verify_recovery()

    def _status(self, counts=None):
        if self._stopped:
            status = code = "stopped"
        elif self._corrupt:
            status = code = "corrupt"
        elif self._failed:
            status = self._health_code or "degraded"
            code = status
        elif self._policy.mode == "off":
            status = code = "disabled"
        elif self.store is None and self._path is not None:
            path = Path(self._path)
            if path.is_dir():
                path /= "soma.db"
            status = code = "disabled" if self._policy.mode == "off" else "uninitialized"
        else:
            status = code = "ok"
        db_ok = not self._corrupt and not self._failed
        last_error = "" if status in ("ok", "disabled", "stopped", "uninitialized") else code
        values = tuple(counts) if counts is not None else ()
        if len(values) == 3:
            values = (*values, 0, 0, 0)
        values = values[:6] + (0,) * max(0, 6 - len(values))
        persona, relation, pending, chat_states, events, pending_inv = values[:6]
        return SomaHealth(
            status=status, mode=self._policy.mode, db_ok=db_ok,
            corrupt_detected=self._corrupt, last_error=last_error,
            persona_count=persona, relation_count=relation, pending_events=pending,
            last_tick_at=self._last_tick, code=code, chat_state_count=chat_states,
            event_count=events, pending_invalidations=pending_inv,
        )

    @_guard(_status)
    def health(self):
        if self._stopped or self.store is None:
            if not self._stopped and self._corrupt:
                self._try_reopen()
            return self._status()
        if self._corrupt and not self._try_reopen():
            return self._status()
        return self._status(self.store.resource_counts())

    @_guard(_status)
    def admin_health(self, account_id=None):
        db = self._existing_db()
        return self._status(db.resource_counts(account_id) if db and account_id else None)
