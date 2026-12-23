"""Authenticated, bounded dashboard operations. Only registry jobs can be controlled."""
from __future__ import annotations

import asyncio
import shutil
import sqlite3

from aiohttp import web

from ._backup_manager import _NAME
from ._config_history import (
    CONFIG_EFFECT_SCOPE, ConfigHistoryStore, ConfigRevisionConflictError, _contains_mask, _secret_values,
    compute_config_diff, sanitize_config_snapshot, validate_cross_field_config,
)
from ._llm_runtime import _PURPOSES
from ._runtime_ops import RuntimeOpsMonitor, _SEVERITY
from ._scheduler import TaskScope
from ._trace import RequestTracer, ERROR_TYPES
from .settings import validate_llm_model

_HOURS = {"24h": 24, "7d": 168, "30d": 720}


def _error(message, status=400):
    return web.json_response({"error": message}, status=status)


def _expected(body, *, required=False):
    if not required and "expected_revision" not in body:
        return None
    value = body.pop("expected_revision", None)
    if type(value) is not int or value < 0:
        raise web.HTTPBadRequest(text='{"error":"版本号无效"}', content_type="application/json")
    return value


class OpsHandlers:
    def _init_ops(self, monitor, tracer, manager, history):
        self._ops_monitor = monitor or RuntimeOpsMonitor()
        self._tracer = tracer or RequestTracer()
        self._backup_manager = manager
        self._config_history = history or ConfigHistoryStore(
            self._settings.path.with_name("config_history.json")
        )
        self._backup_lock = asyncio.Lock()
        self._protected = frozenset(_secret_values(self._config))

    def _register_ops(self, app):
        for path in ("ops/overview", "ops/trends", "ops/diagnostics", "ops/backups",
                     "config/history", "config/diff"):
            app.router.add_get("/api/" + path, self._handle_ops)
        for path in ("ops/tasks/toggle", "ops/backups/action", "config/rollback"):
            app.router.add_post("/api/" + path, self._handle_ops)

    async def _handle_ops(self, request):
        if (error := self._check_auth(request)) is not None:
            return error
        path = request.path
        try:
            if request.method == "POST":
                body = await self._read_json_object(request, max_bytes=2048)
                if path == "/api/ops/tasks/toggle":
                    return await self._toggle_task(body)
                if path == "/api/config/rollback":
                    return await self._rollback(body)
                if self._backup_lock.locked():
                    return _error("维护任务执行中。", 409)
                async with self._backup_lock:
                    result = await asyncio.to_thread(self._backup_action, body)
            elif path == "/api/ops/overview":
                result = await self._overview()
            elif path == "/api/ops/trends":
                result = await self._trends(request.query)
            elif path == "/api/ops/diagnostics":
                result = dict(errors=self._ops_monitor.diagnostics_snapshot(),
                              traces=self._tracer.recent_traces())
            elif path == "/api/ops/backups":
                result = await asyncio.to_thread(self._backups)
            elif path == "/api/config/history":
                result = await asyncio.to_thread(self._history)
            else:
                changes = await asyncio.to_thread(
                    self._diff, int(request.query["from"]), int(request.query["to"])
                )
                result = dict(changes=changes)
            if path == "/api/config/history":
                result = sanitize_config_snapshot(result, protected=self._protected)
            return web.json_response(result)
        except (ValueError, KeyError, OverflowError):
            return _error("参数、文件或配置版本无效。")
        except (OSError, sqlite3.Error):
            return _error("存储暂不可用，请检查服务状态。", 503)

    async def _toggle_task(self, body):
        registry = self._ops_monitor.tasks
        name, action = body.get("name"), body.get("action")
        # Registration with controllable=True is the operator's explicit allowlist.
        if (set(body) != {"name", "action"} or not isinstance(name, str)
                or not registry.snapshot().get(name, {}).get("controllable")
                or action not in ("pause", "resume")):
            return _error("任务或操作不允许。")
        changed = await registry.pause(name) if action == "pause" else registry.resume(name)
        return web.json_response({"ok": True}) if changed else _error("任务状态已变化。", 409)

    def _audit(self):
        manager = self._backup_manager
        if not manager:
            return {}
        reports = manager.audit_databases()
        return {k: reports[p.name] for k, p in manager.sources.items() if k in manager.tables}

    def _resources(self, account):
        audit = self._audit()
        memory = getattr(self._worker, "memory", None)
        count = sum(row["messages"] for row in memory.summary(account)) if account and memory else 0
        long_memory = getattr(self._worker, "long_memory", None)
        if account and long_memory:
            count += long_memory.dashboard_overview(account)["total_facts"]
        store = getattr(self._scheduler, "store", None)
        tasks = 0
        if account and store:
            tasks = store.count_tasks(scope=TaskScope(account_id=account, chat_type="private",
                                                       target_id=account, creator_id=account, is_admin=True))
        directory = self._settings.path.parent
        disk = shutil.disk_usage(directory).free if directory.exists() else None
        return dict(sqlite=audit, memory_count=count, scheduled_tasks=tasks, disk_free_bytes=disk,
                    sqlite_bytes=sum(r["size_bytes"] for r in audit.values()))

    def _usage(self, hours, account):
        ledger = getattr(self._llm_runtime, "ledger", None)
        return ledger.ops_usage(hours, account) if ledger else ({}, [])

    async def _overview(self):
        account = self._active_account()
        snapshot = self._ops_monitor.overview_snapshot()
        resources = await asyncio.to_thread(self._resources, account)
        media = await self._voice_media_status()
        usage, _ = await asyncio.to_thread(self._usage, None, account)
        metrics = await self._llm_overview(account)
        if account != self._active_account():
            raise web.HTTPConflict()
        llm = {k: v for k, v in metrics.items() if type(v) in (int, float)}
        llm.update(today=usage, limits=self._settings.get_llm_policy().get("limits", {}).get("global", {}))
        stats = self._proactive.stats_snapshot() if self._proactive else {}
        outcomes = {"sent", "allowed", "degraded", "failed", "unknown", "llm_budget"}
        proactive = dict(paused=self._settings.get_proactive_policy()["paused"], sent=stats.get("sent", 0),
                         blocked={k: v for k, v in stats.items() if k not in outcomes})
        components = snapshot["components"]
        if not account and components["onebot"]["status"] == "healthy":
            components["onebot"]["status"] = "warning"
        if any(r["status"] not in ("ok", "missing") for r in resources["sqlite"].values()):
            components["sqlite"]["status"] = "fault"
        status = max([snapshot["status"], *(c["status"] for c in components.values())], key=_SEVERITY.index)
        tasks = [dict(name=k, status=v["status"], controllable=v["controllable"],
                      paused=v["status"] == "paused", restarts=v["retries"])
                 for k, v in snapshot["tasks"].items()]
        return dict(online=bool(account), uptime_sec=snapshot["uptime_sec"], status=status,
                    components=components, tasks=tasks, today=self._tracer.today_snapshot(),
                    llm=llm, proactive=proactive, tts=media["tts"], temp_files=media["temp_files"], **resources)

    async def _trends(self, query):
        key = query.get("range", "24h")
        hours = _HOURS[key]
        trend = self._tracer.trend_snapshot(
            key, service=query.get("service") or None, error_type=query.get("error_type") or None,
            page=int(query.get("page", 1)), page_size=int(query.get("page_size", 24)),
        )
        account = self._active_account()
        _, rows = await asyncio.to_thread(self._usage, hours, account)
        if account != self._active_account():
            raise web.HTTPConflict()
        models, scenes = {}, {}
        for model, scene, calls, tokens in rows:
            try:
                validate_llm_model(model)
                if sanitize_config_snapshot(model, protected=self._protected) != model:
                    model = "unknown"
            except ValueError:
                model = "unknown"
            if scene not in _PURPOSES and scene != "archived":
                scene = "unknown"
            for mapping, label in ((models, model), (scenes, scene)):
                item = mapping.setdefault(label, dict(calls=0, tokens=0))
                item["calls"] += calls
                item["tokens"] += tokens
        summary = self._tracer.summary_snapshot(hours)
        return dict(**trend, service_availability=summary["service_availability"],
                    error_types=ERROR_TYPES, by_model=models, by_scene=scenes)

    def _managed_files(self):
        manager = self._backup_manager
        if not manager or not manager.backup_dir.is_dir():
            return
        if manager.backup_dir.resolve() != manager.backup_dir:
            raise ValueError
        for path in manager.backup_dir.iterdir():
            match = _NAME.fullmatch(path.name)
            if (match and match[2] in manager.sources and not path.is_symlink()
                    and path.is_file() and path.resolve().parent == manager.backup_dir):
                yield path

    def _backups(self):
        files = []
        for path in self._managed_files():
            stat = path.stat()
            files.append(dict(name=path.name, size_bytes=stat.st_size, modified_at=stat.st_mtime,
                              verified=self._backup_manager.verify_backup(path)))
        audit = self._audit()
        return dict(backups=sorted(files, key=lambda f: -f["modified_at"]), sqlite=audit,
                    wal_bytes=sum(r["wal_bytes"] for r in audit.values()))

    def _backup_action(self, body):
        manager = self._backup_manager
        if body == {"action": "cleanup_temp"} and self._temp_media:
            return dict(ok=True, removed=self._temp_media.cleanup_expired_files())
        if manager and body == {"action": "backup"}:
            created = [manager.create_backup(name).name for name, path in manager.sources.items()
                       if path.is_file()]
            if not created:
                raise ValueError
            manager.prune_backups()
            return dict(ok=True, created=created)
        if body.get("action") == "drill" and set(body) == {"action", "filename"}:
            for path in self._managed_files():
                if path.name == body["filename"]:
                    result = manager.run_restore_drill(path)
                    if result["ok"]:
                        return dict(ok=True)
                    break
        raise ValueError

    def _diff(self, start, end):
        # Redact values before computing field paths. The output "path" is a
        # dotted settings key, not a filesystem path.
        snapshots = [self._config_history.get_revision(rev)["after"] for rev in (start, end)]
        return compute_config_diff(*sanitize_config_snapshot(snapshots, protected=self._protected))

    def _history(self):
        history = self._config_history
        rows = history.list_history(limit=history.max_entries)
        snapshot = self._settings.export_sanitized_snapshot()
        validation = validate_cross_field_config(snapshot, self._config)
        validation["restart_fields"] = sorted(k for k, v in CONFIG_EFFECT_SCOPE.items()
                                              if v == "restart_required")
        return dict(current_revision=rows[0]["revision"] if rows else 0, validation=validation,
                    history=[{key: row[key] for key in ("revision", "timestamp", "section", "summary")}
                             for row in rows])

    async def _save_config(self, section, expected, operation, *args, **kwargs):
        try:
            return await asyncio.to_thread(
                self._settings.versioned_change, self._config_history, section, expected,
                lambda: operation(*args, **kwargs), protected=self._protected,
            )
        except ConfigRevisionConflictError:
            raise web.HTTPConflict(text='{"error":"配置版本已变化，请刷新后重试。"}',
                                   content_type="application/json") from None

    async def _rollback(self, body):
        expected = _expected(body, required=True)
        target = body.get("target_revision")
        if set(body) != {"target_revision", "confirm"} or body["confirm"] is not True or type(target) is not int:
            raise ValueError

        def restore():
            snapshot = self._config_history.get_revision(target)["after"]
            if not snapshot or _contains_mask(snapshot):
                raise ValueError
            self._settings.apply_rollback_snapshot(snapshot, runtime_config=self._config)

        await self._save_config("rollback", expected, restore)
        self._refresh_proactive()
        if self._config.agy_enabled and hasattr(self._worker, "reset_agy_circuit"):
            self._worker.reset_agy_circuit()
        if self._backup_manager:
            self._backup_manager.policy = self._settings.get_backup_policy()
        return web.json_response(dict(ok=True, current_revision=expected + 1))

    def _refresh_proactive(self):
        if self._proactive is not None:
            self._proactive.update_policy(self._settings.get_proactive_policy(), replace=True)

