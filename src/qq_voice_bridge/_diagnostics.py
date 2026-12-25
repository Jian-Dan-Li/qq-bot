"""On-demand checks for the authenticated admin dashboard."""

import asyncio
import os
import re
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import httpx

from ._health_stats import safe_error_message
from ._llm_router import ModelRouter
from ._media_temp import validate_temp_policy
from ._voice_policy import validate_voice_policy, voice_policy_defaults
from .agy_client import probe_agy_health
from .config import (
    DEFAULT_AGY_MODEL,
    BridgeConfig,
    validate_memory_backup_policy,
    validate_onebot_ws_url,
)
from .llm_client import CloudLLMClient
from .settings import validate_agy_model, validate_llm_model
from .tts_client import GPTSoVITSClient

_STORAGE_TIMEOUT_SECONDS = 10
_local_checks: dict[tuple, asyncio.Task] = {}


async def _local_check(check, *args):
    key = (asyncio.get_running_loop(), check)
    if key in _local_checks:
        return {"status": "skipped", "reason": "check_in_progress"}
    task = asyncio.create_task(asyncio.to_thread(check, *args))
    _local_checks[key] = task

    def release(done):
        _local_checks.pop(key, None)
        if not done.cancelled():
            done.exception()

    task.add_done_callback(release)
    # The request deadline must not release the slot while the thread still runs.
    return await asyncio.shield(task)


async def _timed(check, timeout):
    start = monotonic()
    try:
        async with asyncio.timeout(timeout):
            details = await check()
        result = {"status": "ok", **details}
    except (TimeoutError, httpx.TimeoutException):
        result = {"status": "error", "error": safe_error_message("timeout")}
    except Exception as exc:
        result = {"status": "error", "error": safe_error_message(str(exc))}
    result["latency_ms"] = round((monotonic() - start) * 1000)
    return result


async def _model(config, model, enabled):
    if not enabled:
        return {"status": "skipped"}
    if not model or not (config.active_llm_api_key() or "").strip():
        return {"status": "unconfigured"}

    timeout = min(config.llm_timeout_sec, 10)
    async def check():
        probe_config = replace(config, llm_model=model, llm_fallback_model="", llm_timeout_sec=timeout)
        client = CloudLLMClient(probe_config)
        try:
            reply = await client._dispatch_with_model(model, "Reply OK.", [], "OK")
            if not reply.strip():
                raise ValueError("empty model reply")
            return {}
        finally:
            await client.close()
    return await _timed(check, timeout)


async def _tts(config, enabled):
    if not enabled:
        return {"status": "skipped"}
    if not config.tts_url:
        return {"status": "unconfigured"}
    timeout = min(config.tts_timeout_sec, 10)
    tts = GPTSoVITSClient(config)

    async def check():
        url = urlsplit(config.tts_url)
        origin = url._replace(path="/", query="", fragment="").geturl()
        client = await tts._client()
        try:
            response = await client.head(origin)
        finally:
            await tts.close()
        status = response.status_code
        # The probe targets the service root. A method rejection still confirms reachability.
        healthy = response.is_success or status == 405
        return {"status": "ok" if healthy else "error", "http_status": status, "status_code": status}

    result, counts = await asyncio.gather(
        _timed(check, timeout), _timed(lambda: _local_check(_emotion_count, tts), timeout),
    )
    result["available_emotions"] = counts.get("available_emotions")
    return result


def _emotion_count(tts):
    return {"available_emotions": len(tts.available_emotions())}


def _storage(config):
    paths = {
        "settings": config.settings_file.parent, "memory": config.memory_file.parent,
        "outbox": config.outbox_dir, "stickers": config.stickers_dir,
    }
    directories = {}
    for name, path in paths.items():
        exists = path.is_dir()
        readable = exists and os.access(path, os.R_OK)
        writable = exists and os.access(path, os.W_OK)
        directories[name] = {
            "status": "ok" if readable and writable else "error",
            "readable": readable, "writable": writable,
        }
    healthy = all(item["status"] == "ok" for item in directories.values())
    return {"status": "ok" if healthy else "error", "directories": directories}


async def _agy(config, enabled):
    if not enabled:
        return {"status": "skipped"}
    return await probe_agy_health(config)


async def run_diagnostics(
    config: BridgeConfig, onebot: dict, *, include_llm: bool, include_tts: bool, demo_mode: bool = False,
) -> dict:
    primary, fallback, agy, tts, storage = await asyncio.gather(
        _model(config, config.llm_model, include_llm and not demo_mode),
        _model(config, config.llm_fallback_model, include_llm and not demo_mode),
        _agy(config, include_llm and not demo_mode),
        _tts(config, include_tts and not demo_mode),
        _timed(lambda: _local_check(_storage, config), _STORAGE_TIMEOUT_SECONDS),
    )
    if demo_mode:
        for probe in (primary, fallback, agy, tts):
            probe["reason"] = "demo_mode"
    return dict(onebot=onebot, primary=primary, fallback=fallback, agy=agy, tts=tts, storage=storage)



def _item(key: str, title: str, errors: list[str], warnings: list[str], *details: str) -> dict[str, Any]:
    status = "error" if errors else "warning" if warnings else "ok"
    summary = {"error": "配置存在错误", "warning": "配置需要关注", "ok": "检查通过"}[status]
    return dict(key=key, title=title, status=status, summary=summary,
                details=[*errors, *warnings, *details])


def _setting(settings, method, default, *args):
    getter = getattr(settings, method, None)
    return getter(*args) if callable(getter) else default


def _value(source, name, default=None):
    return source.get(name, default) if isinstance(source, Mapping) else getattr(source, name, default)


def _required_config(config):
    errors = []
    if not config.admin_token.strip():
        errors.append("管理令牌未配置。")
    if config.admin_host.strip().lower() not in {"127.0.0.1", "localhost", "::1"}:
        errors.append("管理台必须绑定回环地址。")
    try:
        validate_onebot_ws_url(config.onebot_ws_url, config.onebot_token)
        if any(char.isspace() or ord(char) < 32 for char in config.onebot_ws_url):
            raise ValueError
    except ValueError:
        errors.append("OneBot WebSocket 地址或凭据传输配置无效。")
    private, group = len(config.allowed_private_qq), len(config.allowed_group_ids)
    if not (private or group):
        errors.append("至少配置一个私聊或群白名单条目。")
    return errors, [], [f"私聊白名单 {private} 项，群白名单 {group} 项。"]


def _llm_providers(config, settings):
    errors, warnings = [], []
    try:
        if not config.active_llm_api_key().strip():
            errors.append("当前云模型供应商缺少 API Key。")
    except ValueError:
        errors.append("云模型供应商无效。")
    try:
        validate_llm_model(config.llm_model)
        for model in (config.llm_fallback_model, config.llm_light_model, config.llm_strong_model):
            if model:
                validate_llm_model(model)
    except ValueError:
        errors.append("云主模型或备选模型标识无效。")
    if config.llm_fallback_model.strip() and config.llm_model.strip() == config.llm_fallback_model.strip():
        warnings.append("云主模型与后备模型重复。")

    agy_model = _setting(settings, "get_agy_model", config.agy_model, config.agy_model)
    if config.agy_enabled:
        try:
            validate_agy_model(agy_model)
            if not agy_model.strip():
                raise ValueError
            for model in (config.agy_light_model, config.agy_strong_model):
                if model:
                    validate_agy_model(model)
        except ValueError:
            errors.append("AGY 主模型或备选模型标识无效。")
    elif (config.agy_light_model or config.agy_strong_model or agy_model != DEFAULT_AGY_MODEL or
          any(policy.get("llm_route") == "agy"
              for policy in _setting(settings, "get_group_policies", {}).values())):
        warnings.append("配置了 AGY 备用模型或群路由，但 AGY 已关闭。")
    return errors, warnings, ["AGY 已启用。" if config.agy_enabled else "AGY 已关闭。"]


def _paid_models(config, settings):
    policy = _setting(settings, "get_llm_policy", {})
    # Use the same cost classification and whitelist rules as message routing.
    router_settings = settings if callable(getattr(settings, "get_agy_model", None)) else None
    models = ModelRouter(config, router_settings).candidate_inventory(policy)
    paid = [model for model in models if model["cost_class"] == "paid"]
    implicit = sum(model["authorized"] and not model["explicitly_authorized"] for model in paid)
    blocked = sum(not model["authorized"] for model in paid)
    unknown = sum(model["cost_class"] == "unknown" and not model["authorized"] for model in models)
    approved = config.llm_paid_models_allowed | frozenset(policy.get("authorized_paid_models", ()))
    warnings = []
    if blocked or unknown:
        warnings.append(f"{blocked} 个付费备选及 {unknown} 个成本未知的备选缺少授权，将被路由跳过。")
    if implicit:
        warnings.append(f"{implicit} 个付费主模型按默认模型规则授权，未列入显式许可名单。")
    details = [f"已标记付费模型 {len(paid)} 个，显式许可名单 {len(approved)} 项。",
               "智能路由已启用。" if policy.get("smart_routing_enabled", config.llm_smart_routing_enabled)
               else "智能路由已关闭。"]
    return [], warnings, details


def _component_path(component, default=None):
    for name in ("db_path", "path", "_path"):
        value = _value(component, name)
        if isinstance(value, (str, Path)) and value:
            return Path(value)
    return default


def _scheduler_path(scheduler):
    path = _component_path(scheduler)
    if path is not None:
        return path
    store = _value(scheduler, "store", scheduler)
    db = _value(store, "_db")
    if isinstance(db, sqlite3.Connection):
        with store._lock:
            return next((Path(path) for _, name, path in db.execute("PRAGMA database_list")
                         if name == "main" and path), None)
    return _component_path(store)


def _directory_ready(path: Path) -> bool:
    return path.is_dir() and os.access(path, os.R_OK | os.W_OK | os.X_OK)


def _sqlite_status(path: Path, *, tables: tuple[str, ...] = ()) -> str:
    if not path.exists():
        return "missing"
    if not path.is_file() or not os.access(path, os.R_OK):
        return "error"
    try:
        path = path.resolve()
        sidecar = any(
            path.with_name(path.name + suffix).exists()
            and path.with_name(path.name + suffix).stat().st_size
            for suffix in ("-wal", "-journal")
        )
        # Always run quick_check. A live WAL must be read through a non-immutable
        # read-only connection so committed frames remain visible.
        uris = [path.as_uri() + ("?mode=ro" if sidecar else "?mode=ro&immutable=1")]
        if sidecar:
            uris.append(path.as_uri() + "?mode=ro&immutable=1")
        last_error = None
        for uri in uris:
            try:
                with closing(sqlite3.connect(uri, uri=True)) as db:
                    if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                        return "error"
                    names = {row[0] for row in db.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'")}
                    return "ok" if set(tables) <= names else "error"
            except sqlite3.Error as exc:
                last_error = exc
                continue
        return "error" if last_error is not None else "error"
    except (OSError, sqlite3.Error):
        return "error"


def _storage_and_dbs(config, long_memory, scheduler, llm_runtime, temp_media):
    scheduler_path = _scheduler_path(scheduler)
    memory_path = _component_path(long_memory, config.long_memory_file)
    paths = {
        "settings": config.settings_file.parent, "memory": config.memory_file.parent,
        "long_memory": memory_path.parent, "llm_budget": config.llm_budget_file.parent,
        "outbox": Path(_value(temp_media, "outbox_dir", config.outbox_dir)), "stickers": config.stickers_dir,
    }
    if scheduler_path is not None:
        paths["scheduler"] = scheduler_path.parent
    errors, warnings, details = [], [], []
    optional = {"stickers"} if not config.sticker_enabled else set()
    if not config.long_memory_enabled and long_memory is None:
        optional.add("long_memory")
    for label, directory in paths.items():
        if _directory_ready(directory):
            details.append(f"{label} 目录可读写。")
        elif label not in optional:
            errors.append(f"{label} 目录不存在或缺少读写权限。")
    for label, path in (("settings", config.settings_file), ("memory", config.memory_file)):
        if path.exists() and (not path.is_file() or not os.access(path, os.R_OK | os.W_OK)):
            errors.append(f"{label} 文件不可读写。")

    databases = {"long_memory": (memory_path, ("facts",)),
                 "llm_budget": (config.llm_budget_file, ("attempts",))}
    for label, (path, tables) in databases.items():
        ledger = _value(llm_runtime, "ledger") if label == "llm_budget" else None
        db = _value(ledger, "_db")
        if isinstance(db, sqlite3.Connection):
            with ledger._lock:
                status = "ok" if [row[0] for row in db.execute("PRAGMA quick_check")] == ["ok"] else "error"
        else:
            status = _sqlite_status(path, tables=tables)
        if status == "error":
            errors.append(f"{label} 数据库不可读取或完整性检查失败。")
        elif status == "active":
            warnings.append(f"{label} 数据库存在活动日志，暂缓完整性检查。")
        elif status == "missing" and label not in optional:
            warnings.append(f"{label} 数据库尚未建立。")
        elif status == "ok":
            if os.access(path, os.W_OK):
                details.append(f"{label} 数据库通过只读完整性检查。")
            else:
                errors.append(f"{label} 数据库缺少写权限。")
    return errors, warnings, details


def _scheduler_config(scheduler, checked_at):
    if scheduler is None:
        return [], [], ["调度器未接入。"]
    store = _value(scheduler, "store", scheduler)
    db = _value(store, "_db")
    path = _scheduler_path(scheduler)
    counts = [_value(scheduler, name) for name in ("invalid_count", "overdue_count")]
    if isinstance(db, sqlite3.Connection):
        with store._lock:
            status = "ok" if [row[0] for row in db.execute("PRAGMA quick_check")] == ["ok"] else "error"
            if status == "ok":
                counts = _scheduler_counts(db, checked_at.timestamp())
    elif path is None:
        return [], ["调度器未提供任务库位置。"], []
    else:
        status = _sqlite_status(path, tables=("scheduled_tasks", "task_executions"))
        if status == "ok":
            with closing(sqlite3.connect(
                path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True,
            )) as db:
                counts = _scheduler_counts(db, checked_at.timestamp())
    if status in {"missing", "error"}:
        return ["定时任务库不存在或无法通过完整性检查。"], [], []
    warnings = ["定时任务库存在活动日志，暂缓完整性检查。"] if status == "active" else []
    if all(count is None for count in counts):
        return [], [*warnings, "调度器未提供异常或过期积压统计。"], []
    if any(type(count) is not int or count < 0 for count in counts):
        return ["调度器积压统计无效。"], warnings, []
    invalid, overdue = counts
    if invalid or overdue:
        warnings.append("定时任务存在异常或过期积压。")
    return [], warnings, [f"异常任务 {invalid} 项，过期积压 {overdue} 项。"]


def _scheduler_counts(db, now):
    invalid = db.execute(
        """SELECT COUNT(*) FROM scheduled_tasks
           WHERE last_status IN ('failed', 'unknown')
              OR (status='active' AND next_run_at IS NULL)"""
    ).fetchone()[0]
    overdue = db.execute(
        """SELECT COUNT(*) FROM scheduled_tasks WHERE status='active' AND next_run_at<?
           AND claim_token IS NULL AND (missed_policy='skip' OR next_run_at+max_catchup_sec<?)""",
        (now, now),
    ).fetchone()[0]
    return invalid, overdue


_HH_MM = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")
from ._scheduler import resolve_timezone as _resolve_timezone

_UTC_OFFSET = re.compile(r"(?:UTC)?[+-](?:[01][0-9]|2[0-3]):[0-5][0-9]")


def _timezone_and_quiet_hours(settings, scheduler, proactive):
    errors, details = [], []
    zones = [_value(source, "timezone") for source in (scheduler, proactive, settings)]
    for zone in (value for value in zones if value is not None):
        try:
            _resolve_timezone(zone)
        except (ValueError, TypeError, KeyError):
            errors.append("时区无法解析（未知时区或当前系统缺少 tzdata 数据）。")
    if all(zone is None for zone in zones):
        details.append("未指定时区，定时日报使用系统本地时间。")
    for source in (proactive, settings):
        start, end = (_value(source, key) for key in ("quiet_start", "quiet_end"))
        enabled = _value(source, "quiet_hours_enabled", True)
        if start is None and end is None:
            continue
        if type(enabled) is not bool or not all(
            isinstance(value, str) and _HH_MM.fullmatch(value) for value in (start, end)
        ):
            errors.append("免打扰起止时间必须为有效的 HH:MM。")
        elif not enabled:
            details.append("免打扰已关闭。")
        elif start > end:
            details.append("免打扰时段跨午夜。")
        elif start == end:
            details.append("免打扰起止时间相同。")
        else:
            details.append("免打扰时段在同一自然日内。")
    group_policies = _setting(settings, "get_group_policies", {})
    invalid = sum(not _HH_MM.fullmatch(str(policy.get("digest_time", "23:00")))
                  for policy in group_policies.values() if policy.get("digest_enabled"))
    if invalid:
        errors.append(f"{invalid} 个已启用的群日报时间无效。")
    return errors, [], details or ["使用已配置时区，未设置免打扰时段。"]


def _proactive_policy(policy):
    enabled = _value(policy, "enabled", False)
    paused = _value(policy, "paused", False)
    hourly = _value(policy, "hourly_limit")
    daily = _value(policy, "daily_limit")
    interval = _value(policy, "min_interval_sec")
    errors, warnings = [], []
    if type(enabled) is not bool or type(paused) is not bool:
        errors.append("主动交互启用或暂停状态无效。")
    users = set(_value(policy, "allow_users", ()))
    groups = set(_value(policy, "allow_groups", ()))
    if users & set(_value(policy, "deny_users", ())) or groups & set(_value(policy, "deny_groups", ())):
        warnings.append("主动交互白名单与黑名单存在重叠。")
    if enabled and not (users or groups):
        warnings.append("主动交互已开启，白名单为空。")
    if (enabled or any(value is not None for value in (hourly, daily, interval))) and not (
        type(hourly) is int and hourly >= 0 and type(daily) is int and daily >= hourly
        and type(interval) is int and interval >= 0
    ):
        errors.append("小时上限、日上限或最短间隔配置无效。")
    return errors, warnings, [
        "主动交互已暂停。" if paused else "主动交互已启用。" if enabled else "主动交互默认关闭。"
    ]


def _voice_and_media(config, settings):
    errors, warnings = [], []
    if config.tts_url.strip():
        try:
            url = urlsplit(config.tts_url)
            _ = url.port
            if (url.scheme not in {"http", "https"} or not url.hostname
                    or any(char.isspace() or ord(char) < 32 for char in config.tts_url)):
                raise ValueError
        except ValueError:
            errors.append("TTS 地址无效。")
        if not config.tts_ref_audio.strip():
            warnings.append("TTS 未配置默认参考音。")
    else:
        warnings.append("TTS 地址未配置。")

    voice = _setting(settings, "get_voice_policy", voice_policy_defaults(config), config)
    try:
        validate_voice_policy(voice)
    except ValueError:
        errors.append("TTS 超时、并发、队列或语音策略无效。")
    if voice.get("fallback_to_text") is False:
        warnings.append("语音失败后的文字降级已关闭。")
    temp = _setting(settings, "get_temp_policy", {
        "max_bytes": config.temp_max_bytes, "cleanup_interval_sec": config.temp_cleanup_interval_sec,
    }, config)
    try:
        validate_temp_policy(temp)
        if type(config.uncertain_file_retention_sec) is not int or config.uncertain_file_retention_sec < 60:
            raise ValueError
    except ValueError:
        errors.append("临时媒体清理策略无效。")
    if config.sticker_enabled and not _directory_ready(config.stickers_dir):
        warnings.append("表情包已启用，目录不可用。")
    return errors, warnings, ["已检查语音参数和临时媒体清理配置。"]


def _backup_and_recovery(config, settings, long_memory):
    errors, warnings = [], []
    policy = _setting(settings, "get_memory_backup_policy", {
        "keep_count": config.long_memory_backup_keep_count,
        "max_age_days": config.long_memory_backup_max_age_days,
    }, config)
    try:
        validate_memory_backup_policy(policy.get("keep_count"), policy.get("max_age_days"))
    except ValueError:
        errors.append("长期记忆备份保留策略无效。")
    path = _component_path(long_memory, config.long_memory_file)
    pattern = re.compile(
        rf"{re.escape(path.stem)}\.backup-v\d+-\d{{1,19}}{re.escape(path.suffix or '.db')}"
    )
    backups = [candidate for candidate in path.parent.iterdir()
               if pattern.fullmatch(candidate.name)] if path.parent.is_dir() else []
    healthy = sum(
        not candidate.is_symlink()
        and _sqlite_status(candidate, tables=("facts", "memory_generations")) == "ok"
        for candidate in backups
    )
    if healthy < len(backups):
        warnings.append("部分迁移备份未通过只读完整性检查。")
    if not backups and (config.long_memory_enabled or long_memory is not None):
        warnings.append("尚无长期记忆迁移备份。")
    return errors, warnings, [f"有效迁移备份 {healthy} 份，已发现 {len(backups)} 份。"]


def _check_proactive_state(store):
    return ([] if store.integrity_ok() else ["主动消息状态库完整性检查失败。"]), [], []


def _check_backup_manager(manager, settings):
    reports = manager.audit_databases()
    errors = ["备份源数据库异常。"] if any(
        item["status"] not in ("missing", "ok") for item in reports.values()
    ) else []
    policy = _setting(settings, "get_backup_policy", manager.policy)
    return errors, [] if policy["enabled"] else ["自动备份未启用。"], []


def _check_soma(config, settings, engine):
    from .soma import normalize_soma_policy
    from .soma.store import SCHEMA_VERSION, SOMA_TABLES

    raw = _setting(settings, "get_soma_policy", {"mode": config.soma_mode})
    try:
        policy = normalize_soma_policy(raw, strict=True)
        if getattr(settings, "soma_policy_invalid", False):
            raise ValueError
    except ValueError:
        return ["Soma 配置或时区无效。"], [], []
    status = _sqlite_status(config.soma_db_file, tables=SOMA_TABLES)
    errors, warnings = [], []
    rollout_invalid = bool(getattr(settings, "soma_rollout_invalid", False))
    if not rollout_invalid and engine is not None:
        try:
            rollout_invalid = bool(engine.get_rollout().get("_invalid"))
        except Exception:
            pass
    if rollout_invalid:
        errors.append("Soma 灰度配置异常，受影响范围已安全降级为影子模式并阻止正式注入，请在管理台重新保存修复。")
    if status == "error":
        errors.append("Soma 状态库不可用、损坏或结构不完整。")
    elif status == "ok":
        try:
            from contextlib import closing
            path = config.soma_db_file.resolve()
            sidecar = any(
                path.with_name(path.name + suffix).exists()
                and path.with_name(path.name + suffix).stat().st_size
                for suffix in ("-wal", "-journal")
            )
            uri = path.as_uri() + ("?mode=ro" if sidecar else "?mode=ro&immutable=1")
            with closing(sqlite3.connect(uri, uri=True)) as db:
                row = db.execute("SELECT value FROM soma_meta WHERE key='schema_version'").fetchone()
            version = int(row[0]) if row is not None else None
            if version != SCHEMA_VERSION:
                errors.append("Soma 状态库版本不兼容。")
        except (OSError, sqlite3.Error, TypeError, ValueError):
            errors.append("Soma 状态库版本无法读取。")
    engine_status = ""
    if engine is not None:
        try:
            engine_status = engine.health().status
        except Exception:
            engine_status = "degraded"
        if engine_status in {"degraded", "corrupt", "schema_missing", "invalid_data",
                             "unsupported_schema", "busy"}:
            errors.append("Soma 状态引擎异常。")
    if status == "missing" and policy.mode != "off":
        warnings.append("Soma 状态库未初始化。")
    if not errors and policy.mode == "off" and engine_status in ("", "disabled"):
        # Keep the legacy dashboard's nine categories when Soma is disabled.
        return [], [], []
    if engine is None and policy.mode == "off" and not errors:
        return [], [], []
    return errors, warnings, [f"Soma 模式 {policy.mode}"]


def run_config_self_check(
    config: BridgeConfig,
    settings: Any,
    *,
    long_memory: Any = None,
    scheduler: Any = None,
    proactive: Any = None,
    llm_runtime: Any = None,
    tts_client: Any = None,
    temp_media: Any = None,
    proactive_state: Any = None,
    backup_manager: Any = None,
    soma_engine: Any = None,
) -> dict[str, Any]:
    """Check local release configuration without calling live service clients.

    The scheduler and proactive policy may be passed as live components or local
    snapshots. TTS checks use effective settings without probing the client.
    """
    checked_at = datetime.now(timezone.utc)
    policy = _value(proactive, "policy", _value(proactive, "_policy", proactive))
    checks = (
        ("required_config", "必要配置", _required_config, (config,)),
        ("llm_providers", "模型及供应商", _llm_providers, (config, settings)),
        ("paid_model_auth", "付费模型授权", _paid_models, (config, settings)),
        ("storage_and_dbs", "存储与数据库", _storage_and_dbs,
         (config, long_memory, scheduler, llm_runtime, temp_media)),
        ("scheduler_config", "定时任务", _scheduler_config, (scheduler, checked_at)),
        ("timezone_and_quiet_hours", "时区与免打扰", _timezone_and_quiet_hours,
         (settings, scheduler, policy)),
        ("proactive_policy", "主动交互策略", _proactive_policy, (policy,)),
        ("voice_and_media", "语音及多媒体", _voice_and_media, (config, settings)),
        ("backup_and_recovery", "备份与恢复", _backup_and_recovery, (config, settings, long_memory)),
    )
    checks += (("soma", "Soma 状态", _check_soma, (config, settings, soma_engine)),)
    if proactive_state is not None:
        checks += (("proactive_state", "主动消息状态库", _check_proactive_state, (proactive_state,)),)
    if backup_manager is not None:
        checks += (("backup_manager", "在线备份", _check_backup_manager, (backup_manager, settings)),)
    items = []
    counts = {"ok": 0, "warning": 0, "error": 0}
    for key, title, check, args in checks:
        try:
            errors, warnings, details = check(*args)
        except Exception:
            # Exceptions can include arbitrary local paths, model names or credentials.
            errors, warnings, details = ["无法读取本项的本地配置或状态。"], [], []
        if key == "soma" and not (errors or warnings or details):
            # Keep the legacy dashboard's nine categories when Soma is disabled.
            storage = next(item for item in items if item["key"] == "storage_and_dbs")
            storage["details"].append("Soma 模式 off")
            continue
        item = _item(key, title, errors, warnings, *details)
        items.append(item)
        counts[item["status"]] += 1
    overall = "error" if counts["error"] else "warning" if counts["warning"] else "ok"
    return dict(overall=overall, checked_at=checked_at.isoformat(), counts=counts, network_calls=0, items=items)
