"""Validation and redacted, optimistic configuration history."""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import asdict, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

from .soma.policy import normalize_soma_policy
from ._backup_manager import validate_backup_policy
from ._group_policy import is_group_id, validate_policy_value
from ._llm_pricing import validate_cost_estimation
from ._llm_router import ModelRouter
from ._media_temp import validate_temp_policy
from ._persona_engine import validate_dialogue_policy
from ._proactive import merge_proactive_policy, proactive_policy_defaults
from ._voice_policy import validate_voice_policy
from .config import BridgeConfig, validate_memory_backup_policy
from .settings import (
    VALID_MODES, VALID_VOICE_LANGUAGES, _validate_media_tools, validate_agy_model,
    validate_llm_model, validate_llm_policy, validate_tts_tuning,
)


class ConfigRevisionConflictError(RuntimeError):
    """Map to HTTP 409 in the admin handler."""


_VALIDATORS = {
    "soma_policy": lambda value: normalize_soma_policy(value, strict=True),
    "tts_tuning": validate_tts_tuning, "voice_policy": validate_voice_policy,
    "temp_policy": validate_temp_policy, "dialogue_policy": validate_dialogue_policy,
    "media_tools": _validate_media_tools, "llm_policy": validate_llm_policy,
    "backup_policy": validate_backup_policy, "backup": validate_backup_policy,
    "cost_estimation": validate_cost_estimation,
}
_RUNTIME = {field.name for field in fields(BridgeConfig)}
_DEFAULTS = BridgeConfig()
_HOT = {
    *_VALIDATORS, "account_modes", "occasional_voice_prob", "voice_language",
    "sticker_enabled", "sticker_prob", "persona", "multi_bubble_enabled", "agy_model",
    "proactive_policy", "proactive", "persona_presets", "memory_backup_policy",
    "group_policies", "mode", "timezone", "quiet_start", "quiet_end", "quiet_hours_enabled",
}
CONFIG_EFFECT_SCOPE = {name: "restart_required" for name in _RUNTIME}
CONFIG_EFFECT_SCOPE.update(dict.fromkeys(_HOT, "hot_reload"))

_SENSITIVE = re.compile(
    r"token|key|secret|password|passwd|authorization|cookie|credential|persona|path|"
    r"ref_audio|ref_text|(?:file|dir|directory|url)$", re.I,
)
# Legitimate policy fields whose names happen to contain "token"/"key".
_NON_SECRET_FIELDS = frozenset({
    "keyword_enabled", "proactive_daily_token_limit",
    "tokens", "max_tokens", "input_tokens", "output_tokens", "cached_input_tokens",
    "input_per_1m", "output_per_1m", "cached_input_per_1m", "cost_estimation",
})


def _is_sensitive_key(key):
    return key not in _NON_SECRET_FIELDS and bool(_SENSITIVE.search(key))
_UNSAFE = re.compile(
    r"(?i)(?:bearer|basic)\s+\S+|(?:token|key|secret|passw(?:or)?d|authorization|cookie)"
    r"""['"]?\s*[:=]|\bsk-[\w-]+|://[^/\s]*@|[a-z]:[\\/]|\\|(?:^|[\s=:'"])(?:~|\.{1,2})?/"""
)
_LOCK = threading.RLock()


def _secret_values(data, sensitive=False):
    if is_dataclass(data):
        data = asdict(data)
    if isinstance(data, dict):
        for key, value in data.items():
            yield from _secret_values(value, sensitive or _is_sensitive_key(str(key)))
    elif isinstance(data, (tuple, list, set, frozenset)):
        for value in data:
            yield from _secret_values(value, sensitive)
    elif sensitive and isinstance(data, str) and data:
        yield data


def sanitize_config_snapshot(data, *, protected=()):
    """Strip sensitive keys and copies of their values in free-form metadata."""
    secrets = set(_secret_values(data)).union(protected)

    def unsafe(value):
        return isinstance(value, os.PathLike) or isinstance(value, str) and (
            _UNSAFE.search(value) or any(s == value or len(s) >= 4 and s in value for s in secrets)
        )

    return _sanitize(data, unsafe)


def _sanitize(data, unsafe):
    if is_dataclass(data):
        data = asdict(data)
    if isinstance(data, dict):
        return {k: _sanitize(v, unsafe) for k, v in data.items()
                if isinstance(k, str) and not _is_sensitive_key(k) and not unsafe(k)
                and not unsafe(v)}
    if isinstance(data, (tuple, list, set, frozenset)):
        items = sorted(data) if isinstance(data, (set, frozenset)) else data
        return [_sanitize(v, unsafe) for v in items]
    if unsafe(data):
        return "[redacted]"
    return data


def _effect(path):
    return CONFIG_EFFECT_SCOPE.get(path.partition(".")[0], "restart_required")


def compute_config_diff(before, after):
    changes = []
    missing = object()

    def visit(path, old, new):
        if isinstance(old, dict) and isinstance(new, dict):
            for key in sorted(old.keys() | new.keys()):
                visit(f"{path}.{key}" if path else key, old.get(key, missing), new.get(key, missing))
        elif old is missing and isinstance(new, dict) and new:
            visit(path, {}, new)
        elif new is missing and isinstance(old, dict) and old:
            visit(path, old, {})
        elif type(old) != type(new) or old != new:
            changes.append(dict(path=path, before=None if old is missing else old,
                                after=None if new is missing else new, effect=_effect(path)))

    visit("", *sanitize_config_snapshot([before, after]))
    return changes


def _check_proactive(raw, errors, warnings):
    policy = merge_proactive_policy(raw)
    policies = [policy]
    for scope in ("account_overrides", "user_overrides", "group_overrides"):
        policies.extend(policy | patch for patch in policy[scope].values())
    for item in policies:
        if item["daily_limit"] < item["hourly_limit"]:
            errors.append("daily_limit 不能小于 hourly_limit。")
        if item["quiet_hours_enabled"] and item["quiet_start"] == item["quiet_end"]:
            errors.append("免打扰起止时间不能相同。")
        allowed = False
        for kind in ("users", "groups"):
            allow, deny = set(item["allow_" + kind]), set(item["deny_" + kind])
            if allow & deny:
                warnings.append("主动交互黑白名单重叠。")
            allowed |= bool(allow - deny)
        if item["enabled"] and not allowed:
            errors.append("主动交互缺少有效白名单。")


def _check_models(values, errors, warnings):
    policy = validate_llm_policy(values.get("llm_policy", {}))
    kwargs = {k: v for k, v in values.items() if k in _RUNTIME}
    approved = kwargs.get("llm_paid_models_allowed", ())
    if not isinstance(approved, (list, tuple, set, frozenset)):
        raise ValueError
    kwargs["llm_paid_models_allowed"] = frozenset(validate_llm_model(m) for m in approved)
    for key, model in kwargs.items():
        if key.startswith(("llm_", "agy_")) and key.endswith("_model") and model:
            validate_llm_model(model)
    config = BridgeConfig(**kwargs)
    config.validate()
    for model in ModelRouter(config).candidate_inventory(policy):
        if not model["authorized"]:
            if model["cost_class"] == "paid":
                errors.append("付费备选模型未经授权。")
            else:
                warnings.append("成本未知的未授权模型将被跳过。")


def _check_groups(values):
    for group, policy in values.get("group_policies", {}).items():
        if not is_group_id(group):
            raise ValueError
        for name, value in policy.items():
            validate_policy_value(name, value)
        if (policy.get("digest_enabled") and policy.get("digest_target") == "private"
                and policy.get("digest_private_qq") not in values.get("allowed_private_qq", ())):
            raise ValueError


def validate_cross_field_config(settings_snapshot, runtime_config=None):
    errors, warnings = [], []
    if not isinstance(settings_snapshot, dict):
        errors.append("配置必须为对象。")
        settings_snapshot = {}
    runtime = asdict(runtime_config) if is_dataclass(runtime_config) else runtime_config
    if runtime is not None and not isinstance(runtime, dict):
        runtime = vars(runtime) if hasattr(runtime, "__dict__") else {}
    values = {**(runtime or {}), **settings_snapshot}
    if values.get("admin_host", "127.0.0.1") not in ("127.0.0.1", "::1", "localhost"):
        errors.append("admin_host 必须为回环地址。")
    if "admin_token" in values and not values["admin_token"]:
        warnings.append("管理令牌为空。")
    if "admin_port" in values and (type(values["admin_port"]) is not int
                                   or not 1 <= values["admin_port"] <= 65535):
        errors.append("admin_port 无效。")
    for key, value in values.items():
        if not isinstance(key, str):
            errors.append("配置字段名无效。")
            continue
        default = getattr(_DEFAULTS, key, None) if key in _RUNTIME else None
        if (key.endswith("_enabled") or type(default) is bool) and type(value) is not bool:
            errors.append("开关必须为布尔值。")
        if type(default) is int and type(value) is not int:
            errors.append("整数配置类型无效。")
        if type(default) is float and type(value) not in (int, float):
            errors.append("数值配置类型无效。")
        if key.endswith("_prob") and (type(value) not in (float, int) or not 0 <= value <= 1):
            errors.append("概率必须在 0 到 1 之间。")
    checks = {key: (validator, values[key]) for key, validator in _VALIDATORS.items() if key in values}
    for key in ("proactive", "proactive_policy"):
        if key in values:
            checks[key] = (lambda p: _check_proactive(p, errors, warnings), values[key])
    flat = {k: values[k] for k in proactive_policy_defaults() if k in values}
    if flat:
        checks["quiet_hours"] = (lambda p: _check_proactive(p, errors, warnings), flat)
    checks["group_policies"] = (_check_groups, values)
    checks["runtime"] = (lambda v: _check_models(v, errors, warnings), values)
    if "memory_backup_policy" in values:
        checks["memory_backup_policy"] = (lambda p: validate_memory_backup_policy(**p),
                                           values["memory_backup_policy"])
    for key, (validator, value) in checks.items():
        try:
            if key in _VALIDATORS or key in ("proactive", "proactive_policy"):
                if not isinstance(value, dict):
                    raise ValueError
            validator(value)
        except (TypeError, ValueError, AttributeError, KeyError, OverflowError, OSError):
            errors.append(f"{key} 配置无效。")
    for key in ("backup", "backup_policy"):
        policy = values.get(key)
        if isinstance(policy, dict) and type(policy.get("max_total_mb")) is int and policy["max_total_mb"] < 8:
            errors.append("备份容量至少需要 8 MiB。")
    try:
        json.dumps(settings_snapshot, allow_nan=False, default=_json_default)
        if values.get("voice_language", "same") not in VALID_VOICE_LANGUAGES:
            raise ValueError
        if any(mode not in VALID_MODES for mode in values.get("account_modes", {}).values()):
            raise ValueError
        if values.get("mode", "text") not in VALID_MODES:
            raise ValueError
        if values.get("agy_model"):
            validate_agy_model(values["agy_model"])
    except (TypeError, ValueError, AttributeError, OverflowError):
        errors.append("配置值无效。")
    keys = sorted(k for k in settings_snapshot if isinstance(k, str) and not _UNSAFE.search(k))
    return dict(ok=not errors, errors=errors, warnings=warnings,
                hot_fields=[k for k in keys if _effect(k) == "hot_reload"],
                restart_fields=[k for k in keys if _effect(k) == "restart_required"])


def _json_default(value):
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError


@contextmanager
def _exclusive(path):
    # Lock a stable sibling because os.replace changes the history file's inode.
    with _LOCK, path.with_name(path.name + ".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield  # closing the descriptor releases its lock


def _merge(base, patch):
    result = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            value = _merge(result[key], value)
        result[key] = value
    return result


def _contains_mask(value):
    if isinstance(value, dict):
        return any(_contains_mask(v) for v in value.values())
    if isinstance(value, list):
        return any(_contains_mask(v) for v in value)
    return value == "[redacted]"


class ConfigHistoryStore:
    def __init__(self, path, *, max_entries=50):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("Invalid history limit")
        self.path = Path(path)
        self.max_entries = max_entries

    def _read(self):
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        try:
            entries = json.loads(raw)
            if not isinstance(entries, list) or not entries:
                raise ValueError
            previous = None
            for item in entries:
                revision = item["revision"]
                if (type(revision) is not int or revision < 1
                        or previous is not None and revision != previous + 1
                        or not all(isinstance(item[k], str) for k in ("section", "actor", "summary", "timestamp"))
                        or not all(isinstance(item[k], dict) for k in ("before", "after"))
                        or item != sanitize_config_snapshot(item)):
                    raise ValueError
                previous = revision
            json.dumps(entries, allow_nan=False)
            return entries
        except (KeyError, ValueError, TypeError, RecursionError):
            raise ValueError("Invalid configuration history") from None

    def current_revision(self):
        entries = self._read()
        return entries[-1]["revision"] if entries else 0

    def record_change(self, section, before, after, *, actor="admin", summary="", expected_revision=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _exclusive(self.path):
            entries = self._read()
            current = entries[-1]["revision"] if entries else 0
            if expected_revision is not None and (type(expected_revision) is not int or expected_revision != current):
                raise ConfigRevisionConflictError("Configuration revision changed")
            if not isinstance(before, dict) or not isinstance(after, dict):
                raise ValueError("Expected configuration objects")
            if not all(isinstance(v, str) for v in (section, actor, summary)):
                raise ValueError("Invalid metadata")
            old, new, section, actor, summary = sanitize_config_snapshot(
                [before, after, section, actor, summary]
            )
            entry = dict(revision=current + 1, timestamp=datetime.now(timezone.utc).isoformat(),
                         before=old, after=new, section=section, actor=actor, summary=summary)
            entries.append(entry)
            fd, name = tempfile.mkstemp(dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(entries[-self.max_entries:], stream, ensure_ascii=False, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(name, self.path)
            finally:
                Path(name).unlink(missing_ok=True)
            return current + 1

    def list_history(self, limit=20, offset=0):
        if any(type(n) is not int or n < 0 for n in (limit, offset)):
            raise ValueError("Invalid pagination")
        return self._read()[::-1][offset:offset + limit]

    def get_revision(self, revision):
        if type(revision) is int:
            for item in self._read():
                if item["revision"] == revision:
                    return item
        raise KeyError("Revision not found")

    def diff_revisions(self, from_rev, to_rev):
        return compute_config_diff(self.get_revision(from_rev)["after"], self.get_revision(to_rev)["after"])

    def prepare_rollback(self, target_revision, current_snapshot):
        """Return a recursive merge patch only. Never write settings or replay credentials."""
        target = self.get_revision(target_revision)["after"]
        if (not isinstance(current_snapshot, dict) or target.keys() - CONFIG_EFFECT_SCOPE.keys()
                or _contains_mask(target)):
            raise ValueError("Unsupported rollback fields")
        candidate = _merge(current_snapshot, target)
        if not validate_cross_field_config(candidate)["ok"]:
            raise ValueError("Invalid rollback configuration")
        return {k: v for k, v in target.items() if k not in current_snapshot or current_snapshot[k] != v}
