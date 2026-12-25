from collections.abc import Mapping
from dataclasses import asdict, dataclass
import re

from .clock import resolve_timezone
from .models import number

MODES = ("off", "shadow", "active")
_RANGES = {
    "daily_jitter_minutes": (0, 90), "nap_duration_minutes": (10, 120),
    "body_intensity": (0, 1.5), "emotion_sensitivity": (0, 1.5),
    "emotion_recovery_speed": (.2, 3), "social_need_speed": (.2, 3),
    "relation_speed": (.2, 2), "expression_influence": (0, 1),
}
_TIMES = {"weekday_wake", "weekday_sleep", "weekend_wake", "weekend_sleep", "nap_start"}


def _validate(key, value):
    if key in _RANGES:
        number(value, *_RANGES[key], integer=key.endswith("_minutes"))
    elif key == "timezone":
        if not isinstance(value, str) or not value.strip() or len(value) > 128:
            raise ValueError("Invalid timezone")
        resolve_timezone(value, strict=True)
    elif key in _TIMES:
        if not isinstance(value, str) or not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
            raise ValueError("Invalid time")
    elif key == "mode":
        if value not in MODES:
            raise ValueError("Invalid mode")
    elif key == "sleep_simulation_mode":
        if value not in ("light", "natural"):
            raise ValueError("Invalid sleep mode")
    elif type(value) is not bool:
        raise ValueError("Expected boolean")
    return value


@dataclass(frozen=True)
class SomaPolicy:
    mode: str = "off"
    timezone: str = "Asia/Shanghai"
    weekday_wake: str = "07:30"
    weekday_sleep: str = "23:30"
    weekend_wake: str = "09:00"
    weekend_sleep: str = "00:15"
    daily_jitter_minutes: int = 20
    nap_enabled: bool = True
    nap_start: str = "13:00"
    nap_duration_minutes: int = 40
    sleep_simulation_mode: str = "light"
    body_intensity: float = .7
    emotion_sensitivity: float = .7
    emotion_recovery_speed: float = 1.
    social_need_speed: float = 1.
    relation_speed: float = 1.
    expression_influence: float = .7
    inject_enabled: bool = True
    voice_emotion_enabled: bool = True
    group_state_enabled: bool = True

    def __post_init__(self):
        for key, value in vars(self).items():
            _validate(key, value)


def default_soma_policy():
    return SomaPolicy()


def normalize_soma_policy(raw, *, strict=False):
    if isinstance(raw, SomaPolicy):
        return raw
    if not isinstance(raw, Mapping):
        if strict:
            raise ValueError("Expected policy mapping")
        return SomaPolicy()
    valid = {}
    for key, value in raw.items():
        try:
            if key not in SomaPolicy.__dataclass_fields__:
                raise ValueError("Unknown policy field")
            valid[key] = _validate(key, value)
        except (ValueError, TypeError) as exc:
            if strict:
                if key == "timezone" or "timezone" in str(exc).lower():
                    raise ValueError("Invalid timezone") from None
                raise ValueError("Invalid policy field") from None
    return SomaPolicy(**valid)


def validate_soma_policy_patch(raw):
    if not isinstance(raw, Mapping):
        raise ValueError("Expected policy patch")
    normalized = asdict(normalize_soma_policy(raw, strict=True))
    return {key: normalized[key] for key in raw}


# --------------------------------------------------------------------- rollout
ROLLOUT_FALLBACK_MODES = ("off", "shadow")
ROLLOUT_SCOPE_MODES = ("global", "scoped")
_ROLLOUT_ACCOUNT_RE = re.compile(r"[0-9]{1,32}")
_ROLLOUT_PERSONA_RE = re.compile(r"[a-zA-Z0-9_-]+(?::[a-zA-Z0-9_-]+)*", re.ASCII)
_ROLLOUT_LISTS = ("active_private_users", "active_personas", "active_groups")
_ROLLOUT_KEYS = frozenset(_ROLLOUT_LISTS) | {"fallback_mode", "scope_mode"}
_ROLLOUT_INTEGRITY_KEYS = frozenset({
    "_invalid", "_global_invalid", "_invalid_accounts", "_error_reason",
})
_ROLLOUT_ERROR_REASONS = frozenset({
    "", "invalid_rollout_structure", "invalid_accounts_map",
    "invalid_account_id", "invalid_account_config",
})


def default_soma_rollout():
    """Empty rollout: zero accounts, users, groups or personas are auto-selected."""
    return {"accounts": {}}


def _rollout_list(values, pattern):
    if not isinstance(values, (list, tuple)) or isinstance(values, (str, bytes)):
        raise ValueError("Invalid rollout list")
    cleaned = []
    for value in values:
        if type(value) is not str or not value or len(value) > 256 or not pattern.fullmatch(value):
            raise ValueError("Invalid rollout identifier")
        if value not in cleaned:
            cleaned.append(value)
    return cleaned


def _validate_rollout_account(raw):
    if not isinstance(raw, Mapping):
        raise ValueError("Invalid rollout account config")
    if raw.keys() - _ROLLOUT_KEYS:
        raise ValueError("Unknown rollout field")
    config = {}
    for key in _ROLLOUT_LISTS:
        if key in raw:
            pattern = _ROLLOUT_PERSONA_RE if key == "active_personas" else _ROLLOUT_ACCOUNT_RE
            config[key] = _rollout_list(raw[key], pattern)
        else:
            config[key] = []
    fallback = raw.get("fallback_mode", "off")
    if type(fallback) is not str or fallback not in ROLLOUT_FALLBACK_MODES:
        raise ValueError("Invalid rollout fallback mode")
    config["fallback_mode"] = fallback
    has_targets = any(config[key] for key in _ROLLOUT_LISTS)
    if "scope_mode" in raw:
        scope_mode = raw["scope_mode"]
        if type(scope_mode) is not str or scope_mode not in ROLLOUT_SCOPE_MODES:
            raise ValueError("Invalid rollout scope mode")
    else:
        # Adding explicit active targets is the small-scope opt-in; otherwise keep global behavior.
        scope_mode = "scoped" if has_targets else "global"
    config["scope_mode"] = scope_mode
    return config


def validate_soma_rollout(raw, *, strict=False):
    """Validate and normalize the optional top-level ``soma_rollout`` settings block."""
    if raw is None:
        return default_soma_rollout()
    if not isinstance(raw, Mapping):
        if strict:
            raise ValueError("Expected rollout mapping")
        return default_soma_rollout()
    extra = raw.keys() - {"accounts"}
    if extra:
        # Also accept a direct {account_id: config} mapping for compatibility.
        if not all(type(key) is str and _ROLLOUT_ACCOUNT_RE.fullmatch(key) for key in extra):
            if strict:
                raise ValueError("Unknown rollout field")
            raw = {key: value for key, value in raw.items() if key == "accounts"}
            extra = set()
        else:
            merged = dict(raw.get("accounts", {}) or {})
            for key in extra:
                merged[key] = raw[key]
            raw = {"accounts": merged}
    accounts_raw = raw.get("accounts", {})
    if not isinstance(accounts_raw, Mapping):
        if strict:
            raise ValueError("Rollout accounts must be a mapping")
        accounts_raw = {}
    accounts = {}
    for account_id, config in accounts_raw.items():
        try:
            if type(account_id) is not str or not _ROLLOUT_ACCOUNT_RE.fullmatch(account_id):
                raise ValueError("Invalid rollout account id")
            cleaned = _validate_rollout_account(config)
        except ValueError:
            if strict:
                raise
            continue
        if any(cleaned[key] for key in _ROLLOUT_LISTS) or cleaned["scope_mode"] == "scoped":
            accounts[account_id] = cleaned
    return {"accounts": accounts}


def _fail_closed_rollout(accounts, *, invalid=False, global_invalid=False,
                         invalid_accounts=(), error_reason=""):
    return {
        "accounts": accounts,
        "_invalid": bool(invalid or global_invalid or invalid_accounts),
        "_global_invalid": bool(global_invalid),
        "_invalid_accounts": sorted({str(value) for value in invalid_accounts}),
        "_error_reason": error_reason if error_reason in _ROLLOUT_ERROR_REASONS else "",
    }


def parse_soma_rollout_fail_closed(raw, *, present=True):
    """Parse persisted rollout without ever raising or expanding formal Active.

    Distinguishes missing field (``present=False`` -> valid empty config) from
    explicit JSON ``null`` (``present=True`` and ``raw is None`` -> global
    fail-closed corruption), ``{"accounts": null}`` (global fail-closed), and
    per-account ``null`` or malformed entries (scoped fail-closed for that
    account only).
    """
    if not present:
        return _fail_closed_rollout({})
    if raw is None or not isinstance(raw, Mapping):
        return _fail_closed_rollout({}, invalid=True, global_invalid=True,
                                    error_reason="invalid_rollout_structure")
    if raw.keys() & _ROLLOUT_INTEGRITY_KEYS:
        # Re-validate a previously fail-closed object while preserving its markers.
        if "accounts" in raw and not isinstance(raw["accounts"], Mapping):
            local = _fail_closed_rollout({}, invalid=True, global_invalid=True,
                                         error_reason="invalid_accounts_map")
        else:
            local = parse_soma_rollout_fail_closed({"accounts": raw.get("accounts", {})}, present=True)
        stored = raw.get("_invalid_accounts", ())
        inherited_accounts = (
            {value for value in stored if type(value) is str}
            if isinstance(stored, (list, tuple, set, frozenset)) else set()
        )
        invalid_accounts = set(local["_invalid_accounts"]) | inherited_accounts
        global_invalid = bool(raw.get("_global_invalid")) or local["_global_invalid"]
        reason = raw.get("_error_reason")
        if reason not in _ROLLOUT_ERROR_REASONS or not reason:
            reason = local["_error_reason"]
        return _fail_closed_rollout(
            local["accounts"],
            invalid=bool(raw.get("_invalid")) or bool(invalid_accounts) or global_invalid,
            global_invalid=global_invalid,
            invalid_accounts=invalid_accounts,
            error_reason=reason,
        )

    extra = raw.keys() - {"accounts"}
    if extra:
        # Also accept a direct {account_id: config} mapping for compatibility.
        if not all(type(key) is str and _ROLLOUT_ACCOUNT_RE.fullmatch(key) for key in extra):
            return _fail_closed_rollout({}, invalid=True, global_invalid=True,
                                        error_reason="invalid_rollout_structure")
    if "accounts" in raw and not isinstance(raw["accounts"], Mapping):
        return _fail_closed_rollout({}, invalid=True, global_invalid=True,
                                    error_reason="invalid_accounts_map")
    accounts_raw = dict(raw.get("accounts", {}) or {})
    for key in extra:
        accounts_raw[key] = raw[key]

    accounts = {}
    invalid_accounts = set()
    for account_id, config in accounts_raw.items():
        if type(account_id) is not str or not _ROLLOUT_ACCOUNT_RE.fullmatch(account_id):
            return _fail_closed_rollout(accounts, invalid=True, global_invalid=True,
                                        invalid_accounts=invalid_accounts,
                                        error_reason="invalid_account_id")
        try:
            cleaned = _validate_rollout_account(config)
        except (ValueError, TypeError):
            invalid_accounts.add(account_id)
            continue
        if any(cleaned[key] for key in _ROLLOUT_LISTS) or cleaned["scope_mode"] == "scoped":
            accounts[account_id] = cleaned
    return _fail_closed_rollout(
        accounts, invalid=bool(invalid_accounts),
        invalid_accounts=invalid_accounts,
        error_reason="invalid_account_config" if invalid_accounts else "",
    )


def normalize_soma_rollout(raw, *, present=None):
    """Normalize valid rollouts and preserve fail-closed markers on corrupt input."""
    if present is None:
        present = raw is not None
    parsed = parse_soma_rollout_fail_closed(raw, present=present)
    if not parsed["_invalid"]:
        return {"accounts": parsed["accounts"]}
    return parsed
