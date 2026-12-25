from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import re
import secrets
import tempfile
import threading
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

from .soma.policy import (default_soma_policy, normalize_soma_policy, normalize_soma_rollout,
                          parse_soma_rollout_fail_closed, validate_soma_policy_patch,
                          validate_soma_rollout)
from ._backup_manager import backup_policy_defaults, validate_backup_policy
from ._llm_budget import validate_retention_days
from ._llm_pricing import cost_estimation_defaults, validate_cost_estimation
from ._group_policy import GroupPolicy, is_group_id, validate_policy_value
from ._image_gen import VALID_IMAGE_GEN_SCOPES
from ._media_temp import merge_temp_policy, temp_policy_defaults, validate_temp_policy
from ._persona_engine import (
    dialogue_policy_defaults,
    merge_dialogue_policy,
    validate_dialogue_policy,
)
from ._voice_policy import merge_voice_policy, validate_voice_policy, voice_policy_defaults
from ._proactive import merge_proactive_policy, proactive_policy_defaults, validate_proactive_policy
from .config import DEFAULT_PERSONA, TTS_TOP_K_MAX, BridgeConfig, validate_memory_backup_policy
from .models import ReplyMode, VoiceLanguage

def _preserve_hidden(original, visible, replacement):
    if not isinstance(original, dict) or not isinstance(replacement, dict):
        return replacement
    result = replacement.copy()
    for key, value in original.items():
        if key not in visible:
            result[key] = value
        elif isinstance(value, dict):
            child = _preserve_hidden(value, visible[key], replacement.get(key, {}))
            if child:
                result[key] = child
    return result


logger = logging.getLogger(__name__)

VALID_MODES: frozenset[str] = frozenset({"text", "voice", "both", "text_mostly"})
VALID_VOICE_LANGUAGES: frozenset[str] = frozenset({"same", "ja"})
DEFAULT_MODE: ReplyMode = "text"
DEFAULT_VOICE_LANGUAGE: VoiceLanguage = "same"
_SAFE_AGY_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


_MEDIA_FLAGS = {"bilibili_enabled", "bilibili_cover_vision_enabled", "image_gen_enabled"}
_MEDIA_LIMITS = {"image_gen_global_daily_limit": 500, "image_gen_group_daily_limit": 200}
_MEDIA_FIELDS = _MEDIA_FLAGS | _MEDIA_LIMITS.keys() | {"image_gen_scope", "image_gen_user_cooldown_sec"}
# Conservative fallback used when the persisted media block cannot be trusted.
_SAFE_MEDIA_DEFAULTS: dict[str, Any] = {
    "bilibili_enabled": False,
    "bilibili_cover_vision_enabled": False,
    "image_gen_enabled": False,
    "image_gen_global_daily_limit": 0,
    "image_gen_group_daily_limit": 0,
    "image_gen_scope": "group_opt_in",
    "image_gen_user_cooldown_sec": 60.0,
}


def _validate_media_tools(patch: Any) -> dict[str, Any]:
    if not isinstance(patch, dict) or patch.keys() - _MEDIA_FIELDS:
        raise ValueError("请仅提交可修改的媒体工具设置。")
    result = dict(patch)
    for key, value in patch.items():
        if key in _MEDIA_FLAGS:
            valid = isinstance(value, bool)
        elif key in _MEDIA_LIMITS:
            valid = type(value) is int and 0 <= value <= _MEDIA_LIMITS[key]
        elif key == "image_gen_scope":
            valid = isinstance(value, str) and value in VALID_IMAGE_GEN_SCOPES
        else:
            # Check type and bounds before isfinite so huge ints never raise OverflowError.
            if type(value) not in (int, float):
                valid = False
            else:
                try:
                    in_range = 0 <= value <= 86400
                    valid = in_range and math.isfinite(value)
                except OverflowError:
                    valid = False
            if valid:
                result[key] = float(value)
        if not valid:
            raise ValueError(f"{key} 设置无效。")
    return result


def validate_llm_model(model: Any) -> str:
    if (not isinstance(model, str) or not _SAFE_AGY_MODEL_RE.fullmatch(model)
            or "://" in model or ".." in model or "//" in model or model.endswith(("/", ":"))
            or re.search(r"(?:^|:)[A-Za-z]:/", model)):
        raise ValueError("Invalid LLM model identifier")
    return model


def validate_llm_policy(policy: Any) -> dict[str, Any]:
    if not isinstance(policy, dict):
        raise ValueError("LLM policy must be an object")
    result = {}
    for key, value in policy.items():
        if key in {"smart_routing_enabled", "context_summary_enabled", "cache_enabled"}:
            if type(value) is not bool:
                raise ValueError("Invalid LLM policy toggle")
            result[key] = value
        elif key == "retention_days":
            result[key] = validate_retention_days(value)
        elif key == "authorized_paid_models":
            if not isinstance(value, (list, tuple)):
                raise ValueError("Authorized models must be a list")
            result[key] = sorted({validate_llm_model(model) for model in value})
        elif key == "model_cost_classes":
            if not isinstance(value, dict):
                raise ValueError("Model cost classes must be an object")
            result[key] = {}
            for model, cost in value.items():
                if cost not in ("free", "subscription", "paid", "unknown"):
                    raise ValueError("Invalid model cost class")
                result[key][validate_llm_model(model)] = cost
        elif key == "limits":
            result[key] = _validate_llm_limits(value)
        else:
            raise ValueError("Unknown LLM policy field")
    return result


def _validate_llm_cap(raw: Any) -> dict[str, int | None]:
    if not isinstance(raw, dict) or raw.keys() - {"tokens", "calls"}:
        raise ValueError("Invalid LLM budget limit")
    for limit in raw.values():
        if limit is not None and (type(limit) is not int or not 0 <= limit < 2**63):
            raise ValueError("LLM limits must be nonnegative integers or null")
    return dict(raw)


def _validate_llm_limits(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or raw.keys() - {"global", "models", "groups", "users"}:
        raise ValueError("Invalid LLM budget dimensions")
    result = {}
    for dimension, value in raw.items():
        if dimension == "global":
            result[dimension] = _validate_llm_cap(value)
            continue
        if not isinstance(value, dict):
            raise ValueError("LLM budget scopes must be an object")
        result[dimension] = {}
        for scope, cap in value.items():
            if dimension == "models":
                validate_llm_model(scope)
            elif not isinstance(scope, str) or not re.fullmatch(r"[0-9]{1,32}", scope):
                raise ValueError("Invalid LLM budget scope ID")
            result[dimension][scope] = _validate_llm_cap(cap)
    return result


class LLMPolicyConflictError(RuntimeError):
    """The settings revision changed before a policy update."""


def validate_agy_model(model: Any) -> str:
    if model is None:
        return ""
    if not isinstance(model, str):
        raise ValueError("AGY 模型名必须是字符串。")
    cleaned = model.strip()
    if not cleaned:
        return ""
    if not _SAFE_AGY_MODEL_RE.fullmatch(cleaned):
        raise ValueError("AGY 模型名格式无效（仅支持字母、数字及 . _ : / -，且最长 128 字符）。")
    return cleaned


TTS_RANGES = {
    "top_p": (0.05, 1.0),
    "temperature": (0.1, 2.0),
    "repetition_penalty": (0.5, 3.0),
    "speed_factor": (0.5, 2.0),
    "fragment_interval": (0.01, 2.0),
}


def validate_tts_tuning(tuning: Any) -> dict[str, Any]:
    if not isinstance(tuning, dict):
        raise ValueError("tuning 必须是 JSON 对象。")
    for key, value in tuning.items():
        if key == "use_aux_refs":
            if not isinstance(value, bool):
                raise ValueError("use_aux_refs 必须是布尔值。")
        elif key == "top_k":
            if type(value) is not int or not 1 <= value <= TTS_TOP_K_MAX:
                raise ValueError(f"top_k 必须是 1 到 {TTS_TOP_K_MAX} 之间的整数。")
        elif key in TTS_RANGES:
            low, high = TTS_RANGES[key]
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not low <= value <= high or not math.isfinite(value)
            ):
                raise ValueError(f"{key} 必须是 {low} 到 {high} 之间的有限数值。")
        else:
            raise ValueError(f"未知的 TTS 参数 {key!r}。")
    return dict(tuning)


def _preset_name(name: Any) -> str:
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 32:
        raise ValueError("预设名称须为 1 到 32 字。")
    name.encode("utf-8")
    return name.strip()


def _persona_text(persona: Any) -> str:
    if not isinstance(persona, str) or not persona.strip():
        raise ValueError("人设提示词不能为空。")
    if len(persona.strip()) > 2000:
        raise ValueError("人设提示词长度不能超过 2000 字。")
    persona.encode("utf-8")
    return persona.strip()


class AccountMismatchError(RuntimeError):
    """Raised when saving a mode for an account that is no longer active."""


_NO_RAW_ROLLOUT = object()


def _extract_raw_rollout_accounts(raw: Any) -> dict[str, Any]:
    """Extract per-account raw entries from a mapping-shaped rollout block."""
    if not isinstance(raw, dict):
        return {}
    merged: dict[str, Any] = {}
    accounts = raw.get("accounts")
    if isinstance(accounts, dict):
        for key, value in accounts.items():
            merged[key] = copy.deepcopy(value)
    for key, value in raw.items():
        if key != "accounts":
            merged[key] = copy.deepcopy(value)
    return merged


class AccountSettingsStore:
    """Persists account reply settings and per-group policies atomically."""

    def __init__(
        self,
        settings_path: Path,
        *,
        default_soma_mode: str = "off",
        default_persona: str = DEFAULT_PERSONA,
        default_voice_prob: float = 0.25,
        default_voice_language: str = DEFAULT_VOICE_LANGUAGE,
        default_sticker_enabled: bool = True,
        default_sticker_prob: float = 0.25,
        default_multi_bubble_enabled: bool = False,
        allowed_private_qq: frozenset[str] | None = None,
    ) -> None:
        self._default_soma_mode = normalize_soma_policy({"mode": default_soma_mode}, strict=True).mode
        self._soma_listener = None
        self._rollout_listener = None
        self.soma_rollout_invalid = False
        self._soma_rollout_raw: Any = _NO_RAW_ROLLOUT
        self._soma_rollout: dict[str, Any] = {"accounts": {}}
        self._path = settings_path
        self._allowed_private_qq = allowed_private_qq
        self._digest_days: dict[str, str] = {}
        self._lock = threading.RLock()
        self._account_modes: dict[str, ReplyMode] = {}
        self._media_tools: dict[str, Any] = {}
        self._memory_backup_policy: dict[str, int] = {}
        self._group_policies: dict[str, dict[str, Any]] = {}
        self._mode_versions: dict[str, int] = {}
        self._tts_tuning: dict[str, Any] = {}
        self._voice_policy: dict[str, Any] = {}
        self._temp_policy: dict[str, Any] = {}
        self._dialogue_policy: dict[str, Any] = {}
        self._persona_presets: dict[str, str] = {}
        self._default_persona: str = default_persona
        self._default_voice_prob: float = default_voice_prob
        self._default_voice_language: VoiceLanguage = (
            cast(VoiceLanguage, default_voice_language)
            if default_voice_language in VALID_VOICE_LANGUAGES
            else DEFAULT_VOICE_LANGUAGE
        )
        self._default_sticker_enabled: bool = default_sticker_enabled
        self._default_sticker_prob: float = default_sticker_prob
        self._persona: str = self._default_persona
        self._occasional_voice_prob: float = self._default_voice_prob
        self._voice_language: VoiceLanguage = self._default_voice_language
        self._sticker_enabled: bool = self._default_sticker_enabled
        self._sticker_prob: float = self._default_sticker_prob
        self._default_multi_bubble_enabled: bool = bool(default_multi_bubble_enabled)
        self._multi_bubble_override: bool | None = None
        self._agy_model: str = ""
        self._llm_policy: dict[str, Any] = {}
        self._llm_policy_revision = 0
        self._proactive_policy: dict[str, Any] = {}
        self._cost_estimation: dict[str, Any] = cost_estimation_defaults()
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> bool:
        """Return False when I/O or validation prevents trusting the settings baseline."""
        with self._lock:
            self._soma_policy = {}
            self._soma_rollout = {"accounts": {}}
            self.soma_rollout_invalid = False
            self._soma_rollout_raw = _NO_RAW_ROLLOUT
            self.soma_policy_invalid = False
            self._persona_preset_ids = {}
            self._active_persona_id = "default"
            self._backup_policy = backup_policy_defaults()
            self._backup_policy_explicit = False
            self._memory_backup_policy = {}
            self._voice_policy = {}
            self._temp_policy = {}
            self._dialogue_policy = {}
            self._proactive_policy = {}
            self._llm_policy = {}
            self._llm_policy_revision = 0
            self._cost_estimation = cost_estimation_defaults()
            # Keep write protection until a complete, clean load succeeds.
            self._retry_load = True
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                self._retry_load = False
                return True
            except OSError as exc:
                logger.warning("Cannot read settings %s; blocking writes until recovery: %s", self._path, exc)
                return False
            except (ValueError, OverflowError, RecursionError) as exc:
                logger.warning(
                    "Failed to load settings file %s (%s); falling back to defaults.",
                    self._path,
                    exc,
                )
                self._account_modes = {}
                self._group_policies = {}
                self._media_tools = dict(_SAFE_MEDIA_DEFAULTS)
                return False
            if not isinstance(raw, dict):
                logger.warning(
                    "Settings JSON root in %s must be an object; falling back to defaults.",
                    self._path,
                )
                self._account_modes = {}
                self._group_policies = {}
                self._media_tools = dict(_SAFE_MEDIA_DEFAULTS)
                return False
            healthy = True
            try:
                self._soma_policy = validate_soma_policy_patch(raw.get("soma_policy", {}))
            except (ValueError, TypeError):
                # Invalid timezone or unknown Soma key never bricks unrelated settings
                # writes: salvage only individually valid fields and flag diagnostics.
                self.soma_policy_invalid = True
                raw_soma = raw.get("soma_policy")
                salvaged = {}
                if isinstance(raw_soma, dict):
                    for key, value in raw_soma.items():
                        try:
                            salvaged[key] = validate_soma_policy_patch({key: value})[key]
                        except (ValueError, TypeError):
                            continue
                self._soma_policy = salvaged
            if "soma_rollout" in raw:
                # Malformed rollout (including explicit JSON null) never auto-expands
                # to global Active: keep fail-closed markers and the exact raw value.
                parsed_rollout = parse_soma_rollout_fail_closed(raw["soma_rollout"], present=True)
                self._soma_rollout = parsed_rollout
                if parsed_rollout["_invalid"]:
                    self.soma_rollout_invalid = True
                    self._soma_rollout_raw = copy.deepcopy(raw["soma_rollout"])
            try:
                self._backup_policy = validate_backup_policy(raw.get("backup_policy", {}))
                self._backup_policy_explicit = "backup_policy" in raw
            except ValueError:
                logger.warning("Invalid backup policy; blocking settings writes until recovery.")
                healthy = False
            try:
                self._voice_policy = validate_voice_policy(raw.get("voice_policy", {}))
            except ValueError:
                logger.warning("Invalid voice policy; blocking settings writes until recovery.")
                healthy = False
            try:
                self._temp_policy = validate_temp_policy(raw.get("temp_policy", {}))
            except (ValueError, OverflowError, RecursionError):
                logger.warning("Invalid temp policy; blocking settings writes until recovery.")
                healthy = False
            try:
                self._dialogue_policy = validate_dialogue_policy(raw.get("dialogue_policy", {}))
            except ValueError:
                logger.warning("Invalid dialogue policy; blocking settings writes until recovery.")
                healthy = False
            if "memory_backup_policy" in raw:
                policy = raw["memory_backup_policy"]
                try:
                    if not isinstance(policy, dict) or policy.keys() != {"keep_count", "max_age_days"}:
                        raise ValueError("Invalid memory backup policy")
                    validate_memory_backup_policy(**policy)
                    self._memory_backup_policy = policy
                except ValueError:
                    logger.warning("Invalid memory backup policy; blocking settings writes until recovery.")
                    healthy = False
            try:
                revision = raw.get("llm_policy_revision", 0)
                if type(revision) is not int or revision < 0:
                    raise ValueError("Invalid LLM policy revision")
                self._llm_policy = validate_llm_policy(raw.get("llm_policy", {}))
                self._llm_policy_revision = revision
            except ValueError:
                logger.warning("Invalid LLM policy in persisted settings; blocking writes.")
                healthy = False
            try:
                self._cost_estimation = validate_cost_estimation(raw.get("cost_estimation", {}))
            except ValueError:
                logger.warning("Invalid cost estimation settings; blocking settings writes until recovery.")
                healthy = False
            try:
                self._media_tools = _validate_media_tools(raw.get("media_tools", {}))
            except (ValueError, OverflowError, RecursionError) as exc:
                # Salvage the rest of the file: one corrupt media field must not mute
                # every group policy. Writes stay blocked so the file is not overwritten.
                logger.warning(
                    "Invalid media_tools settings in %s (%s); using conservative defaults "
                    "and blocking writes until recovery.",
                    self._path,
                    exc,
                )
                self._media_tools = dict(_SAFE_MEDIA_DEFAULTS)
                healthy = False
            try:
                # Reset to constructor defaults before applying the freshly loaded file so
                # retrying after a corrupt file never carries stale presets or digest markers.
                self._digest_days = {}
                self._tts_tuning = {}
                self._persona_presets = {}
                self._persona = self._default_persona
                self._occasional_voice_prob = self._default_voice_prob
                self._voice_language = self._default_voice_language
                self._sticker_enabled = self._default_sticker_enabled
                self._sticker_prob = self._default_sticker_prob
                self._multi_bubble_override = None
                self._agy_model = ""

                days = raw.get("digest_days")
                if isinstance(days, dict):
                    self._digest_days = {k: v for k, v in days.items() if isinstance(v, str)}
                modes = raw.get("account_modes", {})
                parsed: dict[str, ReplyMode] = {}
                if isinstance(modes, dict):
                    for account_id, mode in modes.items():
                        key = str(account_id).strip()
                        if not key:
                            continue
                        if not isinstance(mode, str) or mode not in VALID_MODES:
                            logger.warning(
                                "Ignoring invalid reply mode %r for account %r in %s.",
                                mode,
                                key,
                                self._path,
                            )
                            continue
                        parsed[key] = cast(ReplyMode, mode)
                else:
                    logger.warning(
                        "Settings 'account_modes' in %s must be an object; ignoring.",
                        self._path,
                    )
                self._account_modes = parsed

                try:
                    self._tts_tuning = validate_tts_tuning(raw.get("tts_tuning", {}))
                except ValueError as exc:
                    logger.warning("Ignoring invalid TTS tuning: %s", exc)
                presets = raw.get("persona_presets", {})
                if isinstance(presets, dict):
                    for name, text in presets.items():
                        if len(self._persona_presets) >= 20:
                            break
                        try:
                            self._persona_presets[_preset_name(name)] = _persona_text(text)
                        except ValueError:
                            logger.warning("Ignoring invalid persona preset.")

                self._proactive_policy = validate_proactive_policy(raw.get("proactive_policy", {}))
                self._group_policies = self._parse_group_policies(raw.get("group_policies", {}))
                if "persona" in raw:
                    try:
                        self._persona = _persona_text(raw["persona"])
                    except ValueError:
                        logger.warning("Ignoring invalid global persona.")

                ids = raw.get("persona_preset_ids")
                for name, text in self._persona_presets.items():
                    stable = ids.get(name) if isinstance(ids, dict) else None
                    if not isinstance(stable, str) or not re.fullmatch(r"p_[0-9a-f]{8}", stable):
                        stable = "p_" + hashlib.sha256(name.encode()).hexdigest()[:8]
                    while stable in self._persona_preset_ids.values():
                        stable = "p_" + secrets.token_hex(4)
                    self._persona_preset_ids[name] = stable
                    # Only infer identity for legacy files. Explicit default edits stay default.
                    if (raw.get("active_persona_id") == "preset:" + stable or
                            ("active_persona_id" not in raw and self._persona == text
                             and self._active_persona_id == "default")):
                        self._active_persona_id = "preset:" + stable

                saved_prob = raw.get("occasional_voice_prob")
                if (
                    isinstance(saved_prob, (int, float))
                    and not isinstance(saved_prob, bool)
                    and 0.0 <= saved_prob <= 1.0
                ):
                    self._occasional_voice_prob = round(float(saved_prob), 3)

                saved_vlang = raw.get("voice_language")
                if isinstance(saved_vlang, str) and saved_vlang in VALID_VOICE_LANGUAGES:
                    self._voice_language = cast(VoiceLanguage, saved_vlang)

                saved_stk_enabled = raw.get("sticker_enabled")
                if isinstance(saved_stk_enabled, bool):
                    self._sticker_enabled = saved_stk_enabled

                saved_stk_prob = raw.get("sticker_prob")
                if (
                    isinstance(saved_stk_prob, (int, float))
                    and not isinstance(saved_stk_prob, bool)
                    and 0.0 <= saved_stk_prob <= 1.0
                ):
                    self._sticker_prob = round(float(saved_stk_prob), 3)

                saved_multi_bubble = raw.get("multi_bubble_enabled")
                if isinstance(saved_multi_bubble, bool):
                    self._multi_bubble_override = saved_multi_bubble
                else:
                    self._multi_bubble_override = None

                if "agy_model" in raw:
                    try:
                        self._agy_model = validate_agy_model(raw.get("agy_model"))
                    except ValueError:
                        logger.warning("Ignoring invalid persisted agy_model in %s.", self._path)
                        self._agy_model = ""
                else:
                    self._agy_model = ""
            except (ValueError, OverflowError, RecursionError) as exc:
                healthy = False
                logger.warning(
                    "Failed to parse settings file %s (%s); preserving values parsed so far.",
                    self._path,
                    exc,
                )
            if healthy:
                self._retry_load = False
                return True
            return False

    def _ensure_loaded_locked(self) -> None:
        if self._retry_load and not self._load():
            raise OSError(f"Cannot safely overwrite unreadable settings file {self._path}")

    def _parse_group_policies(self, raw: Any) -> dict[str, dict[str, Any]]:
        policies: dict[str, dict[str, Any]] = {}
        if not isinstance(raw, dict):
            logger.warning("Ignoring invalid group policy map in %s: expected an object.", self._path)
            return policies
        for group_id, overrides in raw.items():
            if not is_group_id(group_id) or not isinstance(overrides, dict):
                logger.warning("Ignoring invalid group policy entry for %r in %s.", group_id, self._path)
                continue
            parsed: dict[str, Any] = {}
            invalid_digest = False
            for field, value in overrides.items():
                try:
                    parsed[field] = validate_policy_value(field, value)
                except ValueError as exc:
                    invalid_digest |= field.startswith("digest_")
                    logger.warning("Ignoring invalid group policy for %r in %s: %s", group_id, self._path, exc)
            qq = parsed.get("digest_private_qq")
            if qq and self._allowed_private_qq is not None and qq not in self._allowed_private_qq:
                # Keep the explicit selection so a removed QQ never falls back to another one.
                invalid_digest = True
            if invalid_digest:
                # Never turn a malformed private destination into a public send.
                parsed["digest_enabled"] = False
            if parsed.get("persona") or parsed.get("persona_preset") not in self._persona_presets:
                parsed.pop("persona_preset", None)
            if parsed:
                policies[group_id] = parsed
        return policies

    def bind_soma_rollout(self, listener):
        with self._lock:
            self._rollout_listener = listener

    def get_soma_rollout(self):
        with self._lock:
            return normalize_soma_rollout(self._soma_rollout)

    def set_soma_rollout(self, rollout):
        if rollout is None:
            raise ValueError("Expected rollout mapping")
        validated = validate_soma_rollout(rollout, strict=True)
        with self._lock:
            self._ensure_loaded_locked()
            payload = self._build_payload(preserve_corrupt_rollout=False)
            if validated["accounts"]:
                payload["soma_rollout"] = validated
            else:
                payload.pop("soma_rollout", None)
            self._write_atomic(payload)
            self._soma_rollout = validated
            self._soma_rollout_raw = _NO_RAW_ROLLOUT
            self.soma_rollout_invalid = False
            if self._rollout_listener:
                self._rollout_listener(self.get_soma_rollout())
            return self.get_soma_rollout()

    def update_soma_rollout_account(
        self,
        account_id: str,
        account_cfg: dict[str, Any] | None,
        *,
        allow_global_reset: bool = False,
    ) -> dict[str, Any]:
        """Atomically update or remove ONE account's rollout without erasing other accounts' protection."""
        if type(account_id) is not str or not re.fullmatch(r"[0-9]{1,32}", account_id):
            raise ValueError("Invalid rollout account id")
        if account_cfg is not None:
            validated_one = validate_soma_rollout({"accounts": {account_id: account_cfg}}, strict=True)
            cleaned_one = validated_one["accounts"].get(account_id)
        else:
            cleaned_one = None

        with self._lock:
            self._ensure_loaded_locked()
            if self._soma_rollout.get("_global_invalid"):
                if not allow_global_reset:
                    raise ValueError(
                        "全局灰度配置结构异常，无法仅修改单个账号；请先确认后重置整体灰度配置。"
                    )
                next_accounts = {account_id: cleaned_one} if cleaned_one is not None else {}
                next_parsed = {"accounts": next_accounts}
                next_raw: Any = _NO_RAW_ROLLOUT
                next_invalid = False
            else:
                next_raw_accounts: dict[str, Any] = {}
                for other_id, other_cfg in self._soma_rollout.get("accounts", {}).items():
                    if other_id != account_id:
                        next_raw_accounts[other_id] = copy.deepcopy(other_cfg)
                other_invalid = {
                    bad_id for bad_id in (self._soma_rollout.get("_invalid_accounts") or ())
                    if bad_id != account_id
                }
                if other_invalid:
                    raw_map = _extract_raw_rollout_accounts(self._soma_rollout_raw)
                    for bad_id in sorted(other_invalid):
                        next_raw_accounts[bad_id] = (
                            copy.deepcopy(raw_map[bad_id]) if bad_id in raw_map else None
                        )
                if cleaned_one is not None:
                    next_raw_accounts[account_id] = copy.deepcopy(cleaned_one)

                if other_invalid:
                    persisted_block = {"accounts": next_raw_accounts}
                    next_parsed = parse_soma_rollout_fail_closed(persisted_block, present=True)
                    next_raw = copy.deepcopy(persisted_block)
                    next_invalid = bool(next_parsed["_invalid"])
                else:
                    next_parsed = {"accounts": next_raw_accounts}
                    next_raw = _NO_RAW_ROLLOUT
                    next_invalid = False

            payload = self._build_payload(preserve_corrupt_rollout=False)
            if next_raw is not _NO_RAW_ROLLOUT:
                payload["soma_rollout"] = copy.deepcopy(next_raw)
            elif next_parsed.get("accounts"):
                payload["soma_rollout"] = {"accounts": copy.deepcopy(next_parsed["accounts"])}
            else:
                payload.pop("soma_rollout", None)

            self._write_atomic(payload)
            self._soma_rollout = next_parsed
            self._soma_rollout_raw = next_raw
            self.soma_rollout_invalid = next_invalid
            if self._rollout_listener:
                self._rollout_listener(self.get_soma_rollout())
            return self.get_soma_rollout()

    def bind_soma_policy(self, listener) -> None:
        with self._lock:
            self._soma_listener = listener

    def get_soma_policy(self) -> dict[str, Any]:
        with self._lock:
            defaults = asdict(default_soma_policy())
            defaults["mode"] = self._default_soma_mode
            return defaults | self._soma_policy

    def _save_soma_policy(self, overrides):
        payload = self._build_payload()
        if overrides:
            payload["soma_policy"] = overrides
        else:
            payload.pop("soma_policy", None)
        self._write_atomic(payload)
        self.soma_policy_invalid = False
        self._soma_policy = overrides
        policy = self.get_soma_policy()
        if self._soma_listener:
            self._soma_listener(policy)
        return policy

    def soma_policy_snapshot(self, history):
        with self._lock:
            defaults = asdict(default_soma_policy())
            defaults["mode"] = self._default_soma_mode
            return dict(policy=self.get_soma_policy(), defaults=defaults, revision=history.current_revision())

    def set_soma_policy(self, patch) -> dict[str, Any]:
        validated = validate_soma_policy_patch(patch)
        with self._lock:
            self._ensure_loaded_locked()
            return self._save_soma_policy(self._soma_policy | validated)

    def reset_soma_policy(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_loaded_locked()
            return self._save_soma_policy({})

    def get_backup_policy(self) -> dict[str, Any]:
        with self._lock:
            return self._backup_policy.copy()

    def set_backup_policy(self, patch: dict[str, Any]) -> dict[str, Any]:
        validate_backup_policy(patch)
        with self._lock:
            self._ensure_loaded_locked()
            policy = validate_backup_policy(self._backup_policy | patch)
            self._write_atomic({**self._build_payload(), "backup_policy": policy})
            self._backup_policy = policy
            self._backup_policy_explicit = True
            return policy.copy()

    def export_sanitized_snapshot(self) -> dict[str, Any]:
        # History imports the settings validators. Keep the reverse import lazy.
        from ._config_history import sanitize_config_snapshot

        with self._lock:
            self._ensure_loaded_locked()
            return sanitize_config_snapshot(dict(
                account_modes=self._account_modes, persona=self._persona,
                media_tools=self._media_tools, agy_model=self._agy_model,
                group_policies=self._group_policies,
                occasional_voice_prob=self._occasional_voice_prob, voice_language=self._voice_language,
                sticker_enabled=self._sticker_enabled, sticker_prob=self._sticker_prob,
                multi_bubble_enabled=self.get_multi_bubble_enabled(),
                soma_policy=self.get_soma_policy(), dialogue_policy=self._dialogue_policy, proactive_policy=self._proactive_policy,
                llm_policy=self._llm_policy, voice_policy=self._voice_policy,
                temp_policy=self._temp_policy, tts_tuning=self._tts_tuning,
                memory_backup_policy=self.get_memory_backup_policy(), backup_policy=self._backup_policy,
                cost_estimation=self._cost_estimation,
            ))

    def versioned_change(self, history, section, expected, operation, *, protected=()):
        """Keep the CAS, atomic settings save and history append under one store lock."""
        from ._config_history import ConfigRevisionConflictError, sanitize_config_snapshot

        with self._lock:
            revision = history.current_revision()
            if expected is not None and revision != expected:
                raise ConfigRevisionConflictError
            before = self.export_sanitized_snapshot()
            # Setters replace sections. Keep the original unredacted values in memory
            # only, to compensate if the second file cannot be committed.
            original = self._build_payload()
            state = vars(self).copy()
            state["_mode_versions"] = self._mode_versions.copy()
            state["_soma_rollout"] = copy.deepcopy(self._soma_rollout)
            state["_soma_rollout_raw"] = (
                _NO_RAW_ROLLOUT if self._soma_rollout_raw is _NO_RAW_ROLLOUT
                else copy.deepcopy(self._soma_rollout_raw)
            )
            try:
                result = operation()
                snapshots = sanitize_config_snapshot(
                    [before, self.export_sanitized_snapshot()], protected=protected,
                )
                history.record_change(section, *snapshots, expected_revision=revision)
                return result
            except Exception:
                if self._build_payload() != original or self._soma_rollout != state["_soma_rollout"]:
                    self._write_atomic(original)
                    soma_changed = self._soma_policy != state["_soma_policy"]
                    rollout_changed = self._soma_rollout != state["_soma_rollout"]
                    vars(self).update(state)
                    if soma_changed and self._soma_listener:
                        self._soma_listener(self.get_soma_policy())
                    if rollout_changed and self._rollout_listener:
                        self._rollout_listener(self.get_soma_rollout())
                raise

    def apply_rollback_snapshot(self, snapshot: dict[str, Any], *, runtime_config=None) -> None:
        """Replace supplied sections together. Never restore redacted values or stale revisions."""
        from ._config_history import sanitize_config_snapshot, validate_cross_field_config

        with self._lock:
            current = self.export_sanitized_snapshot()
            if (not isinstance(snapshot, dict) or snapshot.keys() - current.keys()
                    or sanitize_config_snapshot(snapshot) != snapshot):
                raise ValueError("Unsafe rollback snapshot")
            candidate = current | snapshot
            if not validate_cross_field_config(candidate, runtime_config)["ok"]:
                raise ValueError("Invalid rollback configuration")
            if not isinstance(candidate.get("agy_model", ""), str):
                raise ValueError("Invalid model")
            modes = candidate["account_modes"]
            if any(not key.strip() or key != key.strip() for key in modes):
                raise ValueError("Invalid account identifier")
            changes = {}
            validators = dict(
                soma_policy=validate_soma_policy_patch, dialogue_policy=validate_dialogue_policy,
                proactive_policy=validate_proactive_policy,
                voice_policy=validate_voice_policy, temp_policy=validate_temp_policy,
                llm_policy=validate_llm_policy, backup_policy=validate_backup_policy,
                tts_tuning=validate_tts_tuning, media_tools=_validate_media_tools,
                cost_estimation=validate_cost_estimation,
            )
            for key, value in snapshot.items():
                if value == current[key]:
                    continue
                if key in validators:
                    # Token limits can be hidden by the history sanitizer. Preserve them.
                    value = _preserve_hidden(getattr(self, "_" + key), current[key], value)
                    value = validators[key](value)
                elif key == "group_policies":
                    allowed = (runtime_config.allowed_private_qq if runtime_config is not None
                               else self._allowed_private_qq) or ()
                    if any(p.get("digest_private_qq") and p["digest_private_qq"] not in allowed
                           for p in value.values()):
                        raise ValueError("Invalid digest recipient")
                    # Restore public overrides only. Preserve hidden per-group fields
                    # (e.g. private persona presets) even if the target revision predates them.
                    value = _preserve_hidden(
                        self._group_policies, current["group_policies"], value,
                    )
                elif isinstance(value, dict):
                    value = value.copy()
                changes[key] = value
            if "llm_policy" in changes:
                changes["llm_policy_revision"] = self._llm_policy_revision + 1
            self._write_atomic(self._build_payload() | changes)
            if "backup_policy" in changes:
                self._backup_policy_explicit = True
            if "account_modes" in changes:
                for account in self._account_modes.keys() | modes.keys():
                    self._mode_versions[account] = self._mode_versions.get(account, 0) + 1
            for key, value in changes.items():
                attr = "_multi_bubble_override" if key == "multi_bubble_enabled" else "_" + key
                setattr(self, attr, value)
            if "soma_policy" in changes and self._soma_listener:
                self._soma_listener(self.get_soma_policy())

    def get_memory_backup_policy(self, config: BridgeConfig | None = None) -> dict[str, int]:
        with self._lock:
            return self._memory_backup_policy.copy() or {
                "keep_count": config.long_memory_backup_keep_count if config else 2,
                "max_age_days": config.long_memory_backup_max_age_days if config else 30,
            }

    def set_memory_backup_policy(self, *, keep_count: int, max_age_days: int) -> dict[str, int]:
        validate_memory_backup_policy(keep_count, max_age_days)
        policy = {"keep_count": keep_count, "max_age_days": max_age_days}
        with self._lock:
            self._ensure_loaded_locked()
            self._write_atomic({**self._build_payload(), "memory_backup_policy": policy})
            self._memory_backup_policy = policy
            return policy.copy()

    def get_media_tools(self, config: BridgeConfig) -> dict[str, Any]:
        with self._lock:
            return {
                **{key: getattr(config, key) for key in _MEDIA_FIELDS},
                **self._media_tools,
                "image_gen_provider": config.image_gen_provider,
                "image_gen_configured": bool(config.effective_image_gen_api_key() and config.image_gen_model.strip()),
            }

    def set_media_tools(self, patch: dict[str, Any]) -> dict[str, Any]:
        validated = _validate_media_tools(patch)
        with self._lock:
            self._ensure_loaded_locked()
            candidate = {**self._media_tools, **validated}
            self._write_atomic({**self._build_payload(), "media_tools": candidate})
            self._media_tools = candidate
            return dict(candidate)

    def get_group_policies(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {group_id: dict(overrides) for group_id, overrides in self._group_policies.items()}

    def _group_policy_defaults(self, config: BridgeConfig) -> GroupPolicy:
        media = self.get_media_tools(config)
        return GroupPolicy.from_config(
            config, bilibili_enabled=bool(media["bilibili_enabled"]),
        )

    def get_group_policy_defaults(self, config: BridgeConfig) -> dict[str, Any]:
        return asdict(self._group_policy_defaults(config))

    def resolve_group_policy(self, group_id: str, config: BridgeConfig) -> GroupPolicy:
        defaults = self._group_policy_defaults(config)
        with self._lock:
            overrides = self._group_policies.get(group_id)
            policy = replace(defaults, **overrides) if overrides else defaults
            if policy.persona_preset:
                return replace(policy, persona=self._persona_presets.get(policy.persona_preset, ""))
            return policy

    def claim_digest_day(
        self, account_id: str, group_id: str, day: str, *, trigger_day: str | None = None,
    ) -> bool:
        """Reserve before enqueue so a restart cannot replay an uncertain send."""
        key = f"{account_id}:{group_id}"
        with self._lock:
            self._ensure_loaded_locked()
            # An after-midnight catch-up must not repeat yesterday's report or
            # allow a second automatic trigger on the same local calendar day.
            if self._digest_days.get(key, "") >= day:
                return False
            days = {**self._digest_days, key: trigger_day or day}
            self._write_atomic({**self._build_payload(), "digest_days": days})
            self._digest_days = days
            return True

    def digest_day(self, account_id: str, group_id: str) -> str | None:
        """Return the reserved day so a failed enqueue can restore the previous value."""
        key = f"{account_id}:{group_id}"
        with self._lock:
            return self._digest_days.get(key)

    def release_digest_day(
        self,
        account_id: str,
        group_id: str,
        previous: str | None,
        *,
        expected: str | None = None,
    ) -> bool:
        """Roll back a reservation that never reached the worker queue."""
        key = f"{account_id}:{group_id}"
        with self._lock:
            self._ensure_loaded_locked()
            current = self._digest_days.get(key)
            if expected is not None and current != expected:
                return False
            if current == previous:
                return False
            days = dict(self._digest_days)
            if previous is None:
                days.pop(key, None)
            else:
                days[key] = previous
            payload = self._build_payload()
            if days:
                payload["digest_days"] = days
            else:
                payload.pop("digest_days", None)
            self._write_atomic(payload)
            self._digest_days = days
            return True

    def set_group_policy(
        self, group_id: str, overrides: dict[str, Any], *, allowed_private_qq: frozenset[str] | None = None,
    ) -> None:
        """Replace the group's overrides. An empty object restores inheritance."""
        if not is_group_id(group_id):
            raise ValueError("group_id 必须是非空的 ASCII 数字字符串。")
        if not isinstance(overrides, dict):
            raise ValueError("policy 必须是 JSON 对象。")
        validated = {key: validate_policy_value(key, value) for key, value in overrides.items()}
        recipient = validated.get("digest_private_qq")
        allowed = self._allowed_private_qq if allowed_private_qq is None else allowed_private_qq
        if recipient and (not allowed or recipient not in allowed):
            raise ValueError("请选择私聊白名单中的日报接收 QQ。")
        with self._lock:
            self._ensure_loaded_locked()
            if validated.get("persona_preset"):
                if validated.get("persona") or validated["persona_preset"] not in self._persona_presets:
                    raise ValueError("请选择已有预设，或单独填写本群人设。")
            candidate = dict(self._group_policies)
            if validated:
                candidate[group_id] = validated
            else:
                candidate.pop(group_id, None)
            if candidate == self._group_policies:
                return
            self._write_atomic(self._build_payload(group_policies=candidate))
            self._group_policies = candidate

    def patch_group_policy(
        self,
        group_id: str,
        updates: dict[str, Any],
        *,
        unset: tuple[str, ...] = (),
        allowed_private_qq: frozenset[str] | None = None,
    ) -> dict[str, Any]:
        """Atomically patch selected fields of a group's policy without overwriting other fields."""
        if not is_group_id(group_id):
            raise ValueError("group_id 必须是非空的 ASCII 数字字符串。")
        with self._lock:
            self._ensure_loaded_locked()
            merged = dict(self._group_policies.get(group_id, {}))
            for key in unset:
                merged.pop(key, None)
            merged.update(updates)
            self.set_group_policy(group_id, merged, allowed_private_qq=allowed_private_qq)
            return dict(self._group_policies.get(group_id, {}))

    def reset_group_policy(self, group_id: str) -> None:
        self.set_group_policy(group_id, {})

    def get_mode(self, account_id: str) -> ReplyMode:
        key = str(account_id).strip()
        with self._lock:
            return self._account_modes.get(key, DEFAULT_MODE)

    def get_mode_and_version(self, account_id: str) -> tuple[ReplyMode, int]:
        key = str(account_id).strip()
        with self._lock:
            mode = self._account_modes.get(key, DEFAULT_MODE)
            version = self._mode_versions.get(key, 0)
            return mode, version

    def get_version(self, account_id: str) -> int:
        key = str(account_id).strip()
        with self._lock:
            return self._mode_versions.get(key, 0)

    def get_persona(self) -> str:
        with self._lock:
            return self._persona

    def get_occasional_voice_prob(self) -> float:
        with self._lock:
            return self._occasional_voice_prob

    def get_voice_language(self) -> VoiceLanguage:
        with self._lock:
            return self._voice_language

    def get_sticker_enabled(self) -> bool:
        with self._lock:
            return self._sticker_enabled

    def get_sticker_prob(self) -> float:
        with self._lock:
            return self._sticker_prob

    def get_multi_bubble_enabled(self) -> bool:
        with self._lock:
            if self._multi_bubble_override is None:
                return self._default_multi_bubble_enabled
            return self._multi_bubble_override

    def snapshot(self) -> dict[str, ReplyMode]:
        with self._lock:
            return dict(self._account_modes)

    def set_mode(
        self,
        account_id: str,
        mode: str,
        *,
        active_account_id: str | None = None,
        occasional_voice_prob: float | None = None,
        voice_language: str | None = None,
        multi_bubble_enabled: bool | None = None,
    ) -> tuple[ReplyMode, int]:
        key = str(account_id).strip()
        if not key:
            raise ValueError("account_id must not be empty.")
        if mode not in VALID_MODES:
            allowed = ", ".join(sorted(VALID_MODES))
            raise ValueError(f"Only ({allowed}) are allowed, got {mode!r}.")

        if occasional_voice_prob is not None:
            if isinstance(occasional_voice_prob, bool) or not isinstance(occasional_voice_prob, (int, float)):
                raise ValueError("occasional_voice_prob must be between 0.0 and 1.0.")
            try:
                prob = float(occasional_voice_prob)
            except OverflowError:
                raise ValueError("occasional_voice_prob must be between 0.0 and 1.0.") from None
            if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
                raise ValueError("occasional_voice_prob must be between 0.0 and 1.0.")
        else:
            prob = None

        if voice_language is not None:
            vlang = voice_language.strip().lower()
            if vlang not in VALID_VOICE_LANGUAGES:
                raise ValueError(f"voice_language must be 'same' or 'ja', got {voice_language!r}.")
        else:
            vlang = None

        if multi_bubble_enabled is not None and not isinstance(multi_bubble_enabled, bool):
            raise ValueError("multi_bubble_enabled must be a boolean.")

        with self._lock:
            if active_account_id is not None and str(active_account_id).strip() != key:
                raise AccountMismatchError(
                    f"Active account changed to {active_account_id!r}; refresh before saving {key!r}."
                )

            self._ensure_loaded_locked()
            candidate_modes = dict(self._account_modes)
            candidate_modes[key] = cast(ReplyMode, mode)
            candidate_prob = (
                self._occasional_voice_prob if prob is None else round(prob, 3)
            )
            candidate_vlang = (
                self._voice_language if vlang is None else cast(VoiceLanguage, vlang)
            )
            candidate_multi_bubble = (
                self._multi_bubble_override
                if multi_bubble_enabled is None
                else multi_bubble_enabled
            )

            # Atomic persistence BEFORE updating in-memory state.
            self._write_atomic(
                self._build_payload(
                    account_modes=candidate_modes,
                    occasional_voice_prob=candidate_prob,
                    voice_language=candidate_vlang,
                    multi_bubble_enabled=candidate_multi_bubble,
                )
            )

            self._account_modes = candidate_modes
            self._occasional_voice_prob = candidate_prob
            self._voice_language = candidate_vlang
            self._multi_bubble_override = candidate_multi_bubble
            new_version = self._mode_versions.get(key, 0) + 1
            self._mode_versions[key] = new_version
            return cast(ReplyMode, mode), new_version

    def get_voice_policy(self, config: BridgeConfig | None = None) -> dict[str, Any]:
        with self._lock:
            return merge_voice_policy(voice_policy_defaults(config), self._voice_policy)

    def set_voice_policy(self, patch: dict[str, Any]) -> dict[str, Any]:
        validated = validate_voice_policy(patch)
        with self._lock:
            self._ensure_loaded_locked()
            candidate = merge_voice_policy(self._voice_policy, validated)
            self._write_atomic({**self._build_payload(), "voice_policy": candidate})
            self._voice_policy = candidate
            return self.get_voice_policy()

    def get_proactive_policy(self) -> dict[str, Any]:
        with self._lock:
            return merge_proactive_policy(self._proactive_policy)

    def set_proactive_policy(self, patch: dict[str, Any]) -> dict[str, Any]:
        validated = validate_proactive_policy(patch)
        with self._lock:
            self._ensure_loaded_locked()
            policy = merge_proactive_policy(self._proactive_policy, validated)
            self._write_atomic({**self._build_payload(), "proactive_policy": policy})
            self._proactive_policy = policy
            return merge_proactive_policy(policy)

    def reset_proactive_policy(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_loaded_locked()
            payload = self._build_payload()
            payload.pop("proactive_policy", None)
            self._write_atomic(payload)
            self._proactive_policy = {}
            return proactive_policy_defaults()

    def set_proactive_paused(self, paused: bool) -> dict[str, Any]:
        return self.set_proactive_policy({"paused": paused})

    def get_dialogue_policy(self) -> dict[str, Any]:
        with self._lock:
            return merge_dialogue_policy(dialogue_policy_defaults(), self._dialogue_policy)

    def set_dialogue_policy(self, patch: Any = None, *, reset: bool = False) -> dict[str, Any]:
        reset_requested = reset or patch is None or patch == "reset"
        if isinstance(patch, dict) and (not patch or patch == {"reset": True}):
            reset_requested = True
        if reset_requested:
            with self._lock:
                self._ensure_loaded_locked()
                self._write_atomic(self._build_payload(dialogue_policy={}))
                self._dialogue_policy = {}
                return self.get_dialogue_policy()
        validated = validate_dialogue_policy(patch)
        with self._lock:
            self._ensure_loaded_locked()
            candidate = {**self._dialogue_policy, **validated}
            self._write_atomic(self._build_payload(dialogue_policy=candidate))
            self._dialogue_policy = candidate
            return self.get_dialogue_policy()

    def reset_dialogue_policy(self) -> dict[str, Any]:
        return self.set_dialogue_policy(reset=True)

    def get_temp_policy(self, config: BridgeConfig | None = None) -> dict[str, Any]:
        with self._lock:
            return merge_temp_policy(temp_policy_defaults(config), self._temp_policy)

    def set_temp_policy(self, patch: dict[str, Any]) -> dict[str, Any]:
        validated = validate_temp_policy(patch)
        with self._lock:
            self._ensure_loaded_locked()
            candidate = merge_temp_policy(self._temp_policy, validated)
            self._write_atomic({**self._build_payload(), "temp_policy": candidate})
            self._temp_policy = candidate
            return self.get_temp_policy()

    def get_tts_tuning(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._tts_tuning)

    def set_tts_tuning(self, tuning: dict[str, Any]) -> None:
        validated = validate_tts_tuning(tuning)
        with self._lock:
            self._ensure_loaded_locked()
            self._write_atomic(self._build_payload(tts_tuning=validated))
            self._tts_tuning = validated

    def resolve_stable_persona_id(self, group_id: int | str | None = None) -> tuple[str, str]:
        with self._lock:
            if group_id is not None:
                policy = self._group_policies.get(str(group_id), {})
                name = policy.get("persona_preset")
                if name in self._persona_preset_ids:
                    return "preset:" + self._persona_preset_ids[name], name
                if policy.get("persona"):
                    return f"group:{group_id}", f"群 {group_id} 专属人设"
            for name, stable in self._persona_preset_ids.items():
                if self._active_persona_id == "preset:" + stable:
                    return self._active_persona_id, name
            return "default", "默认角色"

    def list_stable_personas(self) -> list[dict[str, str]]:
        with self._lock:
            labels = {"default": "默认角色"}
            labels.update(("preset:" + stable, name) for name, stable in self._persona_preset_ids.items())
            labels.update(self.resolve_stable_persona_id(gid) for gid, policy in self._group_policies.items()
                          if policy.get("persona"))
            return [dict(persona_id=key, label=value) for key, value in labels.items()]

    def get_persona_presets(self) -> dict[str, str]:
        with self._lock:
            return dict(self._persona_presets)

    def save_persona_preset(self, name: str, persona: str) -> None:
        key = _preset_name(name)
        text = _persona_text(persona)
        with self._lock:
            self._ensure_loaded_locked()
            candidate = self._persona_presets | {key: text}
            if len(candidate) > 20:
                raise ValueError("最多保存 20 套人设预设。")
            ids = self._persona_preset_ids.copy()
            if key not in ids:
                stable = "p_" + secrets.token_hex(4)
                while stable in ids.values():
                    stable = "p_" + secrets.token_hex(4)
                ids[key] = stable
            self._write_atomic(self._build_payload(persona_presets=candidate) | {"persona_preset_ids": ids})
            self._persona_preset_ids = ids
            self._persona_presets = candidate

    def delete_persona_preset(self, name: str) -> None:
        key = _preset_name(name)
        with self._lock:
            self._ensure_loaded_locked()
            candidate = self._persona_presets.copy()
            if candidate.pop(key, None) is None:
                raise ValueError("人设预设不存在。")
            # Unbind in the same write so reusing the name cannot reactivate old bindings.
            policies = self.get_group_policies()
            for group_id, policy in list(policies.items()):
                if policy.get("persona_preset") == key:
                    del policy["persona_preset"]
                    if not policy:
                        del policies[group_id]
            ids = self._persona_preset_ids.copy()
            deleted = "preset:" + ids.pop(key)
            active = "default" if deleted == self._active_persona_id else self._active_persona_id
            self._write_atomic(self._build_payload(persona_presets=candidate, group_policies=policies)
                               | {"persona_preset_ids": ids, "active_persona_id": active})
            self._persona_preset_ids, self._active_persona_id = ids, active
            self._persona_presets = candidate
            self._group_policies = policies

    def apply_persona_preset(self, name: str) -> str:
        key = _preset_name(name)
        with self._lock:
            self._ensure_loaded_locked()
            if key not in self._persona_presets:
                raise ValueError("人设预设不存在。")
            return self._save_persona(self._persona_presets[key], "preset:" + self._persona_preset_ids[key])

    def _save_persona(self, text, active):
        self._write_atomic(self._build_payload(persona=text) | {"active_persona_id": active})
        self._persona, self._active_persona_id = text, active
        return text

    def set_persona(self, persona: str) -> str:
        cleaned = _persona_text(persona)

        with self._lock:
            self._ensure_loaded_locked()
            return self._save_persona(cleaned, "default")

    def set_sticker_settings(
        self,
        *,
        enabled: bool | None = None,
        prob: float | None = None,
    ) -> tuple[bool, float]:
        if prob is not None:
            if isinstance(prob, bool) or not isinstance(prob, (int, float)):
                raise ValueError("sticker_prob 必须在 0.0 到 1.0 之间。")
            try:
                prob_val = float(prob)
            except OverflowError:
                raise ValueError("sticker_prob 必须在 0.0 到 1.0 之间。") from None
            if not math.isfinite(prob_val) or not (0.0 <= prob_val <= 1.0):
                raise ValueError("sticker_prob 必须在 0.0 到 1.0 之间。")
        else:
            prob_val = None

        with self._lock:
            self._ensure_loaded_locked()
            new_enabled = self._sticker_enabled if enabled is None else bool(enabled)
            new_prob = self._sticker_prob if prob_val is None else round(prob_val, 3)
            self._write_atomic(
                self._build_payload(
                    sticker_enabled=new_enabled,
                    sticker_prob=new_prob,
                )
            )
            self._sticker_enabled = new_enabled
            self._sticker_prob = new_prob
            return new_enabled, new_prob

    def get_agy_model_override(self) -> str:
        with self._lock:
            return self._agy_model

    def get_agy_model(self, default: str = "") -> str:
        with self._lock:
            return self._agy_model or default.strip()

    def set_agy_model(self, model: str) -> str:
        cleaned = validate_agy_model(model)
        with self._lock:
            self._ensure_loaded_locked()
            self._write_atomic(self._build_payload(agy_model=cleaned))
            self._agy_model = cleaned
            return cleaned

    def get_llm_policy(self) -> dict[str, Any]:
        return self.get_llm_policy_and_revision()[0]

    def get_cost_estimation(self) -> dict[str, Any]:
        with self._lock:
            return validate_cost_estimation(self._cost_estimation)

    def set_cost_estimation(self, policy: dict[str, Any]) -> dict[str, Any]:
        cleaned = validate_cost_estimation(policy)
        with self._lock:
            self._ensure_loaded_locked()
            self._write_atomic({**self._build_payload(), "cost_estimation": cleaned})
            self._cost_estimation = cleaned
            return self.get_cost_estimation()

    def get_llm_policy_and_revision(self) -> tuple[dict[str, Any], int]:
        with self._lock:
            return validate_llm_policy(self._llm_policy), self._llm_policy_revision

    @property
    def llm_policy_revision(self) -> int:
        with self._lock:
            return self._llm_policy_revision

    def set_llm_policy(self, policy: dict[str, Any], *, revision: int) -> int:
        cleaned = validate_llm_policy(policy)
        if type(revision) is not int or revision < 0:
            raise ValueError("Invalid LLM policy revision")
        with self._lock:
            self._ensure_loaded_locked()
            if revision != self._llm_policy_revision:
                raise LLMPolicyConflictError("LLM policy changed")
            next_revision = revision + 1
            payload = self._build_payload()
            payload.update(llm_policy=cleaned, llm_policy_revision=next_revision)
            self._write_atomic(payload)
            self._llm_policy = cleaned
            self._llm_policy_revision = next_revision
            return next_revision

    def _build_payload(
        self,
        *,
        account_modes: dict[str, ReplyMode] | None = None,
        persona: str | None = None,
        occasional_voice_prob: float | None = None,
        voice_language: VoiceLanguage | None = None,
        sticker_enabled: bool | None = None,
        sticker_prob: float | None = None,
        multi_bubble_enabled: bool | None = None,
        group_policies: dict[str, dict[str, Any]] | None = None,
        tts_tuning: dict[str, Any] | None = None,
        persona_presets: dict[str, str] | None = None,
        agy_model: str | None = None,
        dialogue_policy: dict[str, Any] | None = None,
        preserve_corrupt_rollout: bool = True,
    ) -> dict[str, Any]:
        if occasional_voice_prob is None:
            occasional_voice_prob = self._occasional_voice_prob
        eff_enabled = self._sticker_enabled if sticker_enabled is None else sticker_enabled
        eff_prob = self._sticker_prob if sticker_prob is None else sticker_prob
        eff_multi_bubble = (
            self._multi_bubble_override if multi_bubble_enabled is None else multi_bubble_enabled
        )
        policies = self._group_policies if group_policies is None else group_policies
        tuning = self._tts_tuning if tts_tuning is None else tts_tuning
        presets = self._persona_presets if persona_presets is None else persona_presets
        eff_agy_model = self._agy_model if agy_model is None else agy_model
        eff_dialogue_policy = (
            self._dialogue_policy if dialogue_policy is None else dialogue_policy
        )
        return {
            "account_modes": self._account_modes if account_modes is None else account_modes,
            "occasional_voice_prob": round(occasional_voice_prob, 3),
            "voice_language": self._voice_language if voice_language is None else voice_language,
            "sticker_enabled": eff_enabled,
            "sticker_prob": round(eff_prob, 3),
            "persona": self._persona if persona is None else persona,
            **({"multi_bubble_enabled": eff_multi_bubble} if eff_multi_bubble is not None else {}),
            **({"agy_model": eff_agy_model} if eff_agy_model else {}),
            **({"llm_policy": self._llm_policy, "llm_policy_revision": self._llm_policy_revision}
               if self._llm_policy or self._llm_policy_revision else {}),
            **({"tts_tuning": tuning} if tuning else {}),
            **({"voice_policy": self._voice_policy} if self._voice_policy else {}),
            **({"temp_policy": self._temp_policy} if self._temp_policy else {}),
            **({"proactive_policy": self._proactive_policy} if self._proactive_policy else {}),
            **({"dialogue_policy": eff_dialogue_policy} if eff_dialogue_policy else {}),
            **({"soma_policy": self._soma_policy} if self._soma_policy else {}),
            **(
                {"soma_rollout": copy.deepcopy(self._soma_rollout_raw)}
                if (preserve_corrupt_rollout and self._soma_rollout_raw is not _NO_RAW_ROLLOUT)
                else (
                    {"soma_rollout": {"accounts": copy.deepcopy(self._soma_rollout["accounts"])}}
                    if (not self._soma_rollout.get("_invalid") and self._soma_rollout.get("accounts"))
                    else {}
                )
            ),
            **({"persona_preset_ids": self._persona_preset_ids,
                "active_persona_id": self._active_persona_id} if presets else {}),
            **({"persona_presets": presets} if presets else {}),
            **({"digest_days": self._digest_days} if self._digest_days else {}),
            **({"media_tools": self._media_tools} if self._media_tools else {}),
            **({"backup_policy": self._backup_policy} if self._backup_policy_explicit else {}),
            **({"memory_backup_policy": self._memory_backup_policy} if self._memory_backup_policy else {}),
            **({"cost_estimation": self._cost_estimation}
               if self._cost_estimation != cost_estimation_defaults() else {}),
            **({"group_policies": policies} if policies else {}),
        }

    def _write_atomic(self, payload_obj: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(payload_obj, ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self._path.name}.",
            suffix=".tmp",
            dir=str(self._path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self._path)
            self._retry_load = False
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise
