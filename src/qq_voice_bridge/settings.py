from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

from ._group_policy import GroupPolicy, is_group_id, validate_policy_value
from .config import DEFAULT_PERSONA, BridgeConfig
from .models import ReplyMode, VoiceLanguage

logger = logging.getLogger(__name__)

VALID_MODES: frozenset[str] = frozenset({"text", "voice", "both", "text_mostly"})
VALID_VOICE_LANGUAGES: frozenset[str] = frozenset({"same", "ja"})
DEFAULT_MODE: ReplyMode = "text"
DEFAULT_VOICE_LANGUAGE: VoiceLanguage = "same"


class AccountMismatchError(RuntimeError):
    """Raised when saving a mode for an account that is no longer active."""


class AccountSettingsStore:
    """Persists account reply settings and per-group policies atomically."""

    def __init__(
        self,
        settings_path: Path,
        *,
        default_persona: str = DEFAULT_PERSONA,
        default_voice_prob: float = 0.25,
        default_voice_language: str = DEFAULT_VOICE_LANGUAGE,
        default_sticker_enabled: bool = True,
        default_sticker_prob: float = 0.25,
    ) -> None:
        self._path = settings_path
        self._lock = threading.RLock()
        self._account_modes: dict[str, ReplyMode] = {}
        self._group_policies: dict[str, dict[str, Any]] = {}
        self._mode_versions: dict[str, int] = {}
        self._persona: str = default_persona
        self._occasional_voice_prob: float = default_voice_prob
        self._voice_language: VoiceLanguage = (
            cast(VoiceLanguage, default_voice_language)
            if default_voice_language in VALID_VOICE_LANGUAGES
            else DEFAULT_VOICE_LANGUAGE
        )
        self._sticker_enabled: bool = default_sticker_enabled
        self._sticker_prob: float = default_sticker_prob
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> bool:
        """Return False when I/O prevents reading the settings baseline."""
        with self._lock:
            self._retry_load = False
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return True
            except OSError as exc:
                self._retry_load = True
                logger.warning("Cannot read settings %s; blocking writes until recovery: %s", self._path, exc)
                return False
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._retry_load = True
                logger.warning(
                    "Failed to load settings file %s (%s); falling back to defaults.",
                    self._path,
                    exc,
                )
                self._account_modes = {}
                self._group_policies = {}
                return True
            if not isinstance(raw, dict):
                self._retry_load = True
                logger.warning(
                    "Settings JSON root in %s must be an object; falling back to defaults.",
                    self._path,
                )
                self._account_modes = {}
                self._group_policies = {}
                return True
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
            self._group_policies = self._parse_group_policies(raw.get("group_policies", {}))

            saved_persona = raw.get("persona")
            if isinstance(saved_persona, str) and saved_persona.strip():
                self._persona = saved_persona.strip()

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
            return True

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
            for field, value in overrides.items():
                try:
                    parsed[field] = validate_policy_value(field, value)
                except ValueError as exc:
                    logger.warning("Ignoring invalid group policy for %r in %s: %s", group_id, self._path, exc)
            if parsed:
                policies[group_id] = parsed
        return policies

    def get_group_policies(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {group_id: dict(overrides) for group_id, overrides in self._group_policies.items()}

    @staticmethod
    def get_group_policy_defaults(config: BridgeConfig) -> dict[str, Any]:
        return asdict(GroupPolicy.from_config(config))

    def resolve_group_policy(self, group_id: str, config: BridgeConfig) -> GroupPolicy:
        defaults = GroupPolicy.from_config(config)
        with self._lock:
            overrides = self._group_policies.get(group_id)
            return replace(defaults, **overrides) if overrides else defaults

    def set_group_policy(self, group_id: str, overrides: dict[str, Any]) -> None:
        """Replace the group's overrides. An empty object restores inheritance."""
        if not is_group_id(group_id):
            raise ValueError("group_id 必须是非空的 ASCII 数字字符串。")
        if not isinstance(overrides, dict):
            raise ValueError("policy 必须是 JSON 对象。")
        validated = {key: validate_policy_value(key, value) for key, value in overrides.items()}
        with self._lock:
            self._ensure_loaded_locked()
            candidate = dict(self._group_policies)
            if validated:
                candidate[group_id] = validated
            else:
                candidate.pop(group_id, None)
            if candidate == self._group_policies:
                return
            self._write_atomic(
                self._build_payload(
                    account_modes=self._account_modes,
                    persona=self._persona,
                    occasional_voice_prob=self._occasional_voice_prob,
                    voice_language=self._voice_language,
                    group_policies=candidate,
                )
            )
            self._group_policies = candidate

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
    ) -> tuple[ReplyMode, int]:
        key = str(account_id).strip()
        if not key:
            raise ValueError("account_id must not be empty.")
        if mode not in VALID_MODES:
            allowed = ", ".join(sorted(VALID_MODES))
            raise ValueError(f"Only ({allowed}) are allowed, got {mode!r}.")

        if occasional_voice_prob is not None:
            prob = float(occasional_voice_prob)
            if not (0.0 <= prob <= 1.0):
                raise ValueError("occasional_voice_prob must be between 0.0 and 1.0.")
        else:
            prob = None

        if voice_language is not None:
            vlang = voice_language.strip().lower()
            if vlang not in VALID_VOICE_LANGUAGES:
                raise ValueError(f"voice_language must be 'same' or 'ja', got {voice_language!r}.")
        else:
            vlang = None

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

            # Atomic persistence BEFORE updating in-memory state.
            self._write_atomic(
                self._build_payload(
                    account_modes=candidate_modes,
                    persona=self._persona,
                    occasional_voice_prob=candidate_prob,
                    voice_language=candidate_vlang,
                )
            )

            self._account_modes = candidate_modes
            self._occasional_voice_prob = candidate_prob
            self._voice_language = candidate_vlang
            new_version = self._mode_versions.get(key, 0) + 1
            self._mode_versions[key] = new_version
            return cast(ReplyMode, mode), new_version

    def set_persona(self, persona: str) -> str:
        cleaned = persona.strip()
        if not cleaned:
            raise ValueError("人设提示词不能为空。")
        if len(cleaned) > 2000:
            raise ValueError("人设提示词长度不能超过 2000 字。")

        with self._lock:
            self._ensure_loaded_locked()
            self._write_atomic(
                self._build_payload(
                    account_modes=self._account_modes,
                    persona=cleaned,
                    occasional_voice_prob=self._occasional_voice_prob,
                    voice_language=self._voice_language,
                )
            )
            self._persona = cleaned
            return cleaned

    def set_sticker_settings(
        self,
        *,
        enabled: bool | None = None,
        prob: float | None = None,
    ) -> tuple[bool, float]:
        if prob is not None:
            prob_val = float(prob)
            if not (0.0 <= prob_val <= 1.0):
                raise ValueError("sticker_prob 必须在 0.0 到 1.0 之间。")
        else:
            prob_val = None

        with self._lock:
            self._ensure_loaded_locked()
            new_enabled = self._sticker_enabled if enabled is None else bool(enabled)
            new_prob = self._sticker_prob if prob_val is None else round(prob_val, 3)
            self._write_atomic(
                self._build_payload(
                    account_modes=self._account_modes,
                    persona=self._persona,
                    occasional_voice_prob=self._occasional_voice_prob,
                    voice_language=self._voice_language,
                    sticker_enabled=new_enabled,
                    sticker_prob=new_prob,
                )
            )
            self._sticker_enabled = new_enabled
            self._sticker_prob = new_prob
            return new_enabled, new_prob

    def _build_payload(
        self,
        *,
        account_modes: dict[str, ReplyMode],
        persona: str,
        occasional_voice_prob: float,
        voice_language: VoiceLanguage,
        sticker_enabled: bool | None = None,
        sticker_prob: float | None = None,
        group_policies: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        eff_enabled = self._sticker_enabled if sticker_enabled is None else sticker_enabled
        eff_prob = self._sticker_prob if sticker_prob is None else sticker_prob
        policies = self._group_policies if group_policies is None else group_policies
        return {
            "account_modes": account_modes,
            "occasional_voice_prob": round(occasional_voice_prob, 3),
            "voice_language": voice_language,
            "sticker_enabled": eff_enabled,
            "sticker_prob": round(eff_prob, 3),
            "persona": persona,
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
