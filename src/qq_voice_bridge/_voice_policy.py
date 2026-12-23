"""Validation and per-chat delivery limits for optional automatic voice replies."""

from __future__ import annotations

import math
import re
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

_RUNTIME_DEFAULTS = {
    "max_concurrency": 2, "max_queue": 4, "timeout_sec": 60.0, "fallback_to_text": True,
    "warmup_enabled": False, "circuit_failure_threshold": 3, "circuit_cooldown_sec": 60.0,
}
_CHAT_DEFAULTS = {
    "private": dict(max_chars=160, cooldown_sec=10.0, max_per_window=4, window_sec=120.0,
                    max_consecutive=2, skip_code_formula_url=True),
    "group": dict(max_chars=100, cooldown_sec=30.0, max_per_window=2, window_sec=180.0,
                  max_consecutive=1, skip_code_formula_url=True),
}
_COMPLEX_REPLY = re.compile(
    r"`|~~~|(?<![A-Za-z0-9])(?:https?://|www\.)|\[[^\]\n]+\]\([^)]+\)|"
    r"\$\$[\s\S]+?\$\$|\$[^\n$]+\$|\\(?:\(|\[|begin\{|frac\{|sqrt\{)|"
    r"(?<!\w)[A-Za-z]\s*=\s*[^\n，。]+|[\w)]\s*\^\s*\d|"
    r"^\s*\|?.*\|\s*:?-{3,}.*$|^\s*\|[^\n]+\|\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def voice_policy_defaults(config=None) -> dict[str, Any]:
    return {
        **{key: getattr(config, f"tts_{key}", value) for key, value in _RUNTIME_DEFAULTS.items()},
        "smart_strategy_enabled": False,
        **{key: value.copy() for key, value in _CHAT_DEFAULTS.items()},
    }


def merge_voice_policy(base: dict, patch: dict) -> dict:
    result = {**base, **patch}
    for scope in _CHAT_DEFAULTS:
        if scope in patch:
            result[scope] = {**base.get(scope, {}), **patch[scope]}
    return result


def validate_voice_policy(patch: Any) -> dict:
    if not isinstance(patch, dict) or patch.keys() - voice_policy_defaults().keys():
        raise ValueError("语音策略字段无效。")
    return {
        key: _validate_chat_rule(value) if key in _CHAT_DEFAULTS else _validate_field(key, value)
        for key, value in patch.items()
    }


def _validate_chat_rule(patch):
    if not isinstance(patch, dict) or patch.keys() - _CHAT_DEFAULTS["private"].keys():
        raise ValueError("会话语音策略字段无效。")
    return {key: _validate_field(key, value) for key, value in patch.items()}


def _validate_field(key, value):
    integers = {
        "max_concurrency": (1, 16), "max_queue": (0, 64), "circuit_failure_threshold": (1, 100),
        "max_chars": (1, 5000), "max_per_window": (1, 100), "max_consecutive": (1, 100),
    }
    seconds = {"circuit_cooldown_sec": (0, 86400), "cooldown_sec": (0, 3600), "window_sec": (1, 3600)}
    if key in integers:
        low, high = integers[key]
        valid = type(value) is int and low <= value <= high
    elif key in seconds:
        low, high = seconds[key]
        valid = type(value) in (float, int) and low <= value <= high and math.isfinite(value)
    elif key == "timeout_sec":
        valid = type(value) in (float, int) and 0 < value <= 1e9 and math.isfinite(value)
    else:
        valid = type(value) is bool
    if not valid:
        raise ValueError(f"{key} 设置无效。")
    return value


@dataclass
class _ChatVoiceHistory:
    sent_at: deque[float] = field(default_factory=lambda: deque(maxlen=100))
    streak: int = 0


class VoiceDeliveryHistory:
    def __init__(self, *, capacity: int = 512):
        self._capacity = capacity
        self._chats: OrderedDict[tuple[str, str], _ChatVoiceHistory] = OrderedDict()

    def skip_reason(self, key, rule, text: str, *, now: float) -> str:
        if len(text.strip()) > rule["max_chars"]:
            return "voice_length"
        if rule["skip_code_formula_url"] and _COMPLEX_REPLY.search(text):
            return "voice_content"
        history = self._chats.get(key)
        if history is None:
            return ""
        if history.sent_at and now - history.sent_at[-1] < rule["cooldown_sec"]:
            return "voice_cooldown"
        window = rule["max_per_window"]
        if len(history.sent_at) >= window and now - history.sent_at[-window] < rule["window_sec"]:
            return "voice_rate"
        if history.streak >= rule["max_consecutive"]:
            return "voice_streak"
        return ""

    def record(self, key, *, voice: bool, now: float) -> None:
        history = self._chats.get(key)
        if history is None:
            if not voice:
                return
            history = self._chats[key] = _ChatVoiceHistory()
        self._chats.move_to_end(key)
        if voice:
            history.sent_at.append(now)
            history.streak += 1
        else:
            history.streak = 0
        if len(self._chats) > self._capacity:
            self._chats.popitem(last=False)
