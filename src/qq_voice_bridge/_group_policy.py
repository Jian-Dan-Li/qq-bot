"""Validation and configuration defaults for per-group reply policies."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .config import BridgeConfig


@dataclass(frozen=True)
class GroupPolicy:
    muted: bool
    keyword_enabled: bool
    chime_enabled: bool
    chime_cooldown_sec: float
    chime_prob: float
    chime_min_msgs: int
    other_cooldown_sec: float
    vip_cooldown_sec: float
    repeat_enabled: bool
    repeat_cooldown_sec: float
    poke_enabled: bool
    summary_enabled: bool
    persona: str = ""
    persona_preset: str = ""

    @classmethod
    def from_config(cls, config: BridgeConfig) -> GroupPolicy:
        return cls(
            muted=False,
            keyword_enabled=True,
            chime_enabled=config.group_chime_enabled,
            chime_cooldown_sec=config.group_chime_cooldown_sec,
            chime_prob=config.group_chime_prob,
            chime_min_msgs=config.group_chime_min_msgs,
            other_cooldown_sec=config.group_other_cooldown_sec,
            vip_cooldown_sec=config.group_cooldown_sec,
            repeat_enabled=config.group_repeat_enabled,
            repeat_cooldown_sec=config.group_repeat_cooldown_sec,
            poke_enabled=config.poke_enabled,
            summary_enabled=config.group_summary_enabled,
        )


_BOOLEAN_FIELDS = {
    "muted", "keyword_enabled", "chime_enabled", "repeat_enabled", "poke_enabled", "summary_enabled",
}
_COOLDOWN_FIELDS = {
    "chime_cooldown_sec", "other_cooldown_sec", "vip_cooldown_sec", "repeat_cooldown_sec",
}


def is_group_id(value: object) -> bool:
    return isinstance(value, str) and value.isascii() and value.isdigit()


def validate_policy_value(field: str, value: Any) -> bool | int | float | str:
    if field in {"persona", "persona_preset"}:
        limit = 32 if field == "persona_preset" else 2000
        if not isinstance(value, str) or len(value.strip()) > limit:
            raise ValueError(f"{field} 必须是最多 {limit} 字的字符串。")
        value.encode("utf-8")
        return value.strip()
    if field in _BOOLEAN_FIELDS:
        if isinstance(value, bool):
            return value
        raise ValueError(f"{field} 必须是布尔值。")
    if field == "chime_min_msgs":
        if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
            return value
        raise ValueError(f"{field} 必须是大于等于 1 的整数。")
    if field in _COOLDOWN_FIELDS or field == "chime_prob":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            maximum = 1.0 if field == "chime_prob" else float("inf")
            if 0 <= value <= maximum:
                try:
                    if math.isfinite(value):
                        return float(value)
                except OverflowError:
                    pass
        limit = "介于 0 和 1 之间" if field == "chime_prob" else "大于等于 0"
        raise ValueError(f"{field} 必须是{limit}的有限数值。")
    raise ValueError(f"未知的分群策略字段 {field!r}。")
