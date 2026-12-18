"""Validation and configuration defaults for per-group reply policies."""
from __future__ import annotations

import math
import re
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
    digest_enabled: bool = False
    digest_time: str = "23:00"
    digest_target: str = "group"
    digest_private_qq: str = ""
    digest_min_msgs: int = 15
    llm_route: str = "default"
    long_memory_enabled: bool = False
    bilibili_enabled: bool = True
    image_gen_enabled: bool = False

    @classmethod
    def from_config(
        cls, config: BridgeConfig, *, bilibili_enabled: bool | None = None,
    ) -> GroupPolicy:
        return cls(
            muted=False,
            bilibili_enabled=(
                config.bilibili_enabled if bilibili_enabled is None else bool(bilibili_enabled)
            ),
            image_gen_enabled=False,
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
    "bilibili_enabled", "image_gen_enabled",
    "digest_enabled", "long_memory_enabled",
    "muted", "keyword_enabled", "chime_enabled", "repeat_enabled", "poke_enabled", "summary_enabled",
}
_COOLDOWN_FIELDS = {
    "chime_cooldown_sec", "other_cooldown_sec", "vip_cooldown_sec", "repeat_cooldown_sec",
}


def is_group_id(value: object) -> bool:
    return isinstance(value, str) and value.isascii() and value.isdigit()


def validate_policy_value(field: str, value: Any) -> bool | int | float | str:
    if field == "llm_route":
        if value in ("default", "agy"):
            return value
        raise ValueError("模型路由必须为 default 或 agy。")
    if field == "digest_time":
        if isinstance(value, str) and re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
            return value
        raise ValueError("日报时间必须为 00:00 到 23:59。")
    if field == "digest_target":
        if value in ("group", "private"):
            return value
        raise ValueError("日报投递方式无效。")
    if field == "digest_private_qq":
        if value == "" or is_group_id(value):
            return value
        raise ValueError("日报接收 QQ 必须为空或纯数字。")
    if field == "digest_min_msgs":
        if type(value) is int and 1 <= value <= 500:
            return value
        raise ValueError("日报消息门槛必须是 1 到 500 的整数。")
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
