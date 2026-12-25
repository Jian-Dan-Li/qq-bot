"""Immutable state at the simulation boundary."""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Mapping

EMOTIONS = tuple("平静 开心 兴奋 满足 低落 焦虑 生气 委屈 无聊 疲倦".split())
ACTIVITIES = tuple("起床 早餐 学习 工作 休息 午饭 午休 娱乐 晚饭 准备睡觉 睡眠".split())
EVENT_TYPES = ("simulated", "system", "planned")
# Closed, redacted vocabulary of expression influences (S17). No raw numbers,
# internal field names, or conversation content ever enter this field.
EXPRESSION_FACTORS = frozenset("""
    serious_tech caring sleepy low_social_energy hungry
    mood low_stability curious concise reserved
    relation_acquaintance relation_warming relation_casual
    relation_close relation_familiar relation_bonded
""".split())


def number(value, low=-1e15, high=1e15, *, integer=False):
    if (type(value) not in ((int,) if integer else (float, int))
            or not low <= value <= high or not math.isfinite(value)):
        raise ValueError("Invalid numeric value")
    return value


def label(key):
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def _percent(state, names):
    for name in names.split():
        number(getattr(state, name), 0, 100)


@dataclass(frozen=True)
class SomaScope:
    account_id: str
    persona_id: str
    chat_key: str = ""
    sender_id: str = ""
    chat_type: str = "private"

    def __post_init__(self):
        if self.chat_type not in ("private", "group"):
            raise ValueError("Invalid chat type")
        for key in (*self.persona_key, self.sender_id, self.chat_key):
            if not isinstance(key, str) or len(key) > 256 or "\0" in key:
                raise ValueError("Invalid scope")
        if not all(self.persona_key) or ":" in self.sender_id:
            raise ValueError("Invalid identifier")
        if ":" in self.chat_key and (not self.chat_key.startswith(self.chat_type + ":")
                                     or self.chat_key.count(":") != 1):
            raise ValueError("Inconsistent scope")

    @property
    def persona_key(self):
        return self.account_id, self.persona_id

    @property
    def scope_key(self):
        key = self.chat_key.removeprefix(self.chat_type + ":")
        if self.chat_type == "private":
            key = key or self.sender_id
        return f"{self.chat_type}:{key}" if key else ""

    @property
    def target_key(self):
        if self.chat_type == "group":
            return f"{self.scope_key}:user:{self.sender_id}" if self.sender_id and self.scope_key else ""
        return self.scope_key


@dataclass(frozen=True)
class BodyState:
    energy: float = 80
    sleepiness: float = 15
    sleep_debt: float = 0
    fatigue: float = 15
    hunger: float = 25
    thirst: float = 20
    stress: float = 20
    comfort: float = 75
    social_energy: float = 80
    asleep: bool = False
    updated_at: float = 0

    def __post_init__(self):
        _percent(self, "energy sleepiness fatigue hunger thirst stress comfort social_energy")
        number(self.sleep_debt, 0, 24)
        number(self.updated_at)
        if type(self.asleep) is not bool:
            raise ValueError("Invalid sleep flag")


@dataclass(frozen=True)
class MindState:
    valence: float = 0
    arousal: float = 40
    stability: float = 75
    curiosity: float = 55
    security: float = 70
    social_need: float = 45
    expression_need: float = 45
    primary_emotion: str = "平静"
    secondary_emotion: str = ""
    intensity: float = 0
    updated_at: float = 0

    def __post_init__(self):
        _percent(self, "arousal stability curiosity security social_need expression_need")
        number(self.valence, -100, 100)
        number(self.intensity, 0, 1)
        number(self.updated_at)
        if self.primary_emotion not in EMOTIONS or not isinstance(self.secondary_emotion, str):
            raise ValueError("Invalid emotion")


@dataclass(frozen=True)
class ActivityBlock:
    start_minute: int
    end_minute: int
    activity: str
    kind: str = "planned"

    def __post_init__(self):
        number(self.start_minute, 0, 1439, integer=True)
        number(self.end_minute, 1, 1440, integer=True)
        if self.end_minute <= self.start_minute or self.activity not in ACTIVITIES or self.kind not in EVENT_TYPES:
            raise ValueError("Invalid activity")


@dataclass(frozen=True)
class RhythmPlan:
    date_key: str
    timezone: str
    is_weekend: bool
    wake_minute: int
    sleep_minute: int
    nap_enabled: bool
    nap_start_minute: int
    nap_end_minute: int
    activities: tuple[ActivityBlock, ...] = ()
    seed: int = 0
    previous_sleep_minute: int | None = None
    next_wake_minute: int | None = None
    nonce: int = 0

    def __post_init__(self):
        if date.fromisoformat(self.date_key).isoformat() != self.date_key:
            raise ValueError("Invalid date")
        for minute in (self.wake_minute, self.sleep_minute, self.nap_start_minute, self.nap_end_minute):
            number(minute, 0, 1439, integer=True)
        for minute in (self.previous_sleep_minute, self.next_wake_minute):
            if minute is not None:
                number(minute, 0, 1439, integer=True)
        number(self.seed, 0, 2**64-1, integer=True)
        number(self.nonce, 0, 2**63-1, integer=True)
        if type(self.is_weekend) is not bool or type(self.nap_enabled) is not bool:
            raise ValueError("Invalid plan flags")
        object.__setattr__(self, "activities", tuple(self.activities))
        if not all(isinstance(a, ActivityBlock) for a in self.activities):
            raise ValueError("Invalid blocks")


@dataclass(frozen=True)
class LifeEvent:
    event_id: str
    timestamp: float
    activity: str
    event_type: str
    summary: str

    def __post_init__(self):
        number(self.timestamp)
        if self.activity not in ACTIVITIES or self.event_type not in EVENT_TYPES:
            raise ValueError("Invalid life event")
        if not re.fullmatch("[一-龥，。]{1,48}", self.summary):
            raise ValueError("Invalid summary")


@dataclass(frozen=True)
class RelationState:
    familiarity: float = 0
    trust: float = 50
    closeness: float = 0
    comfort: float = 60
    hurt: float = 0
    tension: float = 0
    last_interaction: float = 0
    interaction_count: int = 0
    scored_count: int = 0
    revision: int = 0
    daily_date: str = ""
    daily_gain: float = 0
    cooldowns: Mapping[str, float] = field(default_factory=dict)
    target_key: str = ""
    chat_type: str = "private"
    target_label: str = ""
    reset_generation: int = 0
    updated_at: float = 0

    def __post_init__(self):
        _percent(self, "familiarity trust closeness comfort hurt tension")
        for value in (self.interaction_count, self.scored_count, self.revision, self.reset_generation):
            number(value, 0, integer=True)
        number(self.last_interaction)
        number(self.updated_at)
        number(self.daily_gain, 0)
        if self.chat_type not in ("private", "group") or not isinstance(self.cooldowns, Mapping):
            raise ValueError("Invalid relation")
        object.__setattr__(self, "cooldowns", MappingProxyType({k: number(v) for k, v in self.cooldowns.items()}))
        object.__setattr__(self, "target_label", label(self.target_key) if self.target_key else "")


@dataclass(frozen=True)
class ChatMood:
    valence_offset: float = 0
    arousal_offset: float = 0
    tension_offset: float = 0
    activity_density: float = 0
    last_message_at: float = 0
    updated_at: float = 0

    def __post_init__(self):
        for value in (self.valence_offset, self.arousal_offset, self.tension_offset):
            number(value, -100, 100)
        number(self.activity_density, 0)
        number(self.last_message_at)
        number(self.updated_at)


@dataclass(frozen=True)
class SomaHealth:
    status: str = "disabled"
    mode: str = "off"
    db_ok: bool = True
    corrupt_detected: bool = False
    last_error: str = ""
    persona_count: int = 0
    relation_count: int = 0
    pending_events: int = 0
    last_tick_at: float = 0
    code: str = ""
    chat_state_count: int = 0
    event_count: int = 0
    pending_invalidations: int = 0


@dataclass(frozen=True)
class SomaSnapshot:
    mode: str
    health: SomaHealth
    scope: SomaScope
    now_ts: float
    timezone: str
    body: BodyState
    mind: MindState
    rhythm_plan: RhythmPlan
    current_activity: str
    next_transition_at: float
    next_activity: str
    relation: RelationState | None = None
    chat_mood: ChatMood | None = None
    recent_timeline: tuple[LifeEvent, ...] = ()
    revision: int = 0
    reset_generation: int = 0
    persona_label: str = ""

    def __post_init__(self):
        object.__setattr__(self, "recent_timeline", tuple(self.recent_timeline))
        number(self.now_ts)
        number(self.next_transition_at)
        number(self.revision, 0, integer=True)
        number(self.reset_generation, 0, integer=True)


@dataclass(frozen=True)
class SomaExpressionPlan:
    inject: bool = False
    guidance: str = ""
    estimated_tokens: int = 0
    token_budget: int = 0
    voice_emotion_hint: str = ""
    intent: str = ""
    primary_emotion: str = ""
    body_summary: str = ""
    relation_summary: str = ""
    expression_tendency: str = ""
    state_fingerprint: str = ""
    skip_reason: str = ""
    would_inject: bool = False
    would_use_voice_hint: str = ""
    would_expression_tendency: str = ""
    would_body_summary: str = ""
    would_relation_summary: str = ""
    estimated_candidate_tokens: int = 0
    actual_injected: bool = False
    actual_tokens: int = 0
    candidate_guidance: str = ""
    factors: str = ""


@dataclass(frozen=True)
class SomaDecisionRecord:
    timestamp: float
    account_id: str
    persona_id: str
    chat_type: str
    intent: str = ""
    primary_emotion: str = ""
    body_impact: str = ""
    relation_impact: str = ""
    expression_tendency: str = ""
    voice_hint: str = ""
    injected: bool = False
    estimated_tokens: int = 0
    delivery_result: str = ""
    mode: str = "off"
    skip_reason: str = ""
    would_inject: bool = False
    would_use_voice_hint: str = ""
    would_expression_tendency: str = ""
    would_body_summary: str = ""
    would_relation_summary: str = ""
    estimated_candidate_tokens: int = 0
    actual_injected: bool = False
    actual_tokens: int = 0
    factors: str = ""
