"""Local policy, delivery history and text fallback for proactive interactions."""

from __future__ import annotations

import re
import threading
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, time, timedelta, timezone, tzinfo
from functools import lru_cache
from secrets import token_hex
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


_PRIVATE_SCENES = frozenset({
    "morning_greeting", "night_greeting", "important_date", "study_plan", "follow_up", "custom_schedule",
})
_LEGACY = frozenset({"chime_in", "digest", "keyword", "poke"})
_KINDS = _PRIVATE_SCENES | _LEGACY | {"reminder"}
_OVERRIDES = ("account_overrides", "group_overrides", "user_overrides")
_LISTS = ("allow_users", "deny_users", "allow_groups", "deny_groups")
_QUIET_FIELDS = {"quiet_hours_enabled", "quiet_start", "quiet_end"}
_FREQUENCY_FIELDS = {"hourly_limit", "daily_limit", "min_interval_sec"}
_STREAK_FIELDS = {"max_unreplied_streak", "unreplied_cooldown_sec"}
_BUDGET_FIELDS = {"proactive_daily_token_limit", "proactive_daily_call_limit"}
_DEFAULTS = {
    "enabled": False,
    "paused": False,
    "timezone": "Asia/Shanghai",
    "quiet_hours_enabled": True,
    "quiet_start": "23:00",
    "quiet_end": "08:00",
    "hourly_limit": 2,
    "daily_limit": 6,
    "min_interval_sec": 1800,
    "max_unreplied_streak": 2,
    "unreplied_cooldown_sec": 21600,
    "proactive_daily_token_limit": 20000,
    "proactive_daily_call_limit": 20,
    **{name: [] for name in _LISTS},
    **{name: {} for name in _OVERRIDES},
    "subscriptions": {},
}


def proactive_policy_defaults() -> dict:
    return deepcopy(_DEFAULTS)


@lru_cache(maxsize=64)
def _timezone(name: str) -> tzinfo:
    offset = re.fullmatch(r"(?:UTC)?([+-])([01][0-9]|2[0-3]):([0-5][0-9])", name)
    if offset:
        delta = timedelta(hours=int(offset[2]), minutes=int(offset[3]))
        return timezone(delta if offset[1] == "+" else -delta)
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        # Windows may have no IANA database. The default uses modern China time.
        if name == "Asia/Shanghai":
            return timezone(timedelta(hours=8))
        if name in {"UTC", "Etc/UTC"}:
            return timezone.utc
        raise ValueError("Invalid or unavailable proactive timezone") from None


def _identifier(value: object) -> str:
    if type(value) is int and value > 0 or isinstance(value, str) and value.strip():
        return str(value).strip()
    raise ValueError("Invalid proactive identifier")


def _validate_patch(patch: object, *, override: bool) -> dict:
    fields = (_DEFAULTS.keys() - set(_OVERRIDES)) | {"opt_out"} if override else _DEFAULTS.keys()
    if not isinstance(patch, dict) or patch.keys() - fields:
        raise ValueError("Invalid proactive policy fields")
    validated = {}
    for name, value in patch.items():
        if name in {"enabled", "paused", "quiet_hours_enabled", "opt_out"}:
            valid = type(value) is bool
        elif name in _FREQUENCY_FIELDS | _STREAK_FIELDS | _BUDGET_FIELDS:
            valid = type(value) is int and value >= 0
        elif name == "timezone":
            valid = isinstance(value, str)
            if valid:
                _timezone(value)
        elif name in {"quiet_start", "quiet_end"}:
            valid = isinstance(value, str) and bool(re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value))
        elif name in _LISTS:
            valid = isinstance(value, list)
            if valid:
                value = list(dict.fromkeys(_identifier(item) for item in value))
        elif name == "subscriptions":
            valid = isinstance(value, dict)
            if valid:
                subscriptions = {}
                for target, scenes in value.items():
                    if not isinstance(scenes, list) or any(
                        not isinstance(scene, str) or scene not in _PRIVATE_SCENES for scene in scenes
                    ):
                        raise ValueError("Invalid proactive subscription scenes")
                    subscriptions[_identifier(target)] = list(dict.fromkeys(scenes))
                value = subscriptions
        else:
            valid = isinstance(value, dict)
            if valid:
                value = {_identifier(target): _validate_patch(item, override=True) for target, item in value.items()}
        if not valid:
            raise ValueError(f"Invalid proactive policy value for {name}")
        validated[name] = value
    return validated


def validate_proactive_policy(patch: object) -> dict:
    """Validate a partial policy and return a detached, normalized copy."""
    return _validate_patch(patch, override=False)


def _merge_patch(base: dict, patch: dict) -> dict:
    merged = {**base, **patch}
    if "subscriptions" in patch:
        merged["subscriptions"] = {**base.get("subscriptions", {}), **patch["subscriptions"]}
    for scope in _OVERRIDES:
        if scope in patch:
            entries = dict(base.get(scope, {}))
            for target, changes in patch[scope].items():
                entries[target] = _merge_patch(entries.get(target, {}), changes)
            merged[scope] = entries
    return merged


def merge_proactive_policy(base: dict | None = None, patch: dict | None = None) -> dict:
    """Merge fields and per-ID patches. An empty scene list unsubscribes that user."""
    merged = proactive_policy_defaults()
    for layer in (base, patch):
        if layer is not None:
            merged = _merge_patch(merged, validate_proactive_policy(layer))
    return merged


@dataclass(frozen=True)
class ProactiveRequest:
    kind: str
    account_id: str
    user_id: str | None = None
    group_id: str | None = None
    explicit_authorization: bool = False
    session_allowed: bool = True
    opt_out: bool = False
    session_online: bool = True
    group_muted: bool = False
    emergency: bool = False
    skip_quiet_hours: bool = False
    dedup_key: str | None = None
    need_llm: bool = False
    estimated_tokens: int = 0

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError("Unknown proactive kind")
        for name in ("account_id", "user_id", "group_id"):
            value = getattr(self, name)
            if value is not None or name == "account_id":
                object.__setattr__(self, name, _identifier(value))
        if type(self.estimated_tokens) is not int or self.estimated_tokens < 0:
            raise ValueError("Invalid estimated proactive token count")
        if self.dedup_key is not None and not isinstance(self.dedup_key, str):
            raise ValueError("Invalid proactive deduplication key")
        for name in (
            "explicit_authorization", "session_allowed", "opt_out", "session_online",
            "group_muted", "emergency", "skip_quiet_hours", "need_llm",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Invalid proactive request value for {name}")


@dataclass(frozen=True)
class ProactiveDecision:
    allowed: bool
    reason: str
    degrade_to_plain_text: bool = False


_OPT_OUT_COMMAND = re.compile(
    r"^(?:(?:麻烦|请|你|以后|从现在起|暂时|先|我想)[，,\s]*)*"
    r"(?:别(?:再)?|不要(?:再)?|停止|暂停|关闭|取消|退订|屏蔽)"
    r"(?:给我|向我|再|一下|我的)*"
)
_OPT_OUT_SCENES = {
    "morning_greeting": r"早安|早上好|晨间问候",
    "night_greeting": r"晚安|晚上好|晚间问候",
    "important_date": r"重要日期|纪念日",
    "study_plan": r"学习计划|学习提醒",
    "follow_up": r"跟进|回访",
    "custom_schedule": r"自定义(?:日程|提醒)|定时问候",
    "reminder": r"(?:主动)?提醒|通知",
}


def detect_proactive_opt_out(text: str) -> tuple[bool, str]:
    """Return a recognized kind or 'all' for a general do-not-disturb command."""
    command = _OPT_OUT_COMMAND.match(text.strip())
    if not command:
        return False, ""
    remainder = text.strip()[command.end():]
    if re.match(r"打扰我|主动(?:发(?:送)?消息|联系我|私聊|推送|交互|问候)|发主动消息", remainder):
        return True, "all"
    for kind, pattern in _OPT_OUT_SCENES.items():
        if re.match(pattern, remainder):
            return True, kind
    return False, ""


_COPY = {
    "morning_greeting": ("早呀，祝今天一切顺利。", "早上好，愿今天开个好头。", "早，今天也可以按自己的节奏来。"),
    "night_greeting": ("晚安，愿你今晚睡得踏实。", "夜深啦，祝你有个好梦。", "晚安，愿今天安安静静地收尾。"),
    "important_date": ("你标记的重要日子到了。", "今天有你设下的日期提醒。", "日历提醒响了，今天是你标记的日子。"),
    "study_plan": ("到了你设定的学习时间。", "学习计划的提醒到啦。", "你安排的学习时段开始了。"),
    "follow_up": ("上次约好的跟进时间到了。", "这是你订阅的进度提醒。", "你设的跟进提醒到啦。"),
    "custom_schedule": ("你设置的日程到时间了。", "这里有一条你设的日程提醒。", "你预定的提醒到啦。"),
    "reminder": ("你设置的提醒到时间了。", "你预约的提醒到啦。", "到了你设定的提醒时间。"),
}


def compose_proactive_text(kind: str, *, detail: str = "", recent_texts: tuple[str, ...] = ()) -> str:
    """Choose local copy. Detail is the user-supplied label of an explicit reminder."""
    variants = _COPY.get(kind)
    if variants is None:
        return ""
    label = " ".join(detail.split())[:120] if kind in {"reminder", "custom_schedule", "important_date", "study_plan"} else ""
    choices = tuple(f"{line} {label}" if label else line for line in variants)
    recent = recent_texts[-len(choices):]
    for line in choices:
        if line not in recent:
            return line
    return choices[(choices.index(recent[-1]) + 1) % len(choices)]


@dataclass
class _ConversationHistory:
    sent: deque[datetime] = field(default_factory=deque)
    last_sent: datetime | None = None
    unreplied: int = 0


_HOUR = timedelta(hours=1)
_RETENTION = timedelta(days=3)


def _quiet_now(local: datetime, policy: dict) -> bool:
    start, end = (time.fromisoformat(policy[name]) for name in ("quiet_start", "quiet_end"))
    current = local.time()
    if start > end:
        return current >= start or current < end
    return start <= current < end


class ProactiveEngine:
    """Process-local state. The sender owns serialization of recheck/send/record."""

    def __init__(
        self, policy: dict | None = None, *, clock=lambda: datetime.now(timezone.utc),
        dedup_capacity: int = 512, dedup_ttl_sec: int = 3600, decision_capacity: int = 128,
        policy_source: Callable[[], dict] | None = None,
    ) -> None:
        if any(type(value) is not int or value <= 0 for value in (dedup_capacity, dedup_ttl_sec, decision_capacity)):
            raise ValueError("Invalid proactive history limits")
        self._policy_source = policy_source
        self._source_snapshot = validate_proactive_policy({} if policy is None else policy)
        self._replace_policy(self._source_snapshot)
        self._clock = clock
        self._dedup_capacity = dedup_capacity
        self._dedup_ttl = timedelta(seconds=dedup_ttl_sec)
        self._dedup = OrderedDict()
        self._history = {}
        self._llm_usage = {}
        self._opt_outs = {}
        self._decisions = deque(maxlen=decision_capacity)
        self._stats = Counter()
        self._target_aliases = OrderedDict()
        self._alias_capacity = decision_capacity
        self._lock = threading.RLock()

    def _replace_policy(self, policy: dict) -> None:
        self._policy = policy
        # A full default snapshot does not activate legacy throttling.
        self._configured = set(policy)
        if _DEFAULTS.keys() <= policy.keys():
            self._configured = {key for key, value in policy.items() if value != _DEFAULTS[key]}

    def _refresh_policy(self) -> None:
        if self._policy_source is not None:
            current = self._policy_source()
            if current != self._source_snapshot:
                self._source_snapshot = current
                self._replace_policy(current)

    def update_policy(self, patch: dict, *, replace: bool = False) -> None:
        with self._lock:
            self._refresh_policy()
            validated = validate_proactive_policy(patch)
            if replace:
                self._replace_policy(merge_proactive_policy(validated))
                return
            self._policy = _merge_patch(self._policy, validated)
            self._configured.update(validated)

    def _now(self) -> datetime:
        now = self._clock()
        if now.utcoffset() is None:
            raise ValueError("Proactive clock must return an aware datetime")
        return now.astimezone(timezone.utc)

    @staticmethod
    def _target(request: ProactiveRequest) -> tuple[str, str, str | None]:
        if request.group_id is not None:
            return request.account_id, "group", request.group_id
        return request.account_id, "private", request.user_id

    def _layers(self, request: ProactiveRequest) -> tuple[dict, ...]:
        targets = (request.account_id, request.group_id, request.user_id)
        return (self._policy, *(
            self._policy.get(scope, {}).get(target, {}) for scope, target in zip(_OVERRIDES, targets)
        ))

    def _expire_dedup(self, now: datetime) -> None:
        for key, recorded in tuple(self._dedup.items()):
            if now - recorded >= self._dedup_ttl:
                del self._dedup[key]

    @staticmethod
    def _prune(events: deque, cutoff: datetime, *, usage: bool = False) -> None:
        while events and (events[0][0] if usage else events[0]) < cutoff:
            events.popleft()

    def _evaluate(self, request: ProactiveRequest, now: datetime) -> ProactiveDecision:
        layers = self._layers(request)
        if any(layer.get("paused") for layer in layers):
            return ProactiveDecision(False, "paused")
        policy = _DEFAULTS
        configured = self._configured.union(*layers[1:])
        for layer in layers:
            policy = _merge_patch(policy, {key: value for key, value in layer.items() if key not in _OVERRIDES})
        private_scene = request.kind in _PRIVATE_SCENES
        legacy_defaults = request.kind in _LEGACY and not policy["enabled"]
        if private_scene and not policy["enabled"]:
            return ProactiveDecision(False, "disabled")
        if not request.session_allowed or not (request.user_id or request.group_id) or (
            private_scene and (request.group_id is not None or request.user_id is None)
        ):
            return ProactiveDecision(False, "session_not_allowed")
        if any(
            request.user_id in layer.get("deny_users", ()) or request.group_id in layer.get("deny_groups", ())
            for layer in layers
        ):
            return ProactiveDecision(False, "denied")
        opted_out = self._opt_outs.get((request.account_id, request.user_id), ())
        if request.opt_out or any(layer.get("opt_out") for layer in layers) or (
            "all" in opted_out or request.kind in opted_out
        ):
            return ProactiveDecision(False, "opt_out")
        user_allowlist = private_scene or bool(policy["allow_users"])
        if not legacy_defaults and (
            (request.user_id and user_allowlist and request.user_id not in policy["allow_users"])
            or (request.group_id and policy["allow_groups"] and request.group_id not in policy["allow_groups"])
        ):
            return ProactiveDecision(False, "not_allowlisted")
        if private_scene and not request.explicit_authorization and request.kind not in policy["subscriptions"].get(request.user_id, ()):
            return ProactiveDecision(False, "not_subscribed")

        local = now.astimezone(_timezone(policy["timezone"]))
        skip_quiet = request.kind == "reminder" and request.emergency and request.skip_quiet_hours
        if (not legacy_defaults or configured & _QUIET_FIELDS) and policy["quiet_hours_enabled"] and not skip_quiet:
            if _quiet_now(local, policy):
                return ProactiveDecision(False, "quiet_hours")

        target = self._target(request)
        history = self._history.get(target)
        sent = history.sent if history else ()
        enforced = configured if legacy_defaults else _FREQUENCY_FIELDS | _STREAK_FIELDS
        if "hourly_limit" in enforced and sum(stamp > now - _HOUR for stamp in sent) >= policy["hourly_limit"]:
            return ProactiveDecision(False, "hourly_limit")
        if "daily_limit" in enforced and sum(
            stamp.astimezone(local.tzinfo).date() == local.date() for stamp in sent
        ) >= policy["daily_limit"]:
            return ProactiveDecision(False, "daily_limit")
        if history and history.last_sent is not None:
            elapsed = (now - history.last_sent).total_seconds()
            if "min_interval_sec" in enforced and elapsed < policy["min_interval_sec"]:
                return ProactiveDecision(False, "min_interval")
            # A cooldown expires, but the unanswered streak only resets on real activity.
            if (enforced & _STREAK_FIELDS and request.group_id is None
                and policy["max_unreplied_streak"] > 0
                and history.unreplied >= policy["max_unreplied_streak"]
                and elapsed < policy["unreplied_cooldown_sec"]):
                return ProactiveDecision(False, "unreplied_cooldown")

        if request.dedup_key:
            self._expire_dedup(now)
            key = (target, request.dedup_key)
            if key in self._dedup:
                self._dedup.move_to_end(key)
                return ProactiveDecision(False, "duplicate")
        if not request.session_online:
            return ProactiveDecision(False, "session_offline")
        if request.group_id and request.group_muted:
            return ProactiveDecision(False, "group_muted")
        if request.need_llm:
            # Scope the shared budget by account and use its timezone for a stable day boundary.
            account_zone = _timezone(layers[1].get("timezone", layers[0].get("timezone", _DEFAULTS["timezone"])))
            budget_day = now.astimezone(account_zone).date()
            usage = self._llm_usage.get(request.account_id, ())
            active = [tokens for stamp, tokens in usage if stamp.astimezone(account_zone).date() == budget_day]
            used_tokens = sum(active)
            token_limit = policy["proactive_daily_token_limit"]
            if (len(active) >= policy["proactive_daily_call_limit"] or used_tokens >= token_limit
                or used_tokens + request.estimated_tokens > token_limit):
                return ProactiveDecision(True, "llm_budget", degrade_to_plain_text=True)
        return ProactiveDecision(True, "allowed")

    def evaluate(self, request: ProactiveRequest) -> ProactiveDecision:
        with self._lock:
            now = self._now()
            self._refresh_policy()
            decision = self._evaluate(request, now)
            target = self._target(request)
            if target not in self._target_aliases:
                self._target_aliases[target] = token_hex(8)
            self._target_aliases.move_to_end(target)
            if len(self._target_aliases) > self._alias_capacity:
                self._target_aliases.popitem(last=False)
            self._stats[decision.reason] += 1
            self._decisions.append({
                "timestamp": now.isoformat(), "kind": request.kind, "target": self._target_aliases[target],
                "scope": target[1], "allowed": decision.allowed, "reason": decision.reason,
                "degrade_to_plain_text": decision.degrade_to_plain_text,
            })
            return decision

    def reverify_before_send(
        self, request: ProactiveRequest, *, session_online: bool | None = None,
        group_muted: bool | None = None,
    ) -> ProactiveDecision:
        live = {"session_online": session_online, "group_muted": group_muted}
        return self.evaluate(replace(request, **{key: value for key, value in live.items() if value is not None}))

    def record_proactive_sent(self, request: ProactiveRequest) -> None:
        """Record only a successful delivery. A failed send remains retryable."""
        with self._lock:
            now = self._now()
            self._stats["sent"] += 1
            target = self._target(request)
            history = self._history.setdefault(target, _ConversationHistory())
            self._prune(history.sent, now - _RETENTION)
            history.sent.append(now)
            history.last_sent = now
            if request.group_id is None:
                history.unreplied += 1
            if request.dedup_key:
                self._expire_dedup(now)
                key = (target, request.dedup_key)
                self._dedup[key] = now
                self._dedup.move_to_end(key)
                if len(self._dedup) > self._dedup_capacity:
                    self._dedup.popitem(last=False)

    def record_outcome(self, outcome: Literal["sent", "failed", "unknown", "degraded"]) -> None:
        if outcome not in ("sent", "failed", "unknown", "degraded"):
            raise ValueError("Invalid proactive outcome")
        with self._lock:
            self._stats[outcome] += 1

    def record_llm_usage(self, request: ProactiveRequest, tokens: int) -> None:
        """Charge an actual proactive model call even if subsequent delivery fails."""
        if not request.need_llm or type(tokens) is not int or tokens < 0:
            raise ValueError("Invalid proactive LLM usage")
        with self._lock:
            now = self._now()
            usage = self._llm_usage.setdefault(request.account_id, deque())
            self._prune(usage, now - _RETENTION, usage=True)
            usage.append((now, tokens))

    def record_user_activity(self, account_id: str, user_id: str, text: str = "", *, is_real_message: bool = True) -> None:
        """Reset the private streak and apply any refusal in a real user message."""
        if not is_real_message:
            return
        account_id, user_id = _identifier(account_id), _identifier(user_id)
        opted_out, scope = detect_proactive_opt_out(text)
        with self._lock:
            history = self._history.get((account_id, "private", user_id))
            if history:
                history.unreplied = 0
            if opted_out:
                self._opt_outs.setdefault((account_id, user_id), set()).add(scope)

    def stats_snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def recent_decisions(self) -> list[dict]:
        with self._lock:
            return [dict(entry) for entry in self._decisions]
