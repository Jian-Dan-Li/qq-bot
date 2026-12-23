"""Local, bounded context for evaluating unsolicited group replies."""
from __future__ import annotations

import re
from collections import OrderedDict, deque
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from itertools import islice
from random import random

from ._group_policy import GroupPolicy

_CONFLICT = re.compile(r"吵架|闭嘴|滚(?:开|出去|蛋|[！!。\s]|$)|有病|别装了|去死|傻[逼比]|骂起来")
_SERIOUS = re.compile(r"正式公告|讣告|悼念|报警|出事了|紧急通知|会议?纪要|开会纪要|紧急事故")
_OPEN_CHAT = re.compile(r"大家|你们|有人|怎么看|聊聊|推荐|[？?]")
_TOPIC_WINDOW = 180
_LOOP_WINDOW = 15
_LOOP_COOLDOWN = 90


def _normalize(text: str) -> str:
    return re.sub(r"[\W_]+", "", text[:512].casefold())


def _same_topic(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True
    left_pairs = {left[i:i + 2] for i in range(len(left) - 1)}
    right_pairs = {right[i:i + 2] for i in range(len(right) - 1)}
    shared = len(left_pairs & right_pairs)
    return shared >= 2 and shared * 3 >= min(len(left_pairs), len(right_pairs))


@dataclass(frozen=True)
class GroupChimeDecision:
    allowed: bool
    reason: str
    effective_prob: float
    relevance_score: float


@dataclass(frozen=True)
class _Message:
    sender: str
    text: str
    at: float
    is_bot: bool
    mentions: tuple[str, ...] = ()
    is_reply: bool = False
    quoted_sender_id: str = ""

    @property
    def directed(self) -> bool:
        return bool(self.mentions or self.is_reply or self.quoted_sender_id)


@dataclass
class _GroupContext:
    messages: deque[_Message] = field(default_factory=lambda: deque(maxlen=64))
    replies: deque[tuple[float, str, str]] = field(default_factory=lambda: deque(maxlen=8))
    loop_until: float = float("-inf")
    topic: str = ""
    topic_at: float = float("-inf")
    topic_chimes: int = 0


def _alternating(messages: list[_Message], minimum: int) -> bool:
    return (
        len(messages) >= minimum
        and len({message.sender for message in messages}) == 2
        and all(a.sender != b.sender for a, b in zip(messages, messages[1:]))
    )


class GroupContextTracker:
    """Keep recent context per group, using one monotonic clock for all timestamps."""

    def __init__(self, max_groups: int = 256):
        if type(max_groups) is not int or max_groups < 1:
            raise ValueError("max_groups must be a positive integer")
        self.max_groups = max_groups
        self._groups: OrderedDict[str, _GroupContext] = OrderedDict()

    def __len__(self) -> int:
        return len(self._groups)

    def _touch(self, group_id: str) -> _GroupContext:
        group = self._groups.get(group_id)
        if group is None:
            if len(self._groups) >= self.max_groups:
                self._groups.popitem(last=False)
            group = self._groups[group_id] = _GroupContext()
        else:
            self._groups.move_to_end(group_id)
        return group

    def record_message(
        self, group_id: str, sender_id: str, text: str, now: float, *,
        is_bot: bool = False, mentions: Collection[str] = (), is_reply: bool = False,
        quoted_sender_id: str = "",
    ) -> None:
        group = self._touch(group_id)
        message = _Message(sender_id, _normalize(text), now, is_bot, tuple(islice(mentions, 32)),
                           is_reply, quoted_sender_id)
        group.messages.append(message)
        self._update_loop_guard(group, message)

    @staticmethod
    def _update_loop_guard(group: _GroupContext, message: _Message) -> None:
        recent = [m for m in group.messages if 0 <= message.at - m.at <= _LOOP_WINDOW]
        last_reply = group.replies[-1] if group.replies else None
        self_echo = (
            len(recent) >= 2 and last_reply is not None
            and 0 <= message.at - last_reply[0] <= _LOOP_WINDOW
            and bool(message.text)
            and all(m.text == last_reply[1] for m in recent[-2:])
            and (message.is_bot or recent[-2].sender == message.sender)
        )
        if self_echo:
            group.loop_until = message.at + _LOOP_COOLDOWN
        if len(recent) < 4:
            return
        tail = recent[-4:]
        echo = bool(message.text) and all(m.text == message.text for m in tail)
        known_bots = any(m.is_bot for m in tail)
        cadence = [b.at - a.at for a, b in zip(tail, tail[1:])]
        mechanical = (
            max(cadence) <= 2
            and max(cadence) - min(cadence) <= 0.25
            and all(m.directed for m in tail)
            and len({(m.sender, m.text) for m in tail}) <= 2
        )
        if _alternating(tail, 4) and (known_bots or echo or mechanical):
            group.loop_until = message.at + _LOOP_COOLDOWN

    def record_bot_reply(
        self, group_id: str, text: str, now: float, *,
        is_chime_in: bool = False, target_sender_id: str = "", bot_id: str = "",
    ) -> None:
        group = self._touch(group_id)
        normalized = _normalize(text)
        group.replies.append((now, normalized, target_sender_id))
        if is_chime_in:
            topic = next(
                (m.text for m in reversed(group.messages)
                 if not m.is_bot and m.text and 0 <= now - m.at <= _TOPIC_WINDOW
                 and (not target_sender_id or m.sender == target_sender_id)),
                normalized,
            )
            if now - group.topic_at <= _TOPIC_WINDOW and _same_topic(topic, group.topic):
                group.topic_chimes += 1
            else:
                group.topic = topic
                group.topic_chimes = 1
            group.topic_at = now
        if bot_id:
            self.record_message(group_id, bot_id, text, now, is_bot=True)


def evaluate_chime_in(
    tracker: GroupContextTracker, group_id: str, sender_id: str, text: str, now: float,
    policy: GroupPolicy, *, natural_chat_enabled: bool = True, banned: bool = False,
    admin_allowed: bool = True, bot_id: str = "", bot_nickname: str = "",
    trigger_keywords: Collection[str] = (), ignored_bot_qq: Collection[str] = (),
    is_bot: bool = False, mentions: Collection[str] = (), is_reply: bool = False,
    quoted_sender_id: str = "", random_fn: Callable[[], float] = random,
    scale_probability: bool = True,
) -> GroupChimeDecision:
    """Evaluate an ambient message. Record messages at ingress and replies after delivery."""
    if policy.muted:
        return GroupChimeDecision(False, "muted", 0.0, 0.0)
    if banned:
        return GroupChimeDecision(False, "banned", 0.0, 0.0)
    if not admin_allowed:
        return GroupChimeDecision(False, "admin_restricted", 0.0, 0.0)
    if not natural_chat_enabled or not policy.chime_enabled:
        return GroupChimeDecision(False, "disabled", 0.0, 0.0)

    group = tracker._groups.get(group_id)
    normalized = _normalize(text)
    recent = [m for m in group.messages if 0 <= now - m.at <= 30] if group else []
    current = recent[-1] if recent else None
    if current is not None and (current.sender, current.text, current.at) == (sender_id, normalized, now):
        is_bot = is_bot or current.is_bot
        mentions = set(mentions).union(current.mentions)
        is_reply = is_reply or current.is_reply
        quoted_sender_id = quoted_sender_id or current.quoted_sender_id
    else:
        current = _Message(sender_id, normalized, now, is_bot)
        recent.append(current)

    if is_bot or sender_id in ignored_bot_qq or (group is not None and now < group.loop_until):
        return GroupChimeDecision(False, "bot_loop_guard", 0.0, 0.0)
    if _CONFLICT.search(text):
        return GroupChimeDecision(False, "conflict_scene", 0.0, 0.0)
    if _SERIOUS.search(text):
        return GroupChimeDecision(False, "serious_scene", 0.0, 0.0)

    if (
        set(mentions) - {bot_id, ""}
        or (quoted_sender_id and quoted_sender_id != bot_id)
        or (is_reply and not quoted_sender_id and bot_id not in mentions)
    ):
        return GroupChimeDecision(False, "member_dialogue", 0.0, 0.0)

    if len(normalized) < 4 or text.lstrip().startswith("/"):
        return GroupChimeDecision(False, "low_relevance", 0.0, 0.0)

    dialogue = [m for m in recent if not m.is_bot and m.sender not in ignored_bot_qq]
    if _alternating(dialogue[-5:], 5):
        return GroupChimeDecision(False, "member_dialogue", 0.0, 0.0)

    same_topic = (
        group is not None and 0 <= now - group.topic_at <= _TOPIC_WINDOW
        and _same_topic(normalized, group.topic)
    )
    if same_topic and group.topic_chimes >= 2:
        return GroupChimeDecision(False, "topic_limit", 0.0, 0.0)

    relevance = 0.2
    lowered = text.casefold()
    if any(word and word.casefold() in lowered for word in (*trigger_keywords, bot_nickname)):
        relevance = 1.0
    elif same_topic or (group and any(
        0 <= now - at <= _TOPIC_WINDOW and _same_topic(normalized, reply)
        for at, reply, _ in group.replies
    )):
        relevance = 0.8
    elif _OPEN_CHAT.search(text):
        relevance = 0.65
    density_factor = min(1.0, 8 / max(1, len(recent)))
    effective = max(0.0, min(1.0, policy.chime_prob))
    if scale_probability:
        effective *= relevance * density_factor
    allowed = effective > 0 and random_fn() < effective
    return GroupChimeDecision(allowed, "allowed" if allowed else "probability", effective, relevance)
