from __future__ import annotations

import logging
import random
import re
import time
import uuid
from collections import OrderedDict, deque
from typing import Any, Awaitable, Callable

from .config import BridgeConfig
from .models import ChatType, CommandName, CommandTask, SessionState

logger = logging.getLogger(__name__)

_VOICE_NEGATION_RE = re.compile(r"(别|不要|不用|别再|先别|不发).{0,4}语音")
_VOICE_REQUEST_RE = re.compile(
    r"(发条?语音|发个语音|用语音|语音说|语音回|语音讲|语音聊|"
    r"念给我听|说给我听|读给我听|读出来|念出来|听听你的声音|听你声音)"
)
_CLEAR_MEMORY_PHRASES: frozenset[str] = frozenset({"清空记忆", "重置记忆", "清除记忆"})


class MessageDeduplicator:
    """In-memory bounded TTL deduplicator keyed by (account_id, chat_key, message_id)."""

    def __init__(self, ttl_sec: int = 3600, max_entries: int = 4096) -> None:
        self._ttl_sec = ttl_sec
        self._max_entries = max_entries
        self._seen: OrderedDict[tuple[str, str, str], float] = OrderedDict()

    def mark_if_new(self, account_id: str, chat_key: str, message_id: str) -> bool:
        now = time.monotonic()
        self._prune(now)
        key = (account_id, chat_key, message_id)
        if key in self._seen:
            return False
        self._seen[key] = now
        while len(self._seen) > self._max_entries:
            self._seen.popitem(last=False)
        return True

    def _prune(self, now: float) -> None:
        cutoff = now - self._ttl_sec
        while self._seen:
            _, ts = next(iter(self._seen.items()))
            if ts < cutoff:
                self._seen.popitem(last=False)
            else:
                break


def extract_message_parts(message: Any) -> tuple[str, set[str], set[str]]:
    """Extract 'text' segments, 'at' targets, and quoted 'reply' message IDs."""
    if not isinstance(message, list):
        return "", set(), set()

    text_parts: list[str] = []
    mentions: set[str] = set()
    reply_ids: set[str] = set()
    for seg in message:
        if not isinstance(seg, dict):
            continue
        seg_type = seg.get("type")
        data = seg.get("data")
        if not isinstance(data, dict):
            continue
        if seg_type == "text":
            chunk = data.get("text")
            if isinstance(chunk, str):
                text_parts.append(chunk)
        elif seg_type == "at":
            qq = str(data.get("qq", "")).strip()
            if qq:
                mentions.add(qq)
        elif seg_type == "reply":
            rid = str(data.get("id", "")).strip()
            if rid:
                reply_ids.add(rid)
    return "".join(text_parts).strip(), mentions, reply_ids


def extract_text_and_mentions(message: Any) -> tuple[str, set[str]]:
    """Extract only 'text' segments and 'at' targets from OneBot 11 array messages."""
    text, mentions, _ = extract_message_parts(message)
    return text, mentions


def detect_voice_intent(text: str) -> bool:
    """Detect whether the user naturally asked for a voice message in this turn."""
    stripped = text.strip()
    if not stripped:
        return False
    if _VOICE_NEGATION_RE.search(stripped):
        return False
    return bool(_VOICE_REQUEST_RE.search(stripped))


def parse_command(
    text: str, *, natural_chat: bool = True
) -> tuple[CommandName, str] | None:
    stripped = text.strip()
    if not stripped:
        return None

    if stripped.startswith("/"):
        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/ping":
            return ("ping", "")
        if cmd in {"/clear", "/reset"}:
            return ("clear", "")
        if cmd == "/say" and arg:
            return ("say", arg)
        if cmd == "/ask" and arg:
            return ("ask", arg)
        return None

    if stripped in _CLEAR_MEMORY_PHRASES:
        return ("clear", "")

    if natural_chat:
        return ("chat", stripped)
    return None


def _extract_sender_id(event: dict[str, Any]) -> str:
    raw = event.get("user_id")
    if raw is not None and str(raw).strip():
        return str(raw).strip()
    sender = event.get("sender")
    if isinstance(sender, dict) and sender.get("user_id") is not None:
        return str(sender["user_id"]).strip()
    return ""


def _format_group_speaker_tag(sender_id: str) -> str:
    clean = str(sender_id or "").strip()
    if not clean:
        return "群友"
    suffix = clean[-4:] if len(clean) >= 4 else clean
    return f"群友#{suffix}"


def _extract_sender_name(event: dict[str, Any], fallback_id: str) -> str:
    sender = event.get("sender")
    if isinstance(sender, dict):
        for field in ("card", "nickname"):
            val = sender.get(field)
            if isinstance(val, str) and val.strip():
                return val.strip()[:24]
    return fallback_id


def _contains_trigger_keyword(text: str, keywords: frozenset[str]) -> bool:
    lower = text.lower()
    for kw in keywords:
        if kw and kw.lower() in lower:
            return True
    return False


EnqueueCallback = Callable[[CommandTask], Awaitable[bool]]
SkipLogCallback = Callable[[str, str, str, str], None]


class MessageHandler:
    """Validates OneBot 11 events, enforces VIP/other cooldowns, smart @crowd, and chime-in."""

    def __init__(
        self,
        config: BridgeConfig,
        enqueue: EnqueueCallback,
        deduplicator: MessageDeduplicator | None = None,
        *,
        random_fn: Callable[[], float] | None = None,
        clock_fn: Callable[[], float] | None = None,
        on_skip: SkipLogCallback | None = None,
    ) -> None:
        self._config = config
        self._enqueue = enqueue
        self._dedup = deduplicator or MessageDeduplicator(ttl_sec=config.dedup_ttl_sec)
        self._random = random_fn or random.random
        self._clock = clock_fn or time.monotonic
        self._on_skip = on_skip

        self._group_vip_last_trigger: dict[str, float] = {}
        self._group_other_last_trigger: dict[str, float] = {}
        self._group_last_chime: dict[str, float] = {}
        self._group_msgs_since_reply: dict[str, int] = {}
        self._group_ambient: dict[str, deque[str]] = {}
        self._group_recent_speakers: dict[str, deque[tuple[float, str]]] = {}
        self._bot_sent_msg_ids: OrderedDict[str, None] = OrderedDict()

    def record_bot_message_id(self, message_id: str) -> None:
        mid = str(message_id).strip()
        if not mid:
            return
        self._bot_sent_msg_ids[mid] = None
        while len(self._bot_sent_msg_ids) > 500:
            self._bot_sent_msg_ids.popitem(last=False)

    def _record_group_speaker(self, group_id: str, sender_id: str, now: float) -> None:
        window = self._config.group_at_crowd_window_sec
        buf = self._group_recent_speakers.setdefault(group_id, deque(maxlen=64))
        buf.append((now, sender_id))
        if window > 0:
            cutoff = now - window
            while buf and buf[0][0] < cutoff:
                buf.popleft()

    def should_at_in_group(
        self, group_id: str, sender_id: str, since_ts: float = 0.0
    ) -> bool:
        """Return True when multiple people are active/asking so the reply should @sender."""
        min_speakers = self._config.group_at_min_speakers
        window = self._config.group_at_crowd_window_sec
        if min_speakers <= 0 or window <= 0:
            return False

        buf = self._group_recent_speakers.get(group_id)
        if not buf:
            return False

        now = self._clock()
        cutoff = now - window
        while buf and buf[0][0] < cutoff:
            buf.popleft()

        distinct_speakers = {uid for _, uid in buf}
        if len(distinct_speakers) >= min_speakers:
            return True

        if since_ts > 0:
            for ts, uid in buf:
                if ts > since_ts and uid != sender_id:
                    return True
        return False

    async def handle_event(self, event: dict[str, Any], session: SessionState) -> bool:
        if not session.connected or not session.authorized or not session.account_id:
            return False
        if not session.connection_id:
            return False
        if event.get("post_type") != "message":
            return False

        account_id = str(session.account_id).strip()
        event_self_id = str(event.get("self_id", account_id)).strip()
        if event_self_id and event_self_id != account_id:
            return False

        sender_id = _extract_sender_id(event)
        if not sender_id or sender_id == account_id:
            return False

        msg_type = str(event.get("message_type", "")).strip().lower()
        chat_type: ChatType
        if msg_type == "private":
            chat_type = "private"
            target_id = sender_id
            if sender_id not in self._config.allowed_private_qq:
                return False
        elif msg_type == "group":
            chat_type = "group"
            target_id = str(event.get("group_id", "")).strip()
            if not target_id or target_id not in self._config.allowed_group_ids:
                return False
        else:
            return False

        text, mentions, reply_ids = extract_message_parts(event.get("message"))
        if not text:
            return False

        raw_msg_id = event.get("message_id")
        message_id = str(raw_msg_id).strip() if raw_msg_id is not None else ""
        chat_key = f"{chat_type}:{target_id}"
        if message_id and not self._dedup.mark_if_new(account_id, chat_key, message_id):
            logger.info(
                "Duplicate message skipped: account=%s chat=%s msg=%s",
                account_id,
                chat_key,
                message_id,
            )
            return False

        sender_name = _extract_sender_name(event, sender_id)
        now = self._clock()

        if chat_type == "private":
            parsed = parse_command(text, natural_chat=self._config.natural_chat_enabled)
            if parsed is None:
                return False
            command, argument = parsed
            wants_voice = detect_voice_intent(argument) if command in {"chat", "ask"} else False
            task = CommandTask(
                request_id=uuid.uuid4().hex[:10],
                account_id=account_id,
                connection_id=session.connection_id,
                chat_type=chat_type,
                target_id=target_id,
                sender_id=sender_id,
                sender_name=sender_name,
                message_id=message_id,
                command=command,
                argument=argument,
                wants_voice=wants_voice,
                enqueued_monotonic=now,
            )
            return await self._enqueue(task)

        # ===== Group chat handling =====
        is_vip = sender_id in self._config.effective_group_vip_qq()
        ambient_buf = self._group_ambient.setdefault(target_id, deque(maxlen=8))
        speaker_tag = _format_group_speaker_tag(sender_id)
        ambient_buf.append(f"[{speaker_tag}]: {text}")
        self._record_group_speaker(target_id, sender_id, now)

        is_mentioned = account_id in mentions
        is_reply_to_bot = bool(reply_ids & self._bot_sent_msg_ids.keys())
        is_direct = is_mentioned or is_reply_to_bot
        is_keyword_hit = (
            not is_direct
            and self._config.natural_chat_enabled
            and not text.startswith("/")
            and _contains_trigger_keyword(text, self._config.bot_trigger_keywords)
        )

        is_chime_in = False
        ambient_snapshot: tuple[str, ...] = ()

        if is_direct:
            parsed = parse_command(text, natural_chat=self._config.natural_chat_enabled)
            if parsed is None:
                return False
            command, argument = parsed
            if command == "clear" and not is_vip:
                logger.info("Non-VIP group member %s ignored for memory clear.", sender_id)
                return False
            if command != "ping" and not self._check_and_mark_group_cooldown(
                account_id, target_id, sender_id, is_vip, now
            ):
                return False
        elif is_keyword_hit:
            command, argument = ("chat", text)
            if not self._check_and_mark_group_cooldown(
                account_id, target_id, sender_id, is_vip, now
            ):
                return False
            ambient_snapshot = tuple(ambient_buf)
        else:
            # Ambient group message without @, quote-reply, or keyword -> low-frequency chime-in
            self._group_msgs_since_reply[target_id] = (
                self._group_msgs_since_reply.get(target_id, 0) + 1
            )
            if not self._should_chime_in(target_id, text, now):
                return False
            is_chime_in = True
            command, argument = ("chat", text)
            ambient_snapshot = tuple(ambient_buf)
            self._group_other_last_trigger[target_id] = now

        # Any group reply resets ambient chime-in counters so bot doesn't double-talk
        self._group_msgs_since_reply[target_id] = 0
        self._group_last_chime[target_id] = now

        wants_voice = (
            detect_voice_intent(argument)
            if (command in {"chat", "ask"} and not is_chime_in)
            else False
        )
        task = CommandTask(
            request_id=uuid.uuid4().hex[:10],
            account_id=account_id,
            connection_id=session.connection_id,
            chat_type=chat_type,
            target_id=target_id,
            sender_id=sender_id,
            sender_name=sender_name,
            message_id=message_id,
            command=command,
            argument=argument,
            wants_voice=wants_voice,
            is_chime_in=is_chime_in,
            ambient_context=ambient_snapshot,
            enqueued_monotonic=now,
        )
        return await self._enqueue(task)

    def _check_and_mark_group_cooldown(
        self,
        account_id: str,
        group_id: str,
        sender_id: str,
        is_vip: bool,
        now: float,
    ) -> bool:
        if is_vip:
            cooldown = self._config.group_cooldown_sec
            tracker = self._group_vip_last_trigger
        else:
            cooldown = self._config.group_other_cooldown_sec
            tracker = self._group_other_last_trigger
        if cooldown > 0:
            last = tracker.get(group_id)
            if last is not None and (now - last) < cooldown:
                remaining = cooldown - (now - last)
                detail = f"sender={sender_id} vip={is_vip} remaining={remaining:.1f}s/{cooldown:.0f}s"
                logger.info("Group cooldown skipped: group=%s %s", group_id, detail)
                if self._on_skip is not None:
                    self._on_skip(account_id, f"group:{group_id}", "cooldown", detail)
                return False
            tracker[group_id] = now
        return True

    def _should_chime_in(self, group_id: str, text: str, now: float) -> bool:
        if not self._config.natural_chat_enabled or not self._config.group_chime_enabled:
            return False
        if text.startswith("/") or len(text) < 4:
            return False
        if self._group_msgs_since_reply.get(group_id, 0) < self._config.group_chime_min_msgs:
            return False
        last_chime = self._group_last_chime.get(group_id)
        if last_chime is not None and (now - last_chime) < self._config.group_chime_cooldown_sec:
            return False
        if self._config.group_chime_prob <= 0.0:
            return False
        roll = self._random()
        if roll < self._config.group_chime_prob:
            logger.info(
                "Group chime-in triggered: group=%s msgs=%d roll=%.2f<%.2f",
                group_id,
                self._group_msgs_since_reply.get(group_id, 0),
                roll,
                self._config.group_chime_prob,
            )
            return True
        return False
