from __future__ import annotations

import asyncio
import logging
import sqlite3
import random
import time
import uuid
from collections import OrderedDict, deque
from enum import Enum
from weakref import WeakValueDictionary
from typing import Any, Awaitable, Callable

from . import _group_message, _message_content, _poke_notice
from ._group_policy import GroupPolicy
from ._memory_intelligence import is_explicit_memory_request
from ._group_understanding import GroupContextTracker
from ._proactive import ProactiveEngine, detect_proactive_opt_out, detect_proactive_resubscribe
from .config import BridgeConfig
from .models import ChatType, CommandTask, SessionState
from .settings import AccountSettingsStore
from .tts_client import parse_say_emotion_prefix

# Keep the original handlers import paths for callers.
from ._group_message import (
    detect_summary_intent,
    parse_summary_scope,
)
from ._message_content import (
    MAX_IMAGE_URL_CHARS,
    MessageCacheKey,
    _extract_sender_id,
    _extract_sender_name,
    _format_group_speaker_tag,
    detect_voice_intent,
    extract_message_content,
    extract_message_parts,
    extract_text_and_mentions,
    parse_command,
)
from ._poke_notice import POKE_REPLIES, POKE_SPAM_WARNINGS
from ._rich_message import FORWARD_UNAVAILABLE, FetchForwardCallback, resolve_forward_context

logger = logging.getLogger(__name__)


def _event_chat_key(event: dict[str, Any]) -> str | None:
    if event.get("post_type") == "notice":
        group_id = str(event.get("group_id") or "").strip()
        sender = str(event.get("user_id") or "").strip()
        return f"group:{group_id}" if group_id else f"private:{sender}"
    message_type = str(event.get("message_type", "")).strip().lower()
    if message_type == "group":
        return f"group:{str(event.get('group_id', '')).strip()}"
    if message_type == "private":
        return f"private:{_extract_sender_id(event)}"
    return None


def _attribute_group_quoted_context(
    quoted_context: str, *, sender_id: str, quoted_sender_id: str, is_reply_to_bot: bool,
) -> str:
    """Name the current speaker and quoted speaker so quotes are never misattributed."""
    if not quoted_context.startswith("（对方引用了"):
        return quoted_context
    current_tag = _format_group_speaker_tag(sender_id)
    updated = quoted_context.replace("（对方引用了", f"（[{current_tag}] 引用了", 1)
    if not is_reply_to_bot and not quoted_sender_id:
        updated = updated.replace("之前的消息", "某位群友的消息", 1)
        updated = updated.replace(" 之前的 一张图片", " 某位群友的 一张图片", 1)
    return updated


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

    def unmark(self, account_id: str, chat_key: str, message_id: str) -> None:
        """Release a message reservation when handling is cancelled before enqueue."""
        if not message_id:
            return
        self._seen.pop((account_id, chat_key, message_id), None)

    def _prune(self, now: float) -> None:
        cutoff = now - self._ttl_sec
        while self._seen:
            _, ts = next(iter(self._seen.items()))
            if ts < cutoff:
                self._seen.popitem(last=False)
            else:
                break


EnqueueCallback = Callable[[CommandTask], Awaitable[bool]]
SkipLogCallback = Callable[[str, str, str, str], None]
FetchMessageCallback = Callable[[str], Awaitable[dict[str, Any] | None]]
FetchGroupHistoryCallback = Callable[..., Awaitable[list[dict[str, Any]]]]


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
        fetch_message: FetchMessageCallback | None = None,
        fetch_group_history: FetchGroupHistoryCallback | None = None,
        fetch_forward_msg: FetchForwardCallback | None = None,
        wall_clock_fn: Callable[[], float] | None = None,
        settings: AccountSettingsStore | None = None,
        proactive: ProactiveEngine | None = None,
        group_tracker: GroupContextTracker | None = None,
    ) -> None:
        self._config = config
        self._settings = settings
        self._proactive = proactive
        self._group_tracker = group_tracker if group_tracker is not None else GroupContextTracker()
        self._enqueue = enqueue
        self._dedup = deduplicator or MessageDeduplicator(ttl_sec=config.dedup_ttl_sec)
        self._random = random_fn or random.random
        self._clock = clock_fn or time.monotonic
        self._wall_clock = wall_clock_fn or time.time
        self._on_skip = on_skip
        self._fetch_message = fetch_message
        self._fetch_group_history = fetch_group_history
        self._fetch_forward_msg = fetch_forward_msg

        self._chat_locks: WeakValueDictionary[tuple[str, str, str], asyncio.Lock] = WeakValueDictionary()
        self._summary_pending: set[str] = set()
        self._repeat_pending: set[str] = set()
        self._group_vip_last_trigger: dict[str, float] = {}
        self._group_other_last_trigger: dict[str, float] = {}
        self._group_last_chime: dict[str, float] = {}
        self._group_msgs_since_reply: dict[str, int] = {}
        self._group_ambient: dict[str, deque[str]] = {}
        self._group_summary_log: dict[str, deque[tuple[float, str, str, str]]] = {}
        self._group_summary_other_last_trigger: dict[str, float] = {}
        self._group_repeat_state: dict[str, tuple[str, set[str], bool]] = {}
        self._group_repeat_last_trigger: dict[str, float] = {}
        self._group_recent_speakers: dict[str, deque[tuple[float, str]]] = {}
        self._bot_sent_msg_ids: OrderedDict[MessageCacheKey, str] = OrderedDict()
        self._seen_msg_index: OrderedDict[MessageCacheKey, tuple[str, str, tuple[str, ...]]] = OrderedDict()
        self._poke_last_trigger: dict[str, float] = {}
        self._poke_last_sender: dict[str, str] = {}
        self._poke_warned_in_cooldown: dict[str, bool] = {}
        self._poke_back_last_trigger: dict[str, float] = {}
        self._poke_last_reply: dict[str, str] = {}
        self._group_ban_until: dict[tuple[str, str], float] = {}

    def record_bot_message_id(
        self,
        message_id: str,
        text: str = "",
        *,
        account_id: str,
        chat_type: str | Enum,
        target_id: str,
    ) -> None:
        _message_content.record_bot_message_id(
            self, message_id, text, account_id=account_id, chat_type=chat_type, target_id=target_id
        )

    def group_ban_remaining_sec(self, group_id: str, now: float | None = None) -> float:
        cur = self._clock() if now is None else now
        max_remaining = 0.0
        for scope in ("self", "all"):
            key = (group_id, scope)
            until = self._group_ban_until.get(key)
            if until is None:
                continue
            remaining = until - cur
            if remaining <= 0:
                self._group_ban_until.pop(key, None)
            elif remaining > max_remaining:
                max_remaining = remaining
        return max_remaining

    def is_group_banned(self, group_id: str, now: float | None = None) -> bool:
        return self.group_ban_remaining_sec(group_id, now) > 0.0

    def _group_quote_lookup_allowed(
        self, group_id: str, sender_id: str, text: str, now: float, policy: GroupPolicy
    ) -> bool:
        if policy.muted or self.is_group_banned(group_id, now):
            return False
        command = parse_command(text, natural_chat=False)
        if command and command[0] == "draw" and sender_id in self._config.allowed_private_qq:
            return False  # Owner draws need neither a quote lookup nor a group cooldown.
        if command and command[0] == "summary" and policy.summary_enabled:
            return False  # Explicit summaries do not consume quote content.
        if command and command[0] == "ping":
            return True  # Group /ping is exempt from the chat cooldown.
        if sender_id in self._config.effective_group_vip_qq():
            last = self._group_vip_last_trigger.get(group_id)
            cooldown = policy.vip_cooldown_sec
        else:
            last = self._group_other_last_trigger.get(group_id)
            cooldown = policy.other_cooldown_sec
        return last is None or now - last >= cooldown

    def _resolve_group_policy(self, group_id: str) -> GroupPolicy:
        if self._settings is None:
            return GroupPolicy.from_config(self._config)
        return self._settings.resolve_group_policy(group_id, self._config)

    def _record_group_muted(self, account_id: str, group_id: str, sender_id: str) -> None:
        detail = f"sender={sender_id}"
        logger.info("Group muted: group=%s %s", group_id, detail)
        if self._on_skip is not None:
            self._on_skip(account_id, f"group:{group_id}", "group_muted", detail)

    def _record_group_banned(
        self, account_id: str, group_id: str, sender_id: str, remaining_sec: float
    ) -> None:
        detail = f"sender={sender_id} remaining={remaining_sec:.0f}s"
        logger.info("Group banned backoff: group=%s %s", group_id, detail)
        if self._on_skip is not None:
            self._on_skip(account_id, f"group:{group_id}", "group_banned", detail)

    def _record_group_at_all(self, account_id: str, group_id: str, sender_id: str) -> None:
        detail = f"sender={sender_id}"
        logger.info("Group @all notice skipped: group=%s %s", group_id, detail)
        if self._on_skip is not None:
            self._on_skip(account_id, f"group:{group_id}", "group_at_all", detail)

    def _record_group_speaker(self, group_id: str, sender_id: str, now: float) -> None:
        _group_message._record_group_speaker(self, group_id, sender_id, now)

    def should_at_in_group(
        self, group_id: str, sender_id: str, since_ts: float = 0.0
    ) -> bool:
        """Return True when multiple people are active/asking so the reply should @sender."""
        return _group_message.should_at_in_group(self, group_id, sender_id, since_ts)

    def _chat_lock(self, account_id: str, connection_id: str, chat_key: str) -> asyncio.Lock:
        # Hold a strong reference through acquisition and dispatch. Idle locks expire
        # automatically once the last owner or cancelled waiter drops its reference.
        key = (account_id, connection_id, chat_key)
        lock = self._chat_locks.get(key)
        if lock is None:
            lock = self._chat_locks[key] = asyncio.Lock()
        return lock

    async def handle_event(self, event: dict[str, Any], session: SessionState) -> bool:
        if not session.connected or not session.authorized or not session.account_id:
            return False
        if not session.connection_id:
            return False
        post_type = event.get("post_type")
        if post_type == "notice":
            chat_key = _event_chat_key(event)
            assert chat_key is not None
            async with self._chat_lock(session.account_id.strip(), session.connection_id, chat_key):
                return await self._handle_notice_event(event, session)
        if post_type != "message":
            return False

        account_id = str(session.account_id).strip()
        raw_self = event.get("self_id")
        event_self_id = "" if raw_self is None else str(raw_self).strip()
        if event_self_id in {"", "0"}:
            # Some OneBot implementations omit or zero out self_id; trust the session.
            event_self_id = account_id
        if event_self_id != account_id:
            logger.debug(
                "Ignoring message for another self_id: account=%s self_id=%s",
                account_id,
                event_self_id,
            )
            return False

        sender_id = _extract_sender_id(event)
        if not sender_id or sender_id == account_id:
            return False
        sender = event.get("sender")
        is_bot = (sender_id in self._config.ignored_bot_qq or event.get("is_bot") is True
                  or isinstance(sender, dict) and sender.get("is_bot") is True)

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

        try:
            async with self._chat_lock(account_id, session.connection_id, chat_key):
                return await self._handle_message(event, session, account_id, chat_type, target_id,
                                                  sender_id, message_id, is_bot=is_bot)
        except asyncio.CancelledError:
            if message_id:
                self._dedup.unmark(account_id, chat_key, message_id)
            raise

    async def _handle_message(
        self, event: dict[str, Any], session: SessionState, account_id: str,
        chat_type: ChatType, target_id: str, sender_id: str, message_id: str, *, is_bot: bool = False,
    ) -> bool:
        assert session.connection_id
        raw_msg_segments = event.get("message")
        content = _message_content._parse_message(
            raw_msg_segments,
            collect_forwards=True,
            self_id=account_id,
            max_image_bytes=self._config.vision_max_bytes,
            max_images=self._config.vision_max_images,
        )
        policy = self._resolve_group_policy(target_id) if chat_type == "group" else None
        now = self._clock()
        plain_text, mentions = content.plain_text, content.mentions
        reply_ids, own_image_urls = content.reply_ids, content.image_urls
        forward_ids = content.forward_ids
        if is_bot:
            if chat_type == "group":
                self._group_tracker.record_message(
                    target_id, sender_id, plain_text, now, is_bot=True, mentions=mentions,
                    is_reply=bool(reply_ids),
                )
            return False
        proactive_saved = None
        if self._proactive is not None:
            # Apply immediately even if the queue is full. A delayed reply must
            # never replay an older command over a more recent preference.
            refusal, scene = detect_proactive_opt_out(plain_text)
            resume, restored = detect_proactive_resubscribe(plain_text)
            if refusal:
                proactive_saved = self._proactive.opt_out_user(account_id, sender_id, scene, source="user")
            elif resume:
                proactive_saved = self._proactive.resubscribe_user(account_id, sender_id, restored)
            try:
                self._proactive.record_user_activity(account_id, sender_id)
            except (sqlite3.Error, OSError):
                logger.warning("Proactive activity could not be recorded.")
        allow_lookup = policy is None or (not reply_ids and not forward_ids) or self._group_quote_lookup_allowed(
            target_id, sender_id, plain_text, now, policy
        )
        lookup_budget_sec = min(max(float(self._config.onebot_action_timeout_sec), 5.0), 20.0)
        lookup_deadline = asyncio.get_running_loop().time() + lookup_budget_sec
        is_reply_to_bot = False
        quoted_sender_id = ""
        quoted_context = ""
        quoted_image_urls: tuple[str, ...] = ()
        if reply_ids:
            try:
                async with asyncio.timeout_at(lookup_deadline):
                    is_reply_to_bot, quoted_sender_id, quoted_context, quoted_image_urls = (
                        await _message_content._resolve_quoted(
                            self, reply_ids, account_id, chat_type, target_id, allow_lookup=allow_lookup
                        )
                    )
            except TimeoutError:
                logger.warning("Quote lookup exceeded shared event budget for %s:%s.", chat_type, target_id)
        if quoted_context and chat_type == "group":
            quoted_context = _attribute_group_quoted_context(
                quoted_context,
                sender_id=sender_id,
                quoted_sender_id=quoted_sender_id,
                is_reply_to_bot=is_reply_to_bot,
            )
        is_direct_for_forward = (
            chat_type == "private"
            or account_id in mentions
            or is_reply_to_bot
        )
        forward_context = ""
        if forward_ids and is_direct_for_forward and allow_lookup:
            try:
                async with asyncio.timeout_at(lookup_deadline):
                    forward_context = await resolve_forward_context(
                        forward_ids,
                        self._fetch_forward_msg,
                        owns_record=lambda record: (
                            "self_id" in record
                            and _message_content._quote_belongs_to_chat(record, account_id, chat_type, target_id)
                        ),
                    )
            except TimeoutError:
                logger.warning("Forward lookup exceeded shared event budget for %s:%s.", chat_type, target_id)
                forward_context = FORWARD_UNAVAILABLE
        if forward_context:
            quoted_context = (
                f"{quoted_context}\n{forward_context}" if quoted_context else forward_context
            )
        rich_text = content.render(
            strip_leading_at_qq=quoted_sender_id if reply_ids else "",
            include_other_at_names=True,
        )
        combined_images = tuple(
            url
            for url in dict.fromkeys([*own_image_urls, *quoted_image_urls])
            if len(url) <= MAX_IMAGE_URL_CHARS
        )[: self._config.vision_max_images]

        # Cache every incoming message (including pure-image/forward messages!) so later quotes find it in 0ms
        cache_preview = rich_text or forward_context
        if message_id and (cache_preview or own_image_urls):
            key = _message_content._message_cache_key(account_id, chat_type, target_id, message_id)
            _message_content._cache_seen_message(self, key, sender_id, cache_preview, own_image_urls)

        now = self._clock()
        if chat_type == "group":
            self._group_tracker.record_message(
                target_id, sender_id, plain_text, now, mentions=mentions, is_reply=bool(reply_ids),
                quoted_sender_id=quoted_sender_id,
            )

        is_quote_only_mention = bool(
            not rich_text and chat_type == "group" and reply_ids and account_id in mentions
        )
        is_private_image_only = bool(
            not rich_text and chat_type == "private" and combined_images and self._config.vision_enabled
        )
        is_private_forward_only = bool(
            not rich_text and chat_type == "private" and forward_context
        )
        is_group_image_mention = bool(
            not rich_text
            and chat_type == "group"
            and account_id in mentions
            and combined_images
            and self._config.vision_enabled
        )
        is_group_forward_mention = bool(
            not rich_text
            and chat_type == "group"
            and (account_id in mentions or is_reply_to_bot)
            and forward_context
        )
        if not rich_text and not (
            is_quote_only_mention
            or is_private_image_only
            or is_private_forward_only
            or is_group_image_mention
            or is_group_forward_mention
            or (policy is not None and (policy.muted or self.is_group_banned(target_id, now)))
        ):
            if chat_type == "group":
                self._group_repeat_state.pop(target_id, None)
            return False

        sender_name = _extract_sender_name(event, sender_id)
        has_message_context = not content.repeat_segments

        if chat_type == "private":
            if not rich_text:
                if not self._config.natural_chat_enabled:
                    return False
                if quoted_context == FORWARD_UNAVAILABLE and not (combined_images and self._config.vision_enabled):
                    command, argument = ("forward_notice", FORWARD_UNAVAILABLE)
                elif forward_context:
                    command, argument = ("chat", "请看看我转发的这段聊天记录，自然评价或回应一下。")
                else:
                    command, argument = ("chat", "请看看这张图，自然评价或回应一下。")
            else:
                parsed = (
                    ("chat", rich_text) if proactive_saved is not None or is_explicit_memory_request(rich_text)
                    else parse_command(rich_text, natural_chat=self._config.natural_chat_enabled)
                )
                if parsed is None:
                    return False
                command, argument = parsed
            if command == "summary":
                return False
            voice_emotion = ""
            if command == "say":
                voice_emotion, cleaned_say = parse_say_emotion_prefix(argument)
                if not cleaned_say:
                    return False
                argument = cleaned_say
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
                voice_emotion=voice_emotion,
                quoted_context=quoted_context,
                image_urls=combined_images if self._config.vision_enabled else (),
                enqueued_monotonic=now,
                is_quote_only=not plain_text and bool(quoted_context),
                proactive_saved=proactive_saved,
                has_message_context=has_message_context,
                is_forwarded=bool(forward_ids),
                is_bot_text=(sender_id == account_id),
                has_quote=bool(reply_ids),
            )
            return await self._enqueue(task)

        assert policy is not None
        return await _group_message._handle_group_message(
            self,
            event,
            session,
            proactive_saved=proactive_saved,
            account_id=account_id,
            target_id=target_id,
            sender_id=sender_id,
            sender_name=sender_name,
            message_id=message_id,
            raw_msg_segments=content.repeat_segments,
            plain_text=plain_text,
            rich_text=rich_text,
            mentions=mentions,
            is_reply_to_bot=is_reply_to_bot,
            quoted_context=quoted_context,
            combined_images=combined_images,
            now=now,
            policy=policy,
            quoted_sender_id=quoted_sender_id,
            has_message_context=has_message_context,
            is_forwarded=bool(forward_ids),
            has_quote=bool(reply_ids),
        )

    def _check_group_cooldown(
        self,
        account_id: str,
        group_id: str,
        sender_id: str,
        is_vip: bool,
        now: float,
        policy: GroupPolicy | None = None,
    ) -> bool:
        return _group_message._check_group_cooldown(
            self, account_id, group_id, sender_id, is_vip, now,
            policy or self._resolve_group_policy(group_id),
        )

    def _check_summary_cooldown(
        self,
        account_id: str,
        group_id: str,
        sender_id: str,
        is_vip: bool,
        now: float,
    ) -> bool:
        return _group_message._check_summary_cooldown(
            self, account_id, group_id, sender_id, is_vip, now
        )

    def _update_and_check_group_repeat(
        self,
        *,
        account_id: str,
        group_id: str,
        sender_id: str,
        plain_text: str,
        raw_segments: Any,
        is_direct: bool,
        now: float,
        policy: GroupPolicy | None = None,
    ) -> str | None:
        return _group_message._update_and_check_group_repeat(
            self,
            account_id=account_id,
            group_id=group_id,
            sender_id=sender_id,
            plain_text=plain_text,
            raw_segments=raw_segments,
            is_direct=is_direct,
            now=now,
            policy=policy or self._resolve_group_policy(group_id),
        )

    async def _collect_group_summary_lines(
        self,
        group_id: str,
        account_id: str,
        *,
        count: int,
        window_sec: float | None,
        exclude_msg_id: str = "",
    ) -> list[str]:
        return await _group_message._collect_group_summary_lines(
            self, group_id, account_id, count=count, window_sec=window_sec, exclude_msg_id=exclude_msg_id
        )

    def _should_chime_in(
        self, group_id: str, text: str, now: float, policy: GroupPolicy | None = None, *,
        account_id: str = "", sender_id: str = "", bot_nickname: str = "",
    ) -> bool:
        return _group_message._should_chime_in(
            self, group_id, text, now, policy or self._resolve_group_policy(group_id),
            account_id=account_id, sender_id=sender_id, bot_nickname=bot_nickname,
        )

    def _pick_poke_reply(self, chat_key: str, pool: tuple[str, ...]) -> str:
        return _poke_notice._pick_poke_reply(self, chat_key, pool)

    async def _handle_notice_event(self, event: dict[str, Any], session: SessionState) -> bool:
        return await _poke_notice._handle_notice_event(
            self,
            event,
            session,
            get_reply_pool=lambda is_warning: POKE_SPAM_WARNINGS if is_warning else POKE_REPLIES,
        )
