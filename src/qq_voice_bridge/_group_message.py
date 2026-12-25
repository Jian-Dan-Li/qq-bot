"""Group message routing, participation, summaries, and repeats."""
from __future__ import annotations

import logging
import math
import re
import uuid
from collections import deque
from datetime import datetime
from typing import TYPE_CHECKING, Any, cast

from ._group_policy import GroupPolicy
from ._group_understanding import evaluate_chime_in
from ._proactive import ProactiveRequest, allows_generation, detect_proactive_opt_out
from ._memory_intelligence import is_explicit_memory_request
from ._message_content import (
    _CQ_TAG_RE,
    _extract_sender_id,
    _format_group_speaker_tag,
    detect_voice_intent,
    extract_message_content,
    parse_command,
)
from ._rich_message import FORWARD_CONTEXT_HEADER, FORWARD_UNAVAILABLE
from .models import CommandTask, SessionState
from .tts_client import parse_say_emotion_prefix

if TYPE_CHECKING:
    from .handlers import MessageHandler

logger = logging.getLogger(f"{__package__}.handlers")

# A larger ring is allocated only for opted-in groups. The LLM input is sampled separately.
DIGEST_BUFFER_SIZE = 4096

_SUMMARY_NATURAL_RE = re.compile(
    r"(?:(?:总结|概括|省流|梳理)(?:一下|下)?(?:最近|刚才|今天|群里|群聊)?(?:(\d{1,3})\s*(?:条|句)|(\d+(?:\.\d+)?)\s*(?:小时|h|H|分钟|分|m|M))?(?:群聊|群里|刚才|最近|今天|聊天|话题|记录|内容|聊了啥|说了啥)?|"
    r"(?:最近|刚才|今天)(?:(\d+(?:\.\d+)?)\s*(?:小时|h|H|分钟|分|m|M))?(?:群里)?(?:聊了啥|说了啥|讨论了啥)|"
    r"(?:群聊总结|爬楼总结|省流|来个总结|帮我总结一下|帮我总结下))"
)
_SUMMARY_SCOPE_TIME_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*(小时|h|分钟|分|m)\s*$", flags=re.IGNORECASE
)
_SUMMARY_SCOPE_COUNT_RE = re.compile(r"^\s*(\d{1,4})\s*(?:条|句|条消息)?\s*$")
_SUMMARY_NOISE_RE = re.compile(r"^[\s\W_]+$")
OWNER_ONLY_COMMANDS: frozenset[str] = frozenset({"role", "silent", "active", "status", "model"})


def _contains_trigger_keyword(text: str, keywords: frozenset[str]) -> bool:
    lower = text.lower()
    for kw in keywords:
        if kw and kw.lower() in lower:
            return True
    return False


def _format_ambient_text(text: str, mentions: set[str], account_id: str) -> str:
    """Attribute @ targets explicitly so group background never loses who was addressed."""
    targets: list[str] = []
    for mention in sorted(mentions):
        if not mention or mention == account_id:
            continue
        label = "@全体成员" if mention == "all" else f"@{_format_group_speaker_tag(mention)}"
        if label not in targets:
            targets.append(label)
    body = text.strip()
    if not targets:
        return body
    return f"{' '.join(targets)} {body}".strip()


def parse_summary_scope(
    raw_arg: str,
    *,
    default_count: int = 100,
    max_count: int = 300,
) -> tuple[int, float | None, str]:
    """Parse `/总结` scope into (max_msgs_to_fetch, window_sec_or_none, display_label)."""
    clean = raw_arg.strip()
    if not clean:
        eff = max(10, min(default_count, max_count))
        return eff, None, f"最近 {eff} 条"

    m_time = _SUMMARY_SCOPE_TIME_RE.match(clean)
    if m_time:
        val = float(m_time.group(1))
        unit = m_time.group(2).lower()
        if unit in {"小时", "h"}:
            sec = max(300.0, min(val * 3600.0, 86400.0))
            hrs = sec / 3600.0
            label_num = int(hrs) if hrs.is_integer() else round(hrs, 1)
            return max_count, sec, f"最近 {label_num} 小时"
        sec = max(300.0, min(val * 60.0, 86400.0))
        mins = int(round(sec / 60.0))
        return max_count, sec, f"最近 {mins} 分钟"

    m_cnt = _SUMMARY_SCOPE_COUNT_RE.match(clean)
    if m_cnt:
        cnt = max(10, min(int(m_cnt.group(1)), max_count))
        return cnt, None, f"最近 {cnt} 条"

    eff = max(10, min(default_count, max_count))
    return eff, None, f"最近 {eff} 条"


def detect_summary_intent(text: str) -> tuple[bool, str]:
    """Detect natural-language group summary requests and extract optional scope argument."""
    stripped = text.strip()
    if not stripped or len(stripped) > 28 or stripped.startswith("/"):
        return False, ""
    if not re.search(r"(总结|概括|省流|爬楼|聊了啥|说了啥|讨论了啥)", stripped):
        return False, ""
    # Avoid hijacking non-group summary requests like "总结一下这篇文章"
    if re.search(r"(文章|代码|这段|这张|上面|论文|文档|链接|视频|新闻)", stripped):
        return False, ""
    m = _SUMMARY_NATURAL_RE.search(stripped)
    if not m:
        return False, ""
    if m.group(1):
        return True, m.group(1)
    if m.group(2):
        # Preserve unit from matched substring
        unit_m = re.search(r"\d+(?:\.\d+)?\s*(?:小时|h|H|分钟|分|m|M)", stripped)
        return True, unit_m.group(0) if unit_m else ""
    if m.group(3):
        unit_m = re.search(r"\d+(?:\.\d+)?\s*(?:小时|h|H|分钟|分|m|M)", stripped)
        return True, unit_m.group(0) if unit_m else ""
    return True, ""


def _sanitize_summary_speaker(event: dict[str, Any], sender_id: str) -> str:
    raw = ""
    sender = event.get("sender")
    if isinstance(sender, dict):
        for field in ("card", "nickname"):
            val = sender.get(field)
            if isinstance(val, str) and val.strip():
                raw = val.strip()
                break
    if raw:
        cleaned = re.sub(r"[\r\n\t\[\]【】<>:`\"'\\]", "", raw).strip()
        if cleaned:
            return cleaned[:12]
    return _format_group_speaker_tag(sender_id)


def _is_summary_noise(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.startswith(
        ("/总结", "/summary", "/ping", "/clear", "/reset", "/role", "/人设", "/silent", "/静音", "/active", "/恢复", "/status", "/状态", "/model", "/模型", "/draw", "/画图")
    ):
        return True
    if len(stripped) <= 1 and _SUMMARY_NOISE_RE.match(stripped):
        return True
    return False


def _is_valid_summary_epoch(ts: Any) -> bool:
    # Check the range before math.isfinite, which converts integers to floats.
    return (
        isinstance(ts, (int, float))
        and not isinstance(ts, bool)
        and 0 <= ts < 253_402_214_400  # Start of 9999-12-31 UTC, with room for local offsets.
        and math.isfinite(ts)
    )


def _extract_event_epoch(event: dict[str, Any], fallback_epoch: float) -> float:
    raw = event.get("time")
    if _is_valid_summary_epoch(raw) and raw > 1_000_000_000:
        return float(raw)
    return fallback_epoch


def _is_pure_text_message(message: Any) -> bool:
    if not isinstance(message, list) or not message:
        return False
    has_text = False
    for seg in message:
        if not isinstance(seg, dict) or seg.get("type") != "text":
            return False
        data = seg.get("data")
        if isinstance(data, dict) and isinstance(data.get("text"), str) and data["text"].strip():
            has_text = True
    return has_text


async def _handle_group_message(
    handler: MessageHandler,
    event: dict[str, Any],
    session: SessionState,
    *,
    account_id: str,
    target_id: str,
    sender_id: str,
    sender_name: str,
    message_id: str,
    raw_msg_segments: Any,
    plain_text: str,
    rich_text: str,
    mentions: set[str],
    is_reply_to_bot: bool,
    quoted_context: str,
    combined_images: tuple[str, ...],
    now: float,
    policy: GroupPolicy,
    quoted_sender_id: str = "",
    has_message_context: bool = False,
    proactive_saved: bool | None = None,
    is_forwarded: bool = False,
    has_quote: bool = False,
) -> bool:
    is_vip = sender_id in handler._config.effective_group_vip_qq()
    is_owner = sender_id in handler._config.allowed_private_qq
    ban_remaining = handler.group_ban_remaining_sec(target_id, now)

    # Owner-only zero-cost quick commands work even when group is muted (unless QQ-banned).
    owner_slash = parse_command(rich_text, natural_chat=False) if rich_text else None
    if owner_slash is not None and owner_slash[0] in OWNER_ONLY_COMMANDS:
        if ban_remaining > 0:
            handler._group_repeat_state.pop(target_id, None)
            handler._record_group_banned(account_id, target_id, sender_id, ban_remaining)
            return False
        if not is_owner:
            logger.info("Non-owner group member %s ignored for owner command /%s.", sender_id, owner_slash[0])
            return False
        handler._group_repeat_state.pop(target_id, None)
        task = CommandTask(
            request_id=uuid.uuid4().hex[:10],
            account_id=account_id,
            connection_id=cast(str, session.connection_id),
            chat_type="group",
            target_id=target_id,
            sender_id=sender_id,
            sender_name=sender_name,
            message_id=message_id,
            command=owner_slash[0],
            argument=owner_slash[1],
            enqueued_monotonic=now,
        )
        return await handler._enqueue(task)

    ambient_buf = handler._group_ambient.setdefault(target_id, deque(maxlen=8))
    speaker_tag = _format_group_speaker_tag(sender_id)
    is_draw = owner_slash is not None and owner_slash[0] == "draw"
    memory_request = policy.long_memory_enabled and bool(rich_text) and is_explicit_memory_request(rich_text)
    ambient_text = _format_ambient_text(plain_text, mentions, account_id)
    if ambient_text and not is_draw and not memory_request:
        ambient_buf.append(f"[{speaker_tag}]: {ambient_text}")
    handler._record_group_speaker(target_id, sender_id, now)

    size = handler._config.group_summary_buffer_size
    if policy.digest_enabled:
        size = max(size, DIGEST_BUFFER_SIZE)
    summary_buf = handler._group_summary_log.get(target_id)
    if summary_buf is None or summary_buf.maxlen != size:
        summary_buf = deque(summary_buf or (), maxlen=size)
        handler._group_summary_log[target_id] = summary_buf
    msg_epoch = _extract_event_epoch(event, handler._wall_clock())
    summary_speaker = _sanitize_summary_speaker(event, sender_id)

    is_mentioned = account_id in mentions
    preference = proactive_saved is not None or (
        handler._proactive is not None and detect_proactive_opt_out(plain_text)[0]
    )
    is_direct = is_mentioned or is_reply_to_bot or memory_request or preference
    is_at_all_only = ("all" in mentions) and not is_direct
    other_member_mentions = mentions - {account_id, "all"}
    if quoted_sender_id:
        # QQ auto-prepends @quoted_sender when quoting; that is not a targeted @.
        other_member_mentions.discard(quoted_sender_id)
    is_at_other_only = (
        bool(other_member_mentions)
        and not is_mentioned
        and not is_reply_to_bot
    )
    is_keyword_hit = (
        not policy.muted
        and ban_remaining <= 0
        and not is_at_all_only
        and not is_at_other_only
        and policy.keyword_enabled
        and not is_direct
        and bool(rich_text)
        and handler._config.natural_chat_enabled
        and not rich_text.startswith("/")
        and _contains_trigger_keyword(rich_text, handler._config.bot_trigger_keywords)
    )

    # Check explicit /总结 or /summary (works with or without @bot) and natural summary requests
    summary_arg: str | None = None
    if (
        not policy.muted
        and ban_remaining <= 0
        and not is_at_all_only
        and policy.summary_enabled
        and rich_text
    ):
        slash_parsed = parse_command(rich_text, natural_chat=False)
        if slash_parsed is not None and slash_parsed[0] == "summary":
            summary_arg = slash_parsed[1]
        elif (
            (is_direct or is_keyword_hit)
            and not quoted_context
            and not combined_images
        ):
            is_sum_intent, extracted_scope = detect_summary_intent(rich_text)
            if is_sum_intent:
                summary_arg = extracted_scope

    if not is_draw and not memory_request and summary_arg is None and plain_text and not _is_summary_noise(plain_text):
        summary_buf.append((msg_epoch, message_id, summary_speaker, plain_text[:160]))

    if policy.muted:
        handler._group_repeat_state.pop(target_id, None)
        handler._record_group_muted(account_id, target_id, sender_id)
        return False

    if ban_remaining > 0:
        handler._group_repeat_state.pop(target_id, None)
        handler._record_group_banned(account_id, target_id, sender_id, ban_remaining)
        return False

    if is_at_all_only:
        handler._group_repeat_state.pop(target_id, None)
        handler._record_group_at_all(account_id, target_id, sender_id)
        return False

    if summary_arg is not None:
        handler._group_repeat_state.pop(target_id, None)
        if not handler._check_summary_cooldown(
            account_id, target_id, sender_id, is_vip, now
        ):
            return False
        if target_id in handler._summary_pending:
            return False
        handler._summary_pending.add(target_id)
        try:
            req_count, window_sec, base_label = parse_summary_scope(
                summary_arg,
                default_count=handler._config.group_summary_default_count,
                max_count=handler._config.group_summary_max_count,
            )
            lines = await handler._collect_group_summary_lines(
                target_id,
                account_id,
                count=req_count,
                window_sec=window_sec,
                exclude_msg_id=message_id,
            )
            scope_label = f"{base_label}，共 {len(lines)} 条" if lines else base_label
            task = CommandTask(
                request_id=uuid.uuid4().hex[:10],
                account_id=account_id,
                connection_id=cast(str, session.connection_id),
                chat_type="group",
                target_id=target_id,
                sender_id=sender_id,
                sender_name=sender_name,
                message_id=message_id,
                command="summary",
                argument=scope_label,
                ambient_context=tuple(lines),
                enqueued_monotonic=now,
            )
            if not await handler._enqueue(task):
                return False
            if not is_vip and handler._config.group_summary_cooldown_sec > 0:
                handler._group_summary_other_last_trigger[target_id] = handler._clock()
            return True
        finally:
            handler._summary_pending.discard(target_id)

    if is_draw:
        if not (is_owner or is_direct or policy.image_gen_enabled):
            handler._group_repeat_state.pop(target_id, None)
            return False
        is_direct = True

    # +1 Repeat detection: when >= N distinct senders consecutively send the same pure text
    repeat_text = handler._update_and_check_group_repeat(
        account_id=account_id,
        group_id=target_id,
        sender_id=sender_id,
        plain_text=plain_text,
        raw_segments=raw_msg_segments,
        is_direct=is_direct,
        now=now,
        policy=policy,
    )
    if repeat_text is not None:
        if target_id in handler._repeat_pending:
            return False
        streak = handler._group_repeat_state[target_id]
        task = CommandTask(
            request_id=uuid.uuid4().hex[:10],
            account_id=account_id,
            connection_id=cast(str, session.connection_id),
            chat_type="group",
            target_id=target_id,
            sender_id=sender_id,
            sender_name=sender_name,
            message_id=message_id,
            command="repeat",
            argument=repeat_text,
            enqueued_monotonic=now,
        )
        handler._repeat_pending.add(target_id)
        try:
            if not await handler._enqueue(task):
                return False
            if handler._group_repeat_state.get(target_id) is streak:
                handler._group_repeat_state[target_id] = (streak[0], streak[1], True)
            handler._group_repeat_last_trigger[target_id] = handler._clock()
            handler._group_msgs_since_reply[target_id] = 0
            handler._group_last_chime[target_id] = now
            return True
        finally:
            handler._repeat_pending.discard(target_id)

    is_chime_in = False
    ambient_snapshot: tuple[str, ...] = ()

    if is_direct:
        if not rich_text:
            if not handler._config.natural_chat_enabled:
                return False
            if combined_images and handler._config.vision_enabled:
                command, argument = ("chat", "请看看这张图，自然评价或回应一下。")
            elif quoted_context == FORWARD_UNAVAILABLE:
                command, argument = ("forward_notice", FORWARD_UNAVAILABLE)
            elif quoted_context:
                if quoted_context.startswith(FORWARD_CONTEXT_HEADER):
                    command, argument = ("chat", "请看看我转发的这段聊天记录，直接自然回应一下。")
                else:
                    command, argument = ("chat", "请看我引用的上面这条消息，直接自然回应一下。")
            else:
                return False
        elif memory_request or preference:
            command, argument = ("chat", rich_text)
        else:
            parsed = parse_command(rich_text, natural_chat=handler._config.natural_chat_enabled)
            if parsed is None:
                return False
            command, argument = parsed
        if command in {"clear", "say"} and not is_vip:
            logger.info("Non-VIP group member %s ignored for VIP-only command /%s.", sender_id, command)
            return False
        if command == "summary":
            return False
        exempt = command == "ping" or (is_draw and is_owner)
        if not exempt and not handler._check_group_cooldown(
            account_id, target_id, sender_id, is_vip, now, policy
        ):
            return False
    elif is_keyword_hit:
        if handler._proactive is not None:
            decision = handler._proactive.evaluate(ProactiveRequest(
                kind="keyword", account_id=account_id, user_id=sender_id, group_id=target_id,
            ))
            if not decision.allowed and decision.reason != "disabled":
                return False
        command, argument = ("chat", rich_text)
        if not handler._check_group_cooldown(
            account_id, target_id, sender_id, is_vip, now, policy
        ):
            return False
        ambient_snapshot = tuple(ambient_buf)
    else:
        # Targeted member-to-member @ exchanges are not ambient chatter for the bot.
        if is_at_other_only:
            return False
        # Ambient group message without @, quote-reply, or keyword -> low-frequency chime-in
        handler._group_msgs_since_reply[target_id] = (
            handler._group_msgs_since_reply.get(target_id, 0) + 1
        )
        if not handler._should_chime_in(
            target_id, plain_text, now, policy, account_id=account_id, sender_id=sender_id,
            bot_nickname=session.nickname or "",
        ):
            return False
        is_chime_in = True
        command, argument = ("chat", plain_text)
        ambient_snapshot = tuple(ambient_buf)

    voice_emotion = ""
    if command == "say":
        voice_emotion, cleaned_say = parse_say_emotion_prefix(argument)
        if not cleaned_say:
            return False
        argument = cleaned_say

    wants_voice = (
        detect_voice_intent(argument)
        if (command in {"chat", "ask"} and not is_chime_in)
        else False
    )
    task_images = (
        combined_images
        if (handler._config.vision_enabled and not is_chime_in)
        else ()
    )
    task = CommandTask(
        request_id=uuid.uuid4().hex[:10],
        account_id=account_id,
        connection_id=cast(str, session.connection_id),
        chat_type="group",
        target_id=target_id,
        sender_id=sender_id,
        sender_name=sender_name,
        message_id=message_id,
        command=command,
        argument=argument,
        wants_voice=wants_voice,
        voice_emotion=voice_emotion,
        is_chime_in=is_chime_in,
        quoted_context=quoted_context,
        image_urls=task_images,
        ambient_context=ambient_snapshot,
        enqueued_monotonic=now,
        is_quote_only=not plain_text and bool(quoted_context),
        trigger_kind="keyword" if is_keyword_hit else "",
        proactive_saved=proactive_saved,
        has_message_context=has_message_context,
        is_forwarded=is_forwarded,
        is_bot_text=(sender_id == account_id),
        has_quote=has_quote,
    )
    if not await handler._enqueue(task):
        return False
    committed_at = handler._clock()
    cooldown_exempt = command == "ping" or (is_draw and is_owner)
    if is_chime_in or (
        not is_vip and not cooldown_exempt and policy.other_cooldown_sec > 0
    ):
        handler._group_other_last_trigger[target_id] = committed_at
    elif is_vip and not cooldown_exempt and policy.vip_cooldown_sec > 0:
        handler._group_vip_last_trigger[target_id] = committed_at
    handler._group_msgs_since_reply[target_id] = 0
    handler._group_last_chime[target_id] = committed_at
    return True


def _record_group_speaker(handler: MessageHandler, group_id: str, sender_id: str, now: float) -> None:
    window = handler._config.group_at_crowd_window_sec
    buf = handler._group_recent_speakers.setdefault(group_id, deque(maxlen=64))
    buf.append((now, sender_id))
    if window > 0:
        cutoff = now - window
        while buf and buf[0][0] < cutoff:
            buf.popleft()


def should_at_in_group(
    handler: MessageHandler, group_id: str, sender_id: str, since_ts: float = 0.0
) -> bool:
    min_speakers = handler._config.group_at_min_speakers
    window = handler._config.group_at_crowd_window_sec
    if min_speakers <= 0 or window <= 0:
        return False

    buf = handler._group_recent_speakers.get(group_id)
    if not buf:
        return False

    now = handler._clock()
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


def _check_group_cooldown(
    handler: MessageHandler,
    account_id: str,
    group_id: str,
    sender_id: str,
    is_vip: bool,
    now: float,
    policy: GroupPolicy,
) -> bool:
    if is_vip:
        cooldown = policy.vip_cooldown_sec
        tracker = handler._group_vip_last_trigger
    else:
        cooldown = policy.other_cooldown_sec
        tracker = handler._group_other_last_trigger
    if cooldown > 0:
        last = tracker.get(group_id)
        if last is not None and (now - last) < cooldown:
            remaining = cooldown - (now - last)
            detail = f"sender={sender_id} vip={is_vip} remaining={remaining:.1f}s/{cooldown:.0f}s"
            logger.info("Group cooldown skipped: group=%s %s", group_id, detail)
            if handler._on_skip is not None:
                handler._on_skip(account_id, f"group:{group_id}", "cooldown", detail)
            return False
    return True


def _check_summary_cooldown(
    handler: MessageHandler,
    account_id: str,
    group_id: str,
    sender_id: str,
    is_vip: bool,
    now: float,
) -> bool:
    if is_vip:
        return True
    cooldown = handler._config.group_summary_cooldown_sec
    if cooldown > 0:
        last = handler._group_summary_other_last_trigger.get(group_id)
        if last is not None and (now - last) < cooldown:
            remaining = cooldown - (now - last)
            detail = (
                f"sender={sender_id} vip=False remaining={remaining / 3600:.1f}h/"
                f"{cooldown / 3600:.0f}h"
            )
            logger.info("Group summary cooldown skipped: group=%s %s", group_id, detail)
            if handler._on_skip is not None:
                handler._on_skip(account_id, f"group:{group_id}", "summary_cooldown", detail)
            return False
    return True


def _update_and_check_group_repeat(
    handler: MessageHandler,
    *,
    account_id: str,
    group_id: str,
    sender_id: str,
    plain_text: str,
    raw_segments: Any,
    is_direct: bool,
    now: float,
    policy: GroupPolicy,
) -> str | None:
    if not policy.repeat_enabled:
        handler._group_repeat_state.pop(group_id, None)
        return None
    if is_direct or not _is_pure_text_message(raw_segments):
        handler._group_repeat_state.pop(group_id, None)
        return None
    norm = re.sub(r"\s+", " ", plain_text).strip()
    if not norm or norm.startswith("/") or len(norm) > handler._config.group_repeat_max_chars:
        handler._group_repeat_state.pop(group_id, None)
        return None

    prev = handler._group_repeat_state.get(group_id)
    if prev is not None and prev[0] == norm:
        key, senders, repeated = prev
        senders.add(sender_id)
        if not repeated and len(senders) >= handler._config.group_repeat_min_senders:
            cooldown = policy.repeat_cooldown_sec
            last = handler._group_repeat_last_trigger.get(group_id)
            if cooldown > 0 and last is not None and (now - last) < cooldown:
                remaining = cooldown - (now - last)
                detail = f"senders={len(senders)} remaining={remaining:.1f}s/{cooldown:.0f}s"
                logger.info("Group repeat cooldown skipped: group=%s %s", group_id, detail)
                if handler._on_skip is not None:
                    handler._on_skip(account_id, f"group:{group_id}", "repeat_cooldown", detail)
                return None
            logger.info(
                "Group +1 repeat triggered: group=%s senders=%d chars=%d",
                group_id,
                len(senders),
                len(norm),
            )
            return plain_text.strip()
        return None

    handler._group_repeat_state[group_id] = (norm, {sender_id}, False)
    return None


async def _collect_group_summary_lines(
    handler: MessageHandler,
    group_id: str,
    account_id: str,
    *,
    count: int,
    window_sec: float | None,
    exclude_msg_id: str = "",
    digest_epoch: float | None = None,
) -> list[str]:
    now_epoch = handler._wall_clock() if digest_epoch is None else digest_epoch
    cutoff = (now_epoch - window_sec) if window_sec is not None else 0.0
    local_entries = [
        entry for entry in handler._group_summary_log.get(group_id, ())
        if _is_valid_summary_epoch(entry[0]) and (not exclude_msg_id or entry[1] != exclude_msg_id)
    ]

    def digest_message(ts: float, text: str) -> bool:
        return (cutoff <= ts <= now_epoch and not text.lstrip().startswith("/")
                and not _is_summary_noise(text) and not detect_summary_intent(text)[0])

    if digest_epoch is not None:
        local_entries = [e for e in local_entries if digest_message(e[0], e[3])]
        # OneBot only returns the most recent 300 messages, including duplicates.
        fetch_count = min(count, 300)
        need_backfill = len(local_entries) < fetch_count
    else:
        fetch_count = count
        need_backfill = len(local_entries) < count
        if window_sec is not None and local_entries and local_entries[0][0] <= cutoff:
            need_backfill = False

    merged: list[tuple[float, str, str, str]] = list(local_entries)
    if need_backfill and handler._fetch_group_history is not None:
        raw_msgs = await handler._fetch_group_history(group_id, count=fetch_count)
        seen_ids = {e[1] for e in merged if e[1]}
        seen_fallback = {(int(e[0]), e[2], e[3]) for e in merged}
        for item in raw_msgs:
            mid = str(item.get("message_id", "")).strip()
            if exclude_msg_id and mid == exclude_msg_id:
                continue
            if mid and mid in seen_ids:
                continue
            sid = _extract_sender_id(item)
            if not sid or sid == account_id or sid in handler._config.ignored_bot_qq:
                continue
            txt, _, _, _ = extract_message_content(
                item.get("message"),
                self_id=account_id,
                include_other_at_names=True,
            )
            if not txt:
                raw_msg = item.get("raw_message")
                if isinstance(raw_msg, str) and raw_msg.strip():
                    txt = _CQ_TAG_RE.sub("", raw_msg).strip()
            if not txt or _is_summary_noise(txt):
                continue
            if digest_epoch is not None:
                if str(item.get("group_id", group_id)) != group_id:
                    continue
                if not _is_valid_summary_epoch(item.get("time")) or not digest_message(item["time"], txt):
                    continue
            ts = _extract_event_epoch(item, now_epoch)
            if not _is_valid_summary_epoch(ts):
                continue
            spk = _sanitize_summary_speaker(item, sid)
            short_txt = txt[:160]
            fb_key = (int(ts), spk, short_txt)
            if fb_key in seen_fallback:
                continue
            if mid:
                seen_ids.add(mid)
            seen_fallback.add(fb_key)
            merged.append((ts, mid, spk, short_txt))

    merged.sort(key=lambda x: x[0])
    if window_sec is not None:
        merged = [e for e in merged if e[0] >= cutoff]
    if len(merged) > count:
        merged = merged[-count:]

    lines: list[str] = []
    for ts, _, spk, txt in merged:
        try:
            hhmm = datetime.fromtimestamp(ts).strftime("%H:%M")
        except (OverflowError, OSError, ValueError):
            continue
        lines.append(f"[{hhmm} {spk}]: {txt}")
    return lines


def _should_chime_in(
    handler: MessageHandler, group_id: str, text: str, now: float, policy: GroupPolicy, *,
    account_id: str = "", sender_id: str = "", bot_nickname: str = "",
) -> bool:
    if not handler._config.natural_chat_enabled or not policy.chime_enabled:
        return False
    if text.startswith("/") or len(text) < 4:
        return False
    if handler._group_msgs_since_reply.get(group_id, 0) < policy.chime_min_msgs:
        return False
    last_chime = handler._group_last_chime.get(group_id)
    if last_chime is not None and (now - last_chime) < policy.chime_cooldown_sec:
        return False
    if policy.chime_prob <= 0.0:
        return False
    decision = evaluate_chime_in(
        handler._group_tracker, group_id, sender_id, text, now, policy,
        bot_id=account_id, bot_nickname=bot_nickname,
        trigger_keywords=handler._config.bot_trigger_keywords,
        ignored_bot_qq=handler._config.ignored_bot_qq, random_fn=handler._random,
        scale_probability=False,
    )
    if not decision.allowed:
        return False
    if handler._proactive is not None and account_id:
        return allows_generation(handler._proactive.evaluate(ProactiveRequest(
            kind="chime_in", account_id=account_id, user_id=sender_id or None, group_id=group_id,
            need_llm=True,
        )))
    return True
