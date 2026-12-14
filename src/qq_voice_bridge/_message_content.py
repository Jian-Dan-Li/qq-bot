"""OneBot message content parsing and quote resolution."""
from __future__ import annotations

import logging
import re
from enum import Enum
from typing import TYPE_CHECKING, Any, Sequence

from ._rich_message import (
    extract_forward_ids,
    parse_json_card,
    parse_music_segment,
    parse_xml_card,
)
from .models import ChatType, CommandName

if TYPE_CHECKING:
    from .handlers import MessageHandler

logger = logging.getLogger(__name__)

MessageCacheKey = tuple[str, str, str, str]
MAX_REPLY_LOOKUPS = 2
_VOICE_NEGATION_RE = re.compile(r"(别|不要|不用|别再|先别|不发).{0,4}语音")
_VOICE_REQUEST_RE = re.compile(
    r"(发条?语音|发个语音|用语音|语音说|语音回|语音讲|语音聊|"
    r"念给我听|说给我听|读给我听|读出来|念出来|听听你的声音|听你声音)"
)
_CLEAR_MEMORY_PHRASES: frozenset[str] = frozenset({"清空记忆", "重置记忆", "清除记忆"})
MAX_AT_NAME_CHARS = 24
MAX_RICH_CARDS_PER_MSG = 3
_CQ_TAG_RE = re.compile(r"\[CQ:[^\]]+\]")


def _extract_message_content(
    message: Any,
    *,
    self_id: str = "",
    strip_leading_at_qq: str = "",
    include_other_at_names: bool = False,
    max_image_bytes: int = 3 * 1024 * 1024,
    max_images: int = 2,
) -> tuple[str, set[str], tuple[str, ...], list[str]]:
    """Extract text, @mentions, quoted reply IDs, and image URLs from OneBot 11 message arrays.

    When include_other_at_names=True, preserves intentional inline @mentions of OTHER users
    (truncated to 24 chars) while ALWAYS stripping @self_id and any leading auto-inserted
    @strip_leading_at_qq that QQ prepends when quoting someone.
    """
    if not isinstance(message, list):
        return "", set(), (), []

    text_parts: list[str] = []
    mentions: set[str] = set()
    reply_ids: dict[str, None] = {}
    image_urls: list[str] = []
    seen_real_text = False
    rich_card_count = 0
    clean_self = str(self_id or "").strip()
    clean_strip_qq = str(strip_leading_at_qq or "").strip()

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
                if chunk.strip():
                    seen_real_text = True
        elif seg_type == "at":
            qq = str(data.get("qq", "")).strip()
            qq_norm = "all" if qq.lower() == "all" else qq
            if qq_norm:
                mentions.add(qq_norm)
            if not include_other_at_names:
                continue
            if not qq_norm or qq_norm == "all" or (clean_self and qq_norm == clean_self):
                continue
            if not seen_real_text and clean_strip_qq and qq_norm == clean_strip_qq:
                continue
            raw_name = str(data.get("name") or "").strip().lstrip("@").strip()
            if raw_name:
                if len(raw_name) > MAX_AT_NAME_CHARS:
                    raw_name = raw_name[:MAX_AT_NAME_CHARS].rstrip() + "…"
                text_parts.append(f" @{raw_name} ")
        elif seg_type == "json":
            if rich_card_count >= MAX_RICH_CARDS_PER_MSG:
                continue
            rich_card_count += 1
            card = parse_json_card(data)
            if card.text:
                text_parts.append(f" {card.text} ")
                seen_real_text = True
        elif seg_type == "xml":
            if rich_card_count >= MAX_RICH_CARDS_PER_MSG:
                continue
            rich_card_count += 1
            card = parse_xml_card(data)
            if card.text:
                text_parts.append(f" {card.text} ")
                seen_real_text = True
        elif seg_type == "music":
            if rich_card_count >= MAX_RICH_CARDS_PER_MSG:
                continue
            rich_card_count += 1
            music_text = parse_music_segment(data)
            if music_text:
                text_parts.append(f" {music_text} ")
                seen_real_text = True
        elif seg_type == "reply":
            rid = str(data.get("id", "")).strip()
            if rid:
                reply_ids[rid] = None
        elif seg_type == "image" and len(image_urls) < max_images:
            url = str(data.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue
            raw_size = data.get("file_size")
            if raw_size is not None:
                try:
                    if int(str(raw_size).strip()) > max_image_bytes:
                        continue
                except ValueError:
                    pass
            image_urls.append(url)

    joined = re.sub(r"[ \t]{2,}", " ", "".join(text_parts)).strip()
    return joined, mentions, tuple(reply_ids), image_urls


def extract_message_content(
    message: Any,
    *,
    self_id: str = "",
    strip_leading_at_qq: str = "",
    include_other_at_names: bool = False,
    max_image_bytes: int = 3 * 1024 * 1024,
    max_images: int = 2,
) -> tuple[str, set[str], set[str], list[str]]:
    """Extract text, mentions, unique reply IDs, and image URLs from message segments."""
    text, mentions, reply_ids, image_urls = _extract_message_content(
        message,
        self_id=self_id,
        strip_leading_at_qq=strip_leading_at_qq,
        include_other_at_names=include_other_at_names,
        max_image_bytes=max_image_bytes,
        max_images=max_images,
    )
    return text, mentions, set(reply_ids), image_urls


def extract_message_parts(message: Any) -> tuple[str, set[str], set[str]]:
    """Extract 'text' segments, 'at' targets, and quoted 'reply' message IDs."""
    text, mentions, reply_ids, _ = extract_message_content(message)
    return text, mentions, reply_ids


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
        if cmd in {"/summary", "/总结"}:
            return ("summary", arg)
        if cmd in {"/role", "/人设"}:
            return ("role", arg)
        if cmd in {"/silent", "/静音"} and not arg:
            return ("silent", "")
        if cmd in {"/active", "/恢复"} and not arg:
            return ("active", "")
        if cmd in {"/status", "/状态"} and not arg:
            return ("status", "")
        if cmd in {"/model", "/模型"}:
            return ("model", arg)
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


def _extract_plain_text_from_msg_obj(
    msg_obj: dict[str, Any], *, self_id: str, max_image_bytes: int, max_images: int
) -> tuple[str, str, tuple[str, ...]]:
    """Return (sender_id, plain_text_preview, image_urls) from a OneBot 11 get_msg data object."""
    sender_id = _extract_sender_id(msg_obj)
    text, _, _, imgs = _extract_message_content(
        msg_obj.get("message"),
        self_id=self_id,
        include_other_at_names=True,
        max_image_bytes=max_image_bytes,
        max_images=max_images,
    )
    if not text:
        raw = msg_obj.get("raw_message")
        if isinstance(raw, str) and raw.strip():
            text = _CQ_TAG_RE.sub("", raw).strip()
    if not text and extract_forward_ids(msg_obj.get("message")):
        text = "[转发消息]"
    if len(text) > 200:
        text = text[:200].rstrip() + "…"
    return sender_id, text, tuple(imgs)


def _id(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _chat_type_value(chat_type: object) -> str:
    return str(getattr(chat_type, "value", chat_type)).strip().lower()


def _message_cache_key(
    account_id: str, chat_type: str | Enum, target_id: str, message_id: str
) -> MessageCacheKey:
    return _id(account_id), _chat_type_value(chat_type), _id(target_id), _id(message_id)


def record_bot_message_id(
    handler: MessageHandler,
    message_id: str,
    text: str = "",
    *,
    account_id: str,
    chat_type: str | Enum,
    target_id: str,
) -> None:
    key = _message_cache_key(account_id, chat_type, target_id, message_id)
    if not all(key):
        return
    preview = text.strip()[:200] if text else ""
    handler._bot_sent_msg_ids[key] = preview
    handler._bot_sent_msg_ids.move_to_end(key)
    while len(handler._bot_sent_msg_ids) > 500:
        handler._bot_sent_msg_ids.popitem(last=False)


def _cache_seen_message(
    handler: MessageHandler,
    key: MessageCacheKey,
    sender_id: str,
    text: str,
    image_urls: Sequence[str] = (),
) -> None:
    if not all(key):
        return
    handler._seen_msg_index[key] = (sender_id, text[:200], tuple(image_urls))
    handler._seen_msg_index.move_to_end(key)
    while len(handler._seen_msg_index) > 500:
        handler._seen_msg_index.popitem(last=False)


def _quote_belongs_to_chat(
    msg_obj: dict[str, Any], account_id: str, chat_type: str, target_id: str
) -> bool:
    if (
        _chat_type_value(msg_obj.get("message_type")) != chat_type
        or ("self_id" in msg_obj and _id(msg_obj["self_id"]) != account_id)
    ):
        return False
    if chat_type == "group":
        return _id(msg_obj.get("group_id")) == target_id
    if chat_type != "private" or _id(msg_obj.get("group_id")) not in {"", "0"}:
        return False
    sender = msg_obj.get("sender")
    peer_ids = {
        _id(msg_obj.get("user_id")),
        _id(sender.get("user_id")) if isinstance(sender, dict) else "",
        _id(msg_obj.get("target_id")),
    } - {"", account_id}
    return peer_ids == {target_id}


async def _resolve_quoted(
    handler: MessageHandler,
    reply_ids: Sequence[str],
    account_id: str,
    chat_type: ChatType,
    target_id: str,
    *,
    allow_lookup: bool = True,
) -> tuple[bool, str, str, tuple[str, ...]]:
    if not reply_ids:
        return False, "", "", ()

    is_reply_to_bot = False
    quoted_sender = ""
    quoted_text = ""
    quoted_imgs: tuple[str, ...] = ()

    attempts = 0
    for rid in reply_ids:
        key = _message_cache_key(account_id, chat_type, target_id, rid)
        if key in handler._seen_msg_index:
            quoted_sender, quoted_text, quoted_imgs = handler._seen_msg_index[key]
            is_reply_to_bot = quoted_sender == account_id
            break
        bot_preview = handler._bot_sent_msg_ids.get(key)
        if bot_preview is not None:
            is_reply_to_bot, quoted_sender, quoted_text = True, account_id, bot_preview
            if bot_preview:
                break

        if not allow_lookup or handler._fetch_message is None or attempts >= MAX_REPLY_LOOKUPS:
            continue
        attempts += 1
        msg_obj = await handler._fetch_message(rid)
        if not isinstance(msg_obj, dict) or not _quote_belongs_to_chat(
            msg_obj, key[0], key[1], key[2]
        ):
            logger.warning("Ignored quoted message %r: unable to verify conversation ownership", rid[:64])
            continue
        quoted_sender, quoted_text, quoted_imgs = _extract_plain_text_from_msg_obj(
            msg_obj,
            self_id=account_id,
            max_image_bytes=handler._config.vision_max_bytes,
            max_images=handler._config.vision_max_images,
        )
        if bot_preview is not None:
            quoted_sender = account_id
        _cache_seen_message(handler, key, quoted_sender, quoted_text, quoted_imgs)
        is_reply_to_bot = quoted_sender == account_id
        break

    if not quoted_text:
        if quoted_imgs:
            who = (
                "你之前的"
                if is_reply_to_bot
                else (
                    f"{_format_group_speaker_tag(quoted_sender)} 发的"
                    if (chat_type == "group" and quoted_sender)
                    else "之前的"
                )
            )
            return is_reply_to_bot, quoted_sender, f"（对方引用了 {who} 一张图片）", quoted_imgs
        return is_reply_to_bot, quoted_sender, "", quoted_imgs
    if is_reply_to_bot:
        return True, quoted_sender, f"（对方引用了你之前的消息：「{quoted_text}」）", quoted_imgs
    if chat_type == "group" and quoted_sender:
        tag = _format_group_speaker_tag(quoted_sender)
        return False, quoted_sender, f"（对方引用了 {tag} 的消息：「{quoted_text}」）", quoted_imgs
    return False, quoted_sender, f"（对方引用了之前的消息：「{quoted_text}」）", quoted_imgs
