"""OneBot message content parsing and quote resolution."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Sequence

from .models import ChatType, CommandName

if TYPE_CHECKING:
    from .handlers import MessageHandler

_VOICE_NEGATION_RE = re.compile(r"(别|不要|不用|别再|先别|不发).{0,4}语音")
_VOICE_REQUEST_RE = re.compile(
    r"(发条?语音|发个语音|用语音|语音说|语音回|语音讲|语音聊|"
    r"念给我听|说给我听|读给我听|读出来|念出来|听听你的声音|听你声音)"
)
_CLEAR_MEMORY_PHRASES: frozenset[str] = frozenset({"清空记忆", "重置记忆", "清除记忆"})
MAX_AT_NAME_CHARS = 24
_CQ_TAG_RE = re.compile(r"\[CQ:[^\]]+\]")


def extract_message_content(
    message: Any,
    *,
    self_id: str = "",
    strip_leading_at_qq: str = "",
    include_other_at_names: bool = False,
    max_image_bytes: int = 3 * 1024 * 1024,
    max_images: int = 2,
) -> tuple[str, set[str], set[str], list[str]]:
    """Extract text, @mentions, quoted reply IDs, and image URLs from OneBot 11 message arrays.

    When include_other_at_names=True, preserves intentional inline @mentions of OTHER users
    (truncated to 24 chars) while ALWAYS stripping @self_id and any leading auto-inserted
    @strip_leading_at_qq that QQ prepends when quoting someone.
    """
    if not isinstance(message, list):
        return "", set(), set(), []

    text_parts: list[str] = []
    mentions: set[str] = set()
    reply_ids: set[str] = set()
    image_urls: list[str] = []
    seen_real_text = False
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
            if qq:
                mentions.add(qq)
            if not include_other_at_names:
                continue
            if not qq or (clean_self and qq == clean_self):
                continue
            if not seen_real_text and clean_strip_qq and qq == clean_strip_qq:
                continue
            raw_name = str(data.get("name") or "").strip().lstrip("@").strip()
            if raw_name:
                if len(raw_name) > MAX_AT_NAME_CHARS:
                    raw_name = raw_name[:MAX_AT_NAME_CHARS].rstrip() + "…"
                text_parts.append(f" @{raw_name} ")
        elif seg_type == "reply":
            rid = str(data.get("id", "")).strip()
            if rid:
                reply_ids.add(rid)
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
    return joined, mentions, reply_ids, image_urls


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
    msg_obj: dict[str, Any], *, self_id: str = "", max_image_bytes: int = 3 * 1024 * 1024
) -> tuple[str, str, tuple[str, ...]]:
    """Return (sender_id, plain_text_preview, image_urls) from a OneBot 11 get_msg data object."""
    sender_id = _extract_sender_id(msg_obj)
    text, _, _, imgs = extract_message_content(
        msg_obj.get("message"),
        self_id=self_id,
        include_other_at_names=True,
        max_image_bytes=max_image_bytes,
    )
    if not text:
        raw = msg_obj.get("raw_message")
        if isinstance(raw, str) and raw.strip():
            text = _CQ_TAG_RE.sub("", raw).strip()
    if len(text) > 200:
        text = text[:200].rstrip() + "…"
    return sender_id, text, tuple(imgs)


def record_bot_message_id(handler: MessageHandler, message_id: str, text: str = "") -> None:
    mid = str(message_id).strip()
    if not mid:
        return
    preview = text.strip()[:200] if text else ""
    handler._bot_sent_msg_ids[mid] = preview
    while len(handler._bot_sent_msg_ids) > 500:
        handler._bot_sent_msg_ids.popitem(last=False)


def _cache_seen_message(
    handler: MessageHandler,
    message_id: str,
    sender_id: str,
    text: str,
    image_urls: Sequence[str] = (),
) -> None:
    mid = str(message_id).strip()
    if not mid:
        return
    handler._seen_msg_index[mid] = (sender_id, text[:200], tuple(image_urls))
    while len(handler._seen_msg_index) > 500:
        handler._seen_msg_index.popitem(last=False)


async def _resolve_quoted(
    handler: MessageHandler, reply_ids: set[str], account_id: str, chat_type: ChatType
) -> tuple[bool, str, str, tuple[str, ...]]:
    if not reply_ids:
        return False, "", "", ()

    is_reply_to_bot = False
    quoted_sender = ""
    quoted_text = ""
    quoted_imgs: tuple[str, ...] = ()

    for rid in reply_ids:
        if rid in handler._bot_sent_msg_ids:
            is_reply_to_bot = True
            quoted_sender = account_id
            quoted_text = handler._bot_sent_msg_ids[rid]
            if quoted_text:
                break
        elif rid in handler._seen_msg_index:
            quoted_sender, quoted_text, quoted_imgs = handler._seen_msg_index[rid]
            if quoted_sender == account_id:
                is_reply_to_bot = True
            break

        if handler._fetch_message is not None:
            msg_obj = await handler._fetch_message(rid)
            if isinstance(msg_obj, dict):
                q_sender, q_text, q_imgs = _extract_plain_text_from_msg_obj(
                    msg_obj,
                    self_id=account_id,
                    max_image_bytes=handler._config.vision_max_bytes,
                )
                handler._cache_seen_message(rid, q_sender, q_text, q_imgs)
                quoted_sender = q_sender
                quoted_text = q_text
                quoted_imgs = q_imgs
                if q_sender == account_id:
                    is_reply_to_bot = True
                    handler.record_bot_message_id(rid, q_text)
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
