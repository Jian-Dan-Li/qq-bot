from __future__ import annotations

import logging
import random
import re
import time
import uuid
from collections import OrderedDict, deque
from datetime import datetime
from typing import Any, Awaitable, Callable, Sequence

from .config import BridgeConfig
from .models import ChatType, CommandName, CommandTask, SessionState
from .tts_client import parse_say_emotion_prefix

logger = logging.getLogger(__name__)

_VOICE_NEGATION_RE = re.compile(r"(别|不要|不用|别再|先别|不发).{0,4}语音")
_VOICE_REQUEST_RE = re.compile(
    r"(发条?语音|发个语音|用语音|语音说|语音回|语音讲|语音聊|"
    r"念给我听|说给我听|读给我听|读出来|念出来|听听你的声音|听你声音)"
)
_CLEAR_MEMORY_PHRASES: frozenset[str] = frozenset({"清空记忆", "重置记忆", "清除记忆"})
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


MAX_AT_NAME_CHARS = 24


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


def _contains_trigger_keyword(text: str, keywords: frozenset[str]) -> bool:
    lower = text.lower()
    for kw in keywords:
        if kw and kw.lower() in lower:
            return True
    return False


POKE_REPLIES: tuple[str, ...] = (
    "啧，戳我干嘛，毛都要被你搓乱啦！",
    "哼，手痒了是不是？没事别乱拍本喵！",
    "诶呀！吓我一跳，有话直说别动手动脚的。",
    "干嘛干嘛，拍我一下可是要交小鱼干的。",
    "哈？突然戳我一下，是想找我聊天又不好意思开口吧？",
    "喂，再拍脑袋要变笨了，你负责吗！",
    "嗯哼？本喵现在很忙的，拍一下只给三秒钟说正事。",
    "别戳啦，痒死了，行吧行吧，找我啥事？",
    "啧，我就知道你闲得没事干又来撩猫。",
    "拍我干啥呀，难道今天想夸我两句？",
    "好啦好啦，知道你在呢，别一直戳头像了！",
    "哼，看在你这么积极找我的份上，勉强理你一下。",
    "哎呀干嘛啦，刚趴下打个盹就被你拍醒了。",
    "别拍了别拍了，再拍我可要反手挠你了哦。",
    "喂，戳这么一下是暗号吗？本喵可听不懂哦。",
    "怎么啦，突然拍我，是不是遇到啥好玩的事了？",
    "哼，也就你能随便拍我了，换别人早炸毛了。",
    "干嘛呀，拍一下就能召唤出猫猫吗，好吧确实可以。",
)

POKE_SPAM_WARNINGS: tuple[str, ...] = (
    "别戳了别戳了，再戳真咬你啦！",
    "喂！手怎么这么欠呀，歇会儿行不行！",
    "哼，连着拍我干嘛，本喵宣布暂时不理你了！",
    "够了啊，头像都要被你拍扁了！",
)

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
    if stripped.startswith(("/总结", "/summary", "/ping", "/clear", "/reset")):
        return True
    if len(stripped) <= 1 and _SUMMARY_NOISE_RE.match(stripped):
        return True
    return False


def _extract_event_epoch(event: dict[str, Any], fallback_epoch: float) -> float:
    raw = event.get("time")
    if raw is not None:
        try:
            val = float(raw)
            if val > 1_000_000_000:
                return val
        except (TypeError, ValueError):
            pass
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


EnqueueCallback = Callable[[CommandTask], Awaitable[bool]]
SkipLogCallback = Callable[[str, str, str, str], None]
FetchMessageCallback = Callable[[str], Awaitable[dict[str, Any] | None]]
FetchGroupHistoryCallback = Callable[..., Awaitable[list[dict[str, Any]]]]

_CQ_TAG_RE = re.compile(r"\[CQ:[^\]]+\]")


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
        wall_clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._config = config
        self._enqueue = enqueue
        self._dedup = deduplicator or MessageDeduplicator(ttl_sec=config.dedup_ttl_sec)
        self._random = random_fn or random.random
        self._clock = clock_fn or time.monotonic
        self._wall_clock = wall_clock_fn or time.time
        self._on_skip = on_skip
        self._fetch_message = fetch_message
        self._fetch_group_history = fetch_group_history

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
        self._bot_sent_msg_ids: OrderedDict[str, str] = OrderedDict()
        self._seen_msg_index: OrderedDict[str, tuple[str, str, tuple[str, ...]]] = OrderedDict()
        self._poke_last_trigger: dict[str, float] = {}
        self._poke_last_sender: dict[str, str] = {}
        self._poke_warned_in_cooldown: dict[str, bool] = {}
        self._poke_back_last_trigger: dict[str, float] = {}
        self._poke_last_reply: dict[str, str] = {}

    def record_bot_message_id(self, message_id: str, text: str = "") -> None:
        mid = str(message_id).strip()
        if not mid:
            return
        preview = text.strip()[:200] if text else ""
        self._bot_sent_msg_ids[mid] = preview
        while len(self._bot_sent_msg_ids) > 500:
            self._bot_sent_msg_ids.popitem(last=False)

    def _cache_seen_message(
        self,
        message_id: str,
        sender_id: str,
        text: str,
        image_urls: Sequence[str] = (),
    ) -> None:
        mid = str(message_id).strip()
        if not mid:
            return
        self._seen_msg_index[mid] = (sender_id, text[:200], tuple(image_urls))
        while len(self._seen_msg_index) > 500:
            self._seen_msg_index.popitem(last=False)

    async def _resolve_quoted(
        self, reply_ids: set[str], account_id: str, chat_type: ChatType
    ) -> tuple[bool, str, str, tuple[str, ...]]:
        """Return (is_reply_to_bot, quoted_sender_id, quoted_context_text, quoted_image_urls)."""
        if not reply_ids:
            return False, "", "", ()

        is_reply_to_bot = False
        quoted_sender = ""
        quoted_text = ""
        quoted_imgs: tuple[str, ...] = ()

        for rid in reply_ids:
            if rid in self._bot_sent_msg_ids:
                is_reply_to_bot = True
                quoted_sender = account_id
                quoted_text = self._bot_sent_msg_ids[rid]
                if quoted_text:
                    break
            elif rid in self._seen_msg_index:
                quoted_sender, quoted_text, quoted_imgs = self._seen_msg_index[rid]
                if quoted_sender == account_id:
                    is_reply_to_bot = True
                break

            if self._fetch_message is not None:
                msg_obj = await self._fetch_message(rid)
                if isinstance(msg_obj, dict):
                    q_sender, q_text, q_imgs = _extract_plain_text_from_msg_obj(
                        msg_obj,
                        self_id=account_id,
                        max_image_bytes=self._config.vision_max_bytes,
                    )
                    self._cache_seen_message(rid, q_sender, q_text, q_imgs)
                    quoted_sender = q_sender
                    quoted_text = q_text
                    quoted_imgs = q_imgs
                    if q_sender == account_id:
                        is_reply_to_bot = True
                        self.record_bot_message_id(rid, q_text)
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
        post_type = event.get("post_type")
        if post_type == "notice":
            return await self._handle_notice_event(event, session)
        if post_type != "message":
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

        raw_msg_segments = event.get("message")
        plain_text, mentions, reply_ids, own_image_urls = extract_message_content(
            raw_msg_segments,
            self_id=account_id,
            include_other_at_names=False,
            max_image_bytes=self._config.vision_max_bytes,
            max_images=self._config.vision_max_images,
        )
        raw_msg_id = event.get("message_id")
        message_id = str(raw_msg_id).strip() if raw_msg_id is not None else ""

        # Resolve quote first so we know quoted_sender_id and quoted_image_urls,
        # and can strip QQ's auto-inserted leading @quoted_sender cleanly.
        is_reply_to_bot, quoted_sender_id, quoted_context, quoted_image_urls = (
            await self._resolve_quoted(reply_ids, account_id, chat_type)
        )
        rich_text, _, _, _ = extract_message_content(
            raw_msg_segments,
            self_id=account_id,
            strip_leading_at_qq=quoted_sender_id if reply_ids else "",
            include_other_at_names=True,
            max_image_bytes=self._config.vision_max_bytes,
            max_images=self._config.vision_max_images,
        )
        combined_images = tuple(
            list(dict.fromkeys([*own_image_urls, *quoted_image_urls]))[
                : self._config.vision_max_images
            ]
        )

        # Cache every incoming message (including pure-image messages!) so later quotes find it in 0ms
        if message_id and (rich_text or own_image_urls):
            self._cache_seen_message(message_id, sender_id, rich_text, own_image_urls)

        is_quote_only_mention = bool(
            not rich_text and chat_type == "group" and reply_ids and account_id in mentions
        )
        is_private_image_only = bool(
            not rich_text and chat_type == "private" and combined_images and self._config.vision_enabled
        )
        is_group_image_mention = bool(
            not rich_text
            and chat_type == "group"
            and account_id in mentions
            and combined_images
            and self._config.vision_enabled
        )
        if not rich_text and not (is_quote_only_mention or is_private_image_only or is_group_image_mention):
            if chat_type == "group":
                self._group_repeat_state.pop(target_id, None)
            return False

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
            if not rich_text:
                if not self._config.natural_chat_enabled:
                    return False
                command, argument = ("chat", "请看看这张图，自然评价或回应一下。")
            else:
                parsed = parse_command(rich_text, natural_chat=self._config.natural_chat_enabled)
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
            )
            return await self._enqueue(task)

        # ===== Group chat handling =====
        is_vip = sender_id in self._config.effective_group_vip_qq()
        ambient_buf = self._group_ambient.setdefault(target_id, deque(maxlen=8))
        speaker_tag = _format_group_speaker_tag(sender_id)
        if plain_text:
            ambient_buf.append(f"[{speaker_tag}]: {plain_text}")
        self._record_group_speaker(target_id, sender_id, now)

        summary_buf = self._group_summary_log.setdefault(
            target_id, deque(maxlen=self._config.group_summary_buffer_size)
        )
        msg_epoch = _extract_event_epoch(event, self._wall_clock())
        summary_speaker = _sanitize_summary_speaker(event, sender_id)

        is_mentioned = account_id in mentions
        is_direct = is_mentioned or is_reply_to_bot
        is_keyword_hit = (
            not is_direct
            and bool(rich_text)
            and self._config.natural_chat_enabled
            and not rich_text.startswith("/")
            and _contains_trigger_keyword(rich_text, self._config.bot_trigger_keywords)
        )

        # Check explicit /总结 or /summary (works with or without @bot) and natural summary requests
        summary_arg: str | None = None
        if self._config.group_summary_enabled and rich_text:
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

        if summary_arg is None and plain_text and not _is_summary_noise(plain_text):
            summary_buf.append((msg_epoch, message_id, summary_speaker, plain_text[:160]))

        if summary_arg is not None:
            self._group_repeat_state.pop(target_id, None)
            if not self._check_and_mark_summary_cooldown(
                account_id, target_id, sender_id, is_vip, now
            ):
                return False
            req_count, window_sec, base_label = parse_summary_scope(
                summary_arg,
                default_count=self._config.group_summary_default_count,
                max_count=self._config.group_summary_max_count,
            )
            lines = await self._collect_group_summary_lines(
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
                connection_id=session.connection_id,
                chat_type=chat_type,
                target_id=target_id,
                sender_id=sender_id,
                sender_name=sender_name,
                message_id=message_id,
                command="summary",
                argument=scope_label,
                ambient_context=tuple(lines),
                enqueued_monotonic=now,
            )
            return await self._enqueue(task)

        # +1 Repeat detection: when >= N distinct senders consecutively send the same pure text
        repeat_text = self._update_and_check_group_repeat(
            account_id=account_id,
            group_id=target_id,
            sender_id=sender_id,
            plain_text=plain_text,
            raw_segments=raw_msg_segments,
            is_direct=is_direct,
            now=now,
        )
        if repeat_text is not None:
            self._group_msgs_since_reply[target_id] = 0
            self._group_last_chime[target_id] = now
            task = CommandTask(
                request_id=uuid.uuid4().hex[:10],
                account_id=account_id,
                connection_id=session.connection_id,
                chat_type=chat_type,
                target_id=target_id,
                sender_id=sender_id,
                sender_name=sender_name,
                message_id=message_id,
                command="repeat",
                argument=repeat_text,
                enqueued_monotonic=now,
            )
            return await self._enqueue(task)

        is_chime_in = False
        ambient_snapshot: tuple[str, ...] = ()

        if is_direct:
            if not rich_text:
                if not self._config.natural_chat_enabled:
                    return False
                if combined_images and self._config.vision_enabled:
                    command, argument = ("chat", "请看看这张图，自然评价或回应一下。")
                elif quoted_context:
                    command, argument = ("chat", "请看我引用的上面这条消息，直接自然回应一下。")
                else:
                    return False
            else:
                parsed = parse_command(rich_text, natural_chat=self._config.natural_chat_enabled)
                if parsed is None:
                    return False
                command, argument = parsed
            if command in {"clear", "say"} and not is_vip:
                logger.info("Non-VIP group member %s ignored for VIP-only command /%s.", sender_id, command)
                return False
            if command == "summary":
                return False
            if command != "ping" and not self._check_and_mark_group_cooldown(
                account_id, target_id, sender_id, is_vip, now
            ):
                return False
        elif is_keyword_hit:
            command, argument = ("chat", rich_text)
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
            if not self._should_chime_in(target_id, plain_text, now):
                return False
            is_chime_in = True
            command, argument = ("chat", plain_text)
            ambient_snapshot = tuple(ambient_buf)
            self._group_other_last_trigger[target_id] = now

        # Any group reply resets ambient chime-in counters so bot doesn't double-talk
        self._group_msgs_since_reply[target_id] = 0
        self._group_last_chime[target_id] = now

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
            if (self._config.vision_enabled and not is_chime_in)
            else ()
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
            voice_emotion=voice_emotion,
            is_chime_in=is_chime_in,
            quoted_context=quoted_context,
            image_urls=task_images,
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

    def _check_and_mark_summary_cooldown(
        self,
        account_id: str,
        group_id: str,
        sender_id: str,
        is_vip: bool,
        now: float,
    ) -> bool:
        if is_vip:
            return True
        cooldown = self._config.group_summary_cooldown_sec
        if cooldown > 0:
            last = self._group_summary_other_last_trigger.get(group_id)
            if last is not None and (now - last) < cooldown:
                remaining = cooldown - (now - last)
                detail = (
                    f"sender={sender_id} vip=False remaining={remaining / 3600:.1f}h/"
                    f"{cooldown / 3600:.0f}h"
                )
                logger.info("Group summary cooldown skipped: group=%s %s", group_id, detail)
                if self._on_skip is not None:
                    self._on_skip(account_id, f"group:{group_id}", "summary_cooldown", detail)
                return False
            self._group_summary_other_last_trigger[group_id] = now
        return True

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
    ) -> str | None:
        if not self._config.group_repeat_enabled:
            return None
        if is_direct or not _is_pure_text_message(raw_segments):
            self._group_repeat_state.pop(group_id, None)
            return None
        norm = re.sub(r"\s+", " ", plain_text).strip()
        if not norm or norm.startswith("/") or len(norm) > self._config.group_repeat_max_chars:
            self._group_repeat_state.pop(group_id, None)
            return None

        prev = self._group_repeat_state.get(group_id)
        if prev is not None and prev[0] == norm:
            key, senders, repeated = prev
            senders.add(sender_id)
            if not repeated and len(senders) >= self._config.group_repeat_min_senders:
                self._group_repeat_state[group_id] = (key, senders, True)
                cooldown = self._config.group_repeat_cooldown_sec
                last = self._group_repeat_last_trigger.get(group_id)
                if cooldown > 0 and last is not None and (now - last) < cooldown:
                    remaining = cooldown - (now - last)
                    detail = f"senders={len(senders)} remaining={remaining:.1f}s/{cooldown:.0f}s"
                    logger.info("Group repeat cooldown skipped: group=%s %s", group_id, detail)
                    if self._on_skip is not None:
                        self._on_skip(account_id, f"group:{group_id}", "repeat_cooldown", detail)
                    return None
                self._group_repeat_last_trigger[group_id] = now
                logger.info(
                    "Group +1 repeat triggered: group=%s senders=%d chars=%d",
                    group_id,
                    len(senders),
                    len(norm),
                )
                return plain_text.strip()
            return None

        self._group_repeat_state[group_id] = (norm, {sender_id}, False)
        return None

    async def _collect_group_summary_lines(
        self,
        group_id: str,
        account_id: str,
        *,
        count: int,
        window_sec: float | None,
        exclude_msg_id: str = "",
    ) -> list[str]:
        now_epoch = self._wall_clock()
        cutoff = (now_epoch - window_sec) if window_sec is not None else 0.0
        local_entries = list(self._group_summary_log.get(group_id, ()))
        if exclude_msg_id:
            local_entries = [e for e in local_entries if e[1] != exclude_msg_id]

        need_backfill = len(local_entries) < count
        if window_sec is not None and local_entries and local_entries[0][0] <= cutoff:
            need_backfill = False

        merged: list[tuple[float, str, str, str]] = list(local_entries)
        if need_backfill and self._fetch_group_history is not None:
            raw_msgs = await self._fetch_group_history(group_id, count=count)
            seen_ids = {e[1] for e in merged if e[1]}
            seen_fallback = {(int(e[0]), e[2], e[3]) for e in merged}
            for item in raw_msgs:
                mid = str(item.get("message_id", "")).strip()
                if exclude_msg_id and mid == exclude_msg_id:
                    continue
                if mid and mid in seen_ids:
                    continue
                sid = _extract_sender_id(item)
                if not sid or sid == account_id:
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
                ts = _extract_event_epoch(item, now_epoch)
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
            hhmm = datetime.fromtimestamp(ts).strftime("%H:%M")
            lines.append(f"[{hhmm} {spk}]: {txt}")
        return lines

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

    def _pick_poke_reply(self, chat_key: str, pool: tuple[str, ...]) -> str:
        if len(pool) == 1:
            return pool[0]
        last = self._poke_last_reply.get(chat_key)
        candidates = [line for line in pool if line != last] or list(pool)
        idx = int(self._random() * len(candidates)) % len(candidates)
        chosen = candidates[idx]
        self._poke_last_reply[chat_key] = chosen
        return chosen

    async def _handle_notice_event(self, event: dict[str, Any], session: SessionState) -> bool:
        if not self._config.poke_enabled:
            return False
        if str(event.get("notice_type", "")).strip().lower() != "notify":
            return False
        if str(event.get("sub_type", "")).strip().lower() != "poke":
            return False

        account_id = str(session.account_id or "").strip()
        if not account_id or not session.connection_id:
            return False
        event_self_id = str(event.get("self_id", account_id)).strip()
        if event_self_id and event_self_id != account_id:
            return False

        raw_target = event.get("target_id")
        poked_target = str(raw_target).strip() if raw_target is not None else ""
        if poked_target != account_id:
            return False

        raw_sender = event.get("user_id")
        sender_id = str(raw_sender).strip() if raw_sender is not None else ""
        if not sender_id or sender_id == account_id:
            return False

        raw_group = event.get("group_id")
        group_id = str(raw_group).strip() if raw_group is not None else ""
        chat_type: ChatType
        if group_id:
            chat_type = "group"
            target_id = group_id
            if group_id not in self._config.allowed_group_ids:
                return False
        else:
            chat_type = "private"
            target_id = sender_id
            if sender_id not in self._config.allowed_private_qq:
                return False

        now = self._clock()
        chat_key = f"{chat_type}:{target_id}"
        is_vip = (chat_type == "private") or (sender_id in self._config.effective_group_vip_qq())
        if chat_type == "group":
            self._record_group_speaker(target_id, sender_id, now)

        cooldown = (
            min(self._config.poke_cooldown_sec, self._config.group_cooldown_sec)
            if is_vip
            else self._config.poke_cooldown_sec
        )
        cooldown_key = f"{chat_key}:vip" if is_vip else f"{chat_key}:other"
        last_poke = self._poke_last_trigger.get(cooldown_key)
        is_spam_warning = False

        if cooldown > 0 and last_poke is not None and (now - last_poke) < cooldown:
            remaining = cooldown - (now - last_poke)
            same_user = self._poke_last_sender.get(cooldown_key) == sender_id
            already_warned = self._poke_warned_in_cooldown.get(cooldown_key, False)
            if same_user and not already_warned:
                self._poke_warned_in_cooldown[cooldown_key] = True
                is_spam_warning = True
            else:
                detail = f"sender={sender_id} vip={is_vip} remaining={remaining:.1f}s"
                logger.info("Poke skipped by cooldown: chat=%s %s", chat_key, detail)
                if self._on_skip is not None:
                    self._on_skip(account_id, chat_key, "poke_cooldown", detail)
                return False
        else:
            self._poke_last_trigger[cooldown_key] = now
            self._poke_last_sender[cooldown_key] = sender_id
            self._poke_warned_in_cooldown[cooldown_key] = False

        if is_spam_warning:
            reply_text = self._pick_poke_reply(chat_key, POKE_SPAM_WARNINGS)
            should_poke_back = False
        else:
            reply_text = self._pick_poke_reply(chat_key, POKE_REPLIES)
            pb_cd = self._config.poke_back_cooldown_sec
            last_pb = self._poke_back_last_trigger.get(chat_key)
            can_poke_back = pb_cd <= 0 or last_pb is None or (now - last_pb) >= pb_cd
            should_poke_back = (
                self._config.poke_back_prob > 0
                and can_poke_back
                and (self._random() < self._config.poke_back_prob)
            )
            if should_poke_back:
                self._poke_back_last_trigger[chat_key] = now

        if chat_type == "group":
            self._group_msgs_since_reply[target_id] = 0
            self._group_last_chime[target_id] = now

        task = CommandTask(
            request_id=uuid.uuid4().hex[:10],
            account_id=account_id,
            connection_id=session.connection_id,
            chat_type=chat_type,
            target_id=target_id,
            sender_id=sender_id,
            message_id="",
            command="poke",
            argument=reply_text,
            poke_back=should_poke_back,
            enqueued_monotonic=now,
        )
        return await self._enqueue(task)
