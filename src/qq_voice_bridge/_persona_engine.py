"""Local dialogue decisions and bounded, process-local expression state."""

from __future__ import annotations

import math
import re
import threading
import time
import unicodedata
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Iterable

from .models import ChatMessage


_DEFAULTS = {
    "mode": "natural",
    "conciseness": "balanced",
    "emotion_enabled": True,
    "emotion_intensity": "normal",
    "multi_bubble_preference": "auto",
    "sticker_frequency": "normal",
}
_OPTIONS = {
    "mode": {"natural", "raw"},
    "conciseness": {"concise", "balanced", "detailed"},
    "emotion_intensity": {"subtle", "normal", "expressive"},
    "multi_bubble_preference": {"auto", "single", "conversational"},
    "sticker_frequency": {"off", "low", "normal", "high"},
}
EMOTION_STATES = ("calm", "happy", "surprised", "curious", "serious", "caring")


def dialogue_policy_defaults() -> dict[str, Any]:
    return dict(_DEFAULTS)


def validate_dialogue_policy(patch: object) -> dict[str, Any]:
    if not isinstance(patch, dict) or patch.keys() - _DEFAULTS.keys():
        raise ValueError("Invalid dialogue policy fields")
    for name, value in patch.items():
        if name == "emotion_enabled":
            valid = type(value) is bool
        else:
            valid = isinstance(value, str) and value in _OPTIONS[name]
        if not valid:
            raise ValueError(f"Invalid dialogue policy value for {name}")
    return dict(patch)


def merge_dialogue_policy(
    base: dict[str, Any] | None = None, patch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged = dict(_DEFAULTS)
    if base is not None:
        merged.update(validate_dialogue_policy(base))
    if patch is not None:
        merged.update(validate_dialogue_policy(patch))
    return merged


PERSONA_CONSISTENCY_RULES = (
    "始终遵循开头的人设，保持身份、称呼、关系边界与说话习惯一致。"
    "历史摘要和会话交接只用于延续话题，不得覆盖人设。"
    "只回应对方明确表达的感受，不做心理诊断或推断敏感个人属性，不用内疚、占有或施压来维系互动。"
)
MEMORY_GUIDANCE = "自然融入，不要说'我记得你之前说过'"

_LENGTHS = ("very_short", "short", "medium", "detailed")
_INTENT_TONE = {
    "casual_chat": "按人设自然接话。",
    "greeting": "自然回应问候。",
    "sharing_daily": "回应分享里具体的细节。",
    "emotional_venting": "先理解对方明确说出的感受，少说教，建议留到对方需要时。",
    "seeking_comfort": "先表示理解并给予安慰，避免诊断、说教或施压。",
    "teasing_joke": "轻松接梗，尊重边界。",
    "serious_question": "认真作答，说明关键依据、条件和不确定处。",
    "study_tech": "给出准确、完整的解释和必要步骤，保留有助理解的技术符号与纯文本分行。",
    "short_ack": "简短承接即可。",
    "farewell": "自然道别，避免刻意延长对话。",
}
_EMOTION_TONE = {
    "happy": "轻快", "surprised": "略带惊讶", "curious": "好奇", "serious": "认真", "caring": "温和关切",
}
_SERIOUS = {"study_tech", "serious_question"}
_FOLLOW_UP = re.compile(r"^(?:然后呢|那个呢|那这个呢|为什么呢|怎么说|继续(?:说|讲)?|具体说说|展开(?:说说|讲讲)?|说详细点)(?:[\s，。！？,.!?]|$)")
_TOPIC_SHIFT = re.compile(r"^(?:换(?:个|一个)话题|换个问题|说点别的|另一个问题|话说回来|对了[，,：:]|题外话)")
_TECH = (
    r"\b(?:python|javascript|typescript|java|sql|linux|git|api|http|tcp|udp|dns|tls|ssl|ssh|docker|redis|nginx|numpy|latex|vasp|c\+\+)\b"
    r"|代码|编程|算法|报错|调试|函数|矩阵|微积分|方程|定理|物理|作业|这道题|怎么解|求导|递归|公式|概率|原理|协议|数据库|并发|线程|复杂度|推导"
)
_RULES = (
    ("greeting", r"^(?:你好(?:呀|啊|哇)?|您好|嗨|哈[喽啰]|早(?:上好|安)?|晚上好|午安|hello|hi|hey)$"),
    ("farewell", r"^(?:先走了|我(?:先)?(?:走了|下了|去睡了|睡啦)|下次聊|回头聊|明天见|再见|拜拜|晚安(?:啦|呀)?|bye|good night)$"),
    ("short_ack", r"^(?:嗯+|哦+|好(?:的|呀|吧|哒)?|行(?:吧)?|可以|收到|了解|懂了|知道了|对|谢谢|ok(?:ay)?|thanks)$"),
    ("seeking_comfort", r"安慰(?:我|一下)|想被安慰|想(?:要)?(?:你|人)陪|陪陪我|抱抱我|想(?:要)?(?:个)?抱抱|我该怎么熬"),
    ("study_tech", _TECH),
    ("teasing_joke", r"哈哈|笑死|绷不住|开[个个]?玩笑|逗你|狗头|讲个笑话|^你可真行"),
    ("serious_question", r"为什么|怎么办|请问|是否|能否|有什么区别|原因|风险|如何|怎么(?:办|处理|避免|申请|理解)|吗$|[？?]"),
    ("sharing_daily", r"今天|刚才|刚刚|刚去|昨[天晚]|下班|放学|周末|我(?:刚|终于|已经)"),
)
_RULES = tuple((intent, re.compile(pattern, re.I)) for intent, pattern in _RULES)

_VENT_LINES = tuple(re.compile(pattern) for pattern in (
    r"难过|委屈|伤心|失落|心里(?:很?难受|空落落|堵得慌|沉甸甸)|想哭|掉眼泪|心情不好|焦虑|崩溃",
    r"顶不住|撑不住|扛不住|受不了|喘不过气|压得|忙不过来|快被.{0,8}压垮|快熬不下去",
    r"(?:啥|什么|什么事)都不想(?:干|做)|提不起(?:劲|精神)|打不起精神|懒得(?:吃|动)|"
    r"没(?:能)?缓过来|缓不过来|发(?:了会儿|了会)?呆|不想说话|没胃口|没力气|累|疲惫|精疲力尽|没精神|烦",
))
_VENT_CONTEXT = re.compile(
    r"今天|最近|这[两几]天|这阵子|这段时间|一天|整天|每天|一连|一直|好几天|到现在|动不动|"
    r"连.{0,10}都|又被|越来越|反复|怎么都|下班后"
)
_VENT_STANCE = re.compile(r"感觉|觉得|有点|其实|好像|快要?|真的|实在|怎么也")
_VENT_PLAIN = re.compile(
    r"好(?:难过|委屈|伤心|焦虑)|很(?:难过|委屈|伤心|失落)|"
    r"心里(?:很?难受|空落落|堵得慌|沉甸甸)|(?:忍不住|动不动就)想哭"
)
_VENT_IMPACT = re.compile(
    r"顶不住|撑不住|扛不住|提不起(?:劲|精神)|缓不过来|没(?:能)?缓过来|"
    r"(?:啥|什么|什么事)都不想(?:干|做)|没胃口|打不起精神|不想说话|懒得吃|喘不过气|熬不下去"
)
_VENT_JOKE = re.compile(r"哈哈|呵呵|嘿嘿|笑死|笑不活|狗头|开玩笑|反话|反讽|才怪|手动滑稽|[😂🤣🙃]|乐死")
_VENT_QUOTE = re.compile(r"“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|\"[^\"]*\"")
_VENT_REPORTED = re.compile(
    r"^(?:(?:我(?:的)?)?(?:他|她|朋友|同事|同学|舍友|室友|网友|别人|对方|妈|爸|姐|哥|弟|妹)"
    r"(?:刚刚|刚才|跟我|就|也|又)?(?:说|问|讲|抱怨|吐槽|发消息)|据说|听说)"
)
_VENT_OTHER = re.compile(
    r"^(?:你(?:们)?|他(?:们)?|她(?:们)?|朋友|同事|同学|室友|网友|别人|对方|"
    r"我(?:的)?(?:朋友|同事|同学|室友|妈|爸|姐|哥))"
)
_VENT_QUESTION = re.compile(r"[？?]|(?:吗|么)$|^(?:请问|为什么|如何|怎样|怎么|有没有人|如果|假如|要是|我是不是)")
_VENT_NEGATED = re.compile(r"^(?:(?:我|其实|已经|也|现在|今天)\s*)*(?:没(?:有)?|并不|不(?:怎么|太|再)?)"
                           r"(?:觉得|那么|很)?(?:难过|委屈|伤心|失落|想哭|累|烦|焦虑)")


def _venting_score(text: str) -> tuple[int, bool]:
    # Score self-reports clause by clause so a quote or a question cannot supply
    # evidence for an unrelated statement. Chinese self-reports often omit 我.
    own_text = _VENT_QUOTE.sub("，", text)
    peak, supporting = 0, 0
    had_cue = any(pattern.search(text) for pattern in _VENT_LINES)
    previous_context = reported = False
    for match in re.finditer(r"([^，。！？；,.!?;\n]+)([，。！？；,.!?;\n]*)", own_text):
        clause, ending = match[1].strip(), match[2]
        if _VENT_REPORTED.search(clause):
            reported = True
        elif re.match(r"^(?:(?:但|而|至于|不过)\s*)?我(?:自己|觉得|最近|也|却|这|其实|今天|很|已经|快|有点)", clause):
            reported = False
        quoted_or_reported = reported
        if re.search(r"[。！？；.!?;\n]", ending):
            reported = False
        clause += "？" if re.search(r"[？?]", ending) else ""
        if quoted_or_reported:
            previous_context = False
            continue
        if _VENT_OTHER.search(clause) or _VENT_QUESTION.search(clause) or _VENT_NEGATED.search(clause):
            previous_context = False
            continue
        signals = sum(bool(pattern.search(clause)) for pattern in _VENT_LINES)
        context = bool(_VENT_CONTEXT.search(clause))
        if not signals:
            previous_context = context
            continue
        score = 2 * signals
        score += 2 * bool(_VENT_PLAIN.search(clause) or _VENT_IMPACT.search(clause))
        score += bool(re.search(r"^我|让我|把我|得我|对我|我自己", clause))
        score += (context or previous_context) + bool(_VENT_STANCE.search(clause))
        previous_context = context
        peak = max(peak, score)
        supporting += 1
    if _VENT_JOKE.search(text):
        return 0, had_cue
    return peak + min(2, max(0, supporting - 1) * 2), had_cue


@dataclass(frozen=True)
class DialogueIntent:
    intent: str
    topic_shift: bool
    is_follow_up: bool
    is_serious: bool
    length_tier: str


def _message_body(text: str) -> str:
    return re.sub(r"^\s*\[(?:群友|用户)[^\]\n]*\]\s*[:：]?\s*", "", text).strip()


def _intent(text: str) -> str:
    if not text:
        return "casual_chat"
    stripped = text.rstrip("。！!～~ ")
    venting_score, has_venting_cue = _venting_score(stripped)
    for name, pattern in _RULES:
        if name == "study_tech" and venting_score >= 5:
            return "emotional_venting"
        if name == "sharing_daily" and has_venting_cue:
            return "casual_chat"
        if pattern.search(stripped):
            return name
    return "casual_chat"


def classify_dialogue_intent(
    message: str, history: Iterable[ChatMessage] = (), *, conciseness: str = "balanced",
) -> DialogueIntent:
    body = _message_body(message)
    shift = _TOPIC_SHIFT.match(body)
    if shift:
        body = body[shift.end():].lstrip("，。！？：: ,")
    follow_up = bool(not shift and _FOLLOW_UP.match(body))
    intent = _intent(body)
    if follow_up:
        recent = next((
            _message_body(item.content)
            for item in reversed(tuple(history or ())[-8:])
            if item.role == "user" and not _FOLLOW_UP.match(_message_body(item.content))
        ), "")
        intent = _intent(recent) if recent else "casual_chat"
        if intent in {"short_ack", "greeting", "farewell"}:
            intent = "casual_chat"
    serious = intent in _SERIOUS
    if intent in {"short_ack", "greeting", "farewell"}:
        tier = 0 if intent == "short_ack" or conciseness == "concise" else 1
    elif serious:
        tier = 3 if follow_up or len(body) >= 45 or conciseness == "detailed" else 2
    else:
        tier = 2 if len(body) >= 70 else 1
        tier = max(0, min(3, tier + {"concise": -1, "detailed": 1}.get(conciseness, 0)))
        if intent in {"emotional_venting", "seeking_comfort"}:
            tier = max(1, tier)
    return DialogueIntent(intent, bool(shift), follow_up, serious, _LENGTHS[tier])


class _ScopedStore:
    def __init__(self, max_entries: int, ttl_sec: float, clock) -> None:
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("Invalid dialogue store limits")
        if (
            isinstance(ttl_sec, bool)
            or not isinstance(ttl_sec, (int, float))
            or not math.isfinite(ttl_sec)
            or ttl_sec <= 0
        ):
            raise ValueError("Invalid dialogue store limits")
        self._max_entries = max_entries
        self._ttl = float(ttl_sec)
        self._clock = clock
        self._entries: OrderedDict[tuple[str, str], tuple[float, Any]] = OrderedDict()
        self._lock = threading.RLock()

    def _read(self, key: tuple[str, str], now: float):
        entry = self._entries.get(key)
        if entry is None:
            return None
        if now - entry[0] >= self._ttl:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return entry

    def _write(self, key: tuple[str, str], now: float, value: Any) -> None:
        for old_key, (touched, _) in tuple(self._entries.items()):
            if now - touched >= self._ttl:
                del self._entries[old_key]
        self._entries[key] = (now, value)
        self._entries.move_to_end(key)
        if len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)


class EmotionStateStore(_ScopedStore):
    STATES = EMOTION_STATES

    def __init__(
        self, *, max_entries: int = 512, decay_half_life_sec: float = 600.0,
        ttl_sec: float = 1800.0, clock=time.monotonic,
    ) -> None:
        super().__init__(max_entries, ttl_sec, clock)
        if (
            isinstance(decay_half_life_sec, bool)
            or not isinstance(decay_half_life_sec, (int, float))
            or not math.isfinite(decay_half_life_sec)
            or decay_half_life_sec <= 0
        ):
            raise ValueError("Invalid emotion half-life")
        self._half_life = float(decay_half_life_sec)

    def _weights(self, key: tuple[str, str], now: float) -> dict[str, float]:
        entry = self._read(key, now)
        if entry is None:
            return {}
        updated, weights = entry
        decay = 2 ** (-(now - updated) / self._half_life)
        return {name: weight * decay for name, weight in weights.items()}

    @staticmethod
    def _state(weights: dict[str, float]) -> str:
        strongest = max(weights, key=weights.get, default="calm")
        return strongest if weights.get(strongest, 0) >= 0.30 else "calm"

    def get(self, account_id: str, chat_key: str) -> str:
        with self._lock:
            return self._state(self._weights((account_id, chat_key), self._clock()))

    def update(
        self, account_id: str, chat_key: str, intent: DialogueIntent | str, *,
        message: str = "", enabled: bool = True, mode: str = "natural",
    ) -> str:
        if isinstance(intent, str):
            intent = DialogueIntent(intent, False, False, intent in _SERIOUS, "short")
        key = (account_id, chat_key)
        with self._lock:
            if not enabled or mode == "raw":
                self._entries.pop(key, None)
                return "calm"
            if not all(key):
                return "calm"
            target = {
                "emotional_venting": "caring", "seeking_comfort": "caring",
                "study_tech": "serious", "serious_question": "serious", "teasing_joke": "happy",
            }.get(intent.intent)
            if target is None and re.search(r"^(?:哇|竟然|居然|没想到)", _message_body(message)):
                target = "surprised"
            if target is None and (intent.is_follow_up or intent.intent == "sharing_daily"):
                target = "curious"
            now = self._clock()
            weights = {name: weight * 0.65 for name, weight in self._weights(key, now).items()}
            if target is not None:
                weights[target] = weights.get(target, 0) + 0.35
            if weights:
                self._write(key, now, weights)
            return self._state(weights)


_TEMPLATES = ("很高兴为您", "当然可以", "总的来说", "我是你的助手", "有什么可以帮您", "希望能帮到你")
_SELF_INTRO_RE = re.compile(
    r"(?:^|[。！？!?\n])\s*(?:我是|我叫|这里是)[^，。！？,.!?\n]{1,16}(?:[，,。！？!?]|$)"
)
_RHETORICAL = re.compile(r"(你呢|是不是|对不对|你说呢|你觉得呢|你怎么看)[？?]*$")
_CLAUSE = re.compile(r"[\s，。！？、；：,.!?;:]+")
_QUESTION = re.compile(r"[？?]|为什么|如何|怎么|吗[。！!]*$")
_FLAG_GUIDANCE = {
    "opening": "换一种自然开头，直接回应重点。",
    "ending": "换一种自然收尾，避免惯用的反问。",
    "template": "省去反复出现的套话和自我介绍。",
    "answered_question": "沿用必要事实，简洁衔接已答部分并补充当前所需信息。",
    "sticker_category": "避免连续使用同类表情，贴合当前语境再选用。",
    "short_reply": "简短接话时换个说法，也可以顺着当前细节接一句。",
}


def _fingerprint(text: str) -> bytes:
    return sha256(text.encode("utf-8")).digest()


@dataclass(frozen=True)
class _ReplyFeatures:
    opening: bytes | None
    ending: bytes | None
    templates: frozenset[str]
    question: bytes | None
    short_reply: bytes | None = None


def _short_reply_fingerprint(reply: str) -> bytes | None:
    normalized = "".join(
        char for char in unicodedata.normalize("NFKC", reply).casefold()
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )
    if not 1 <= len(normalized) <= 14:
        return None
    match = re.fullmatch(r"(嗯+|好|确实|对|是|行|哦+|噢+)(?:嗯|呀|啊|呢|哦|哒|的|吧)*", normalized)
    if match:
        normalized = re.sub(r"^(.)\1+$", r"\1", match[1])
    return _fingerprint(normalized)


def _reply_features(reply: str, user_message: str, *, serious: bool = False) -> _ReplyFeatures:
    # Keep derived features only. Technical lists and repeated facts are not whole-reply matches.
    clauses = [part for part in _CLAUSE.split(reply.strip().casefold()) if part]
    first = clauses[0] if clauses and 2 <= len(clauses[0]) <= 24 else ""
    last = clauses[-1] if clauses and 2 <= len(clauses[-1]) <= 12 else ""
    rhetorical = _RHETORICAL.search(reply.rstrip("。！! "))
    question = _message_body(user_message)
    templates = {phrase for phrase in _TEMPLATES if phrase in reply}
    if _SELF_INTRO_RE.search(reply):
        templates.add("self_intro")
    return _ReplyFeatures(
        _fingerprint(first[:12]) if first else None,
        _fingerprint(rhetorical[1] if rhetorical else last) if rhetorical or last else None,
        frozenset(templates),
        _fingerprint(_CLAUSE.sub("", question.casefold())) if reply and _QUESTION.search(question) else None,
        None if serious else _short_reply_fingerprint(reply),
    )


class ExpressionHistoryStore(_ScopedStore):
    def __init__(self, *, max_entries: int = 512, ttl_sec: float = 3600.0, clock=time.monotonic) -> None:
        super().__init__(max_entries, ttl_sec, clock)

    def record(
        self, account_id: str, chat_key: str, reply: str, *,
        user_message: str = "", sticker_category: str | None = None, serious: bool = False,
    ) -> None:
        clean_reply = (reply or "").strip()
        clean_sticker = (sticker_category or "").strip()
        if not account_id or not chat_key or not (clean_reply or clean_sticker):
            return
        key = (account_id, chat_key)
        with self._lock:
            now = self._clock()
            entry = self._read(key, now)
            replies, stickers = entry[1] if entry else (deque(maxlen=8), deque(maxlen=4))
            if clean_reply:
                replies.append(_reply_features(clean_reply, user_message, serious=serious))
            if clean_sticker:
                stickers.append(_fingerprint(clean_sticker.casefold()))
            self._write(key, now, (replies, stickers))

    def flags(
        self, account_id: str, chat_key: str, message: str, *,
        serious: bool = False, sticker_categories: Iterable[str] = (),
    ) -> tuple[str, ...]:
        with self._lock:
            entry = self._read((account_id, chat_key), self._clock())
            if entry is None:
                return ()
            replies, stickers = entry[1]
            flags: list[str] = []
            for feature in ("opening", "ending"):
                values = [getattr(item, feature) for item in replies if getattr(item, feature) is not None]
                if not serious and len(set(values)) < len(values):
                    flags.append(feature)
            if not serious and len(replies) >= 2:
                recent = [item.short_reply for item in replies]
                counts = Counter(value for value in recent if value is not None)
                if (recent[-1] is not None and recent[-2] == recent[-1]) or any(
                    count >= 3 for count in counts.values()
                ):
                    flags.append("short_reply")
            templates = [phrase for item in replies for phrase in item.templates]
            if len(set(templates)) < len(templates):
                flags.append("template")
            question = _reply_features("answer", message).question
            if question is not None and any(item.question == question for item in replies):
                flags.append("answered_question")
            available = {_fingerprint(category.strip().casefold()) for category in sticker_categories if category.strip()}
            if (
                len(stickers) >= 2
                and stickers[-1] == stickers[-2]
                and (not available or stickers[-1] in available)
            ):
                flags.append("sticker_category")
            return tuple(flags)


@dataclass(frozen=True)
class DialogueDecision:
    mode: str
    intent: DialogueIntent
    emotion: str
    bubble_plan: str
    sticker_gate: str
    anti_repeat_flags: tuple[str, ...]

    @property
    def length_tier(self) -> str:
        return self.intent.length_tier

    def guidance(self, *, emotion_intensity: str = "normal") -> str:
        if self.mode == "raw":
            return ""
        length = {
            "very_short": "一句以内自然接话。", "short": "简短回应。", "medium": "适当展开关键信息。",
            "detailed": "按问题所需充分展开，复杂内容可分行。",
        }
        parts = [
            _INTENT_TONE.get(self.intent.intent, _INTENT_TONE["casual_chat"]),
            length.get(self.intent.length_tier, length["short"]),
        ]
        if self.intent.is_serious:
            parts.append("字数与句数建议可随解释需要放宽，保留清晰的纯文本结构。")
        if self.intent.topic_shift:
            parts.append("跟随新话题。")
        if self.intent.is_follow_up:
            parts.append("承接前文，补充对方追问的部分。")
        if self.emotion != "calm" and not self.intent.is_serious and (
            self.intent.intent not in {"seeking_comfort", "emotional_venting"} or self.emotion == "caring"
        ):
            intensity = {"subtle": "略带", "normal": "自然带出", "expressive": "较鲜明地表达"}
            level = intensity.get(emotion_intensity, intensity["normal"])
            tone = _EMOTION_TONE.get(self.emotion)
            if tone:
                parts.append(f"{level}{tone}的语气，以当前话题为准。")
        if self.bubble_plan == "single":
            parts.append("组织成一条连贯消息。")
        elif self.bubble_plan == "conversational":
            parts.append("按自然聊天停顿组织短句。")
        if self.sticker_gate in {"low", "normal", "high"}:
            parts.append({
                "low": "只在明显增色时附表情标记。", "normal": "贴合语境时才附表情标记。",
                "high": "有贴合语境的表情时可优先用表情标记。",
            }[self.sticker_gate])
        for flag in self.anti_repeat_flags:
            hint = _FLAG_GUIDANCE.get(flag)
            if hint:
                parts.append(hint)
        return "\n".join(parts)


class DialogueDecisionLog:
    def __init__(self, *, clock=time.time) -> None:
        self._clock = clock
        self._entries: deque[dict[str, Any]] = deque(maxlen=60)
        self._lock = threading.RLock()

    def record(
        self, decision: DialogueDecision, *, chat_type: str = "unknown",
        memory_injected: bool = False,
    ) -> None:
        def allowed(value: Any, choices, fallback: str) -> str:
            return value if isinstance(value, str) and value in choices else fallback

        with self._lock:
            self._entries.append({
                "timestamp": self._clock(),
                "chat_type": allowed(chat_type, {"private", "group"}, "unknown"),
                "mode": allowed(decision.mode, _OPTIONS["mode"], "raw"),
                "intent": allowed(decision.intent.intent, _INTENT_TONE, "casual_chat"),
                "emotion": allowed(decision.emotion, EMOTION_STATES, "calm"),
                "length_tier": allowed(decision.intent.length_tier, _LENGTHS, "short"),
                "memory_mode": "injected" if memory_injected else "none",
                "bubble_plan": allowed(decision.bubble_plan, _OPTIONS["multi_bubble_preference"], "auto"),
                "sticker_gate": allowed(decision.sticker_gate, _OPTIONS["sticker_frequency"], "off"),
                "anti_repeat_flags": tuple(
                    flag for flag in decision.anti_repeat_flags
                    if isinstance(flag, str) and flag in _FLAG_GUIDANCE
                ),
            })

    def snapshot(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(dict(entry) for entry in self._entries)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class DialogueEngine:
    """Coordinates local intent, emotion, anti-repeat, and telemetry state."""

    def __init__(
        self, *, clock=time.monotonic, wall_clock=time.time,
        emotion_store: EmotionStateStore | None = None,
        expression_store: ExpressionHistoryStore | None = None,
        decision_log: DialogueDecisionLog | None = None,
    ) -> None:
        self.emotion_store = emotion_store if emotion_store is not None else EmotionStateStore(clock=clock)
        self.expression_store = (
            expression_store if expression_store is not None else ExpressionHistoryStore(clock=clock)
        )
        self.decision_log = decision_log if decision_log is not None else DialogueDecisionLog(clock=wall_clock)

    @staticmethod
    def resolve_policy(policy: dict[str, Any] | None = None) -> dict[str, Any]:
        if policy is None:
            return dialogue_policy_defaults()
        return merge_dialogue_policy(dialogue_policy_defaults(), policy)

    def plan(
        self, *, account_id: str, chat_key: str, message: str,
        history: Iterable[ChatMessage] = (), policy: dict[str, Any] | None = None,
        sticker_categories: Iterable[str] = (), chat_type: str = "unknown",
        memory_injected: bool = False, record: bool = True,
    ) -> DialogueDecision:
        resolved = self.resolve_policy(policy)
        intent = classify_dialogue_intent(
            message, tuple(history or ()), conciseness=resolved["conciseness"],
        )
        emotion = self.emotion_store.update(
            account_id, chat_key, intent, message=message,
            enabled=bool(resolved["emotion_enabled"]), mode=resolved["mode"],
        )
        flags = self.expression_store.flags(
            account_id, chat_key, message,
            serious=intent.is_serious, sticker_categories=tuple(sticker_categories or ()),
        )
        decision = DialogueDecision(
            mode=resolved["mode"],
            intent=intent,
            emotion=emotion,
            bubble_plan=resolved["multi_bubble_preference"],
            sticker_gate=resolved["sticker_frequency"],
            anti_repeat_flags=flags,
        )
        if record:
            self.decision_log.record(
                decision, chat_type=chat_type, memory_injected=memory_injected,
            )
        return decision

    def guidance(self, decision: DialogueDecision, policy: dict[str, Any] | None = None) -> str:
        resolved = self.resolve_policy(policy)
        if resolved["mode"] == "raw":
            return ""
        return decision.guidance(emotion_intensity=resolved["emotion_intensity"])

    def record_reply(
        self, account_id: str, chat_key: str, reply: str, *,
        user_message: str = "", sticker_category: str | None = None,
    ) -> None:
        self.expression_store.record(
            account_id, chat_key, reply,
            user_message=user_message, sticker_category=sticker_category,
            serious=classify_dialogue_intent(user_message).is_serious,
        )
