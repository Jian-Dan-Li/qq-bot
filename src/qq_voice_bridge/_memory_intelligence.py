"""Conservative, local rules for extracting and comparing long-term memories."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

MEMORY_KINDS = ("preference", "fact", "temporary_state", "recent_event", "todo")
MEMORY_STATUSES = ("active", "archived", "expired", "superseded", "conflict", "pending")
DEFAULT_TTL = {"temporary_state": 86400, "recent_event": 7 * 86400}
SINGLE_VALUE_SLOTS = frozenset({"nickname", "location", "job", "birthday", "schedule"})

CHINESE_STOPWORDS = frozenset("的 了 吗 嘛 呢 啊 呀 吧 么 什么 怎么 如何 请问 是否".split())
GENERIC_LOW_WEIGHT_TERMS = frozenset(
    "喜欢 平时 觉得 经常 比较 一般 有点 时候 东西 今天 通常 可能 感觉 真的 好累 "
    "路上 街上 外面 里面 这边 那边 附近 刚才 刚刚 待会 等会 一会儿 等下 "
    "之前 后来 然后 接着 随便 聊聊 说说 那个 这个 那次 这次 具体 一下".split()
)
_NEGATION_TERMS = frozenset("不 不再 讨厌 忌口 别 没".split())
_TIME_TERMS = frozenset("今天 今晚 明天 昨天 这周 本周 这几天 最近 以前 现在 以后 刚才 刚刚".split())
_SUPPORTING_QUERY_TERMS = CHINESE_STOPWORDS | GENERIC_LOW_WEIGHT_TERMS | _NEGATION_TERMS | _TIME_TERMS | {
    "我", "你", "他", "她", "我们", "你们", "他们", "记得", "记不记得",
}
_SUPPORTING_QUERY_PATTERN = re.compile("|".join(
    map(re.escape, sorted(_SUPPORTING_QUERY_TERMS, key=lambda term: (-len(term), term)))
))
SYNONYM_GROUPS = (
    ("运动", "打球", "羽毛球", "篮球", "跑步", "健身"),
    ("咖啡", "拿铁", "美式", "摩卡", "馥芮白", "提神饮品", "早咖"),
    ("饮品", "奶茶", "果茶", "饮料"),
    ("猫", "猫咪", "喵星人", "喵咪", "小猫"), ("狗", "狗狗", "汪星人"),
    ("住在", "居住地", "住址", "定居", "落户"),
    ("上班", "工作", "通勤", "加班", "地铁"),
    ("程序员", "开发", "写代码", "码农", "编程"),
    ("吃辣", "川菜", "火锅", "麻辣"),
    ("游戏", "打游戏", "手游", "端游"),
    ("动漫", "二次元", "追番", "看番"),
    ("音乐", "听歌", "唱歌", "放点歌", "放歌", "听什么歌", "歌单"),
    ("旅行", "旅游", "出游"),
    ("学习", "考研", "考试", "复习"),
    ("睡觉", "熬夜", "早睡", "作息", "睡眠"),
    ("水果", "苹果", "草莓", "西瓜"),
)


def register_synonym_group(*terms: str) -> None:
    """Register a local vocabulary group without expanding through other groups."""
    global SYNONYM_GROUPS
    group = tuple(dict.fromkeys(_clean(term).lower() for term in terms if term.strip()))
    if len(group) < 2:
        raise ValueError("A synonym group needs at least two distinct terms")
    SYNONYM_GROUPS += (group,)


def expand_query_terms(terms: Iterable[str] | str) -> set[str]:
    direct = {_clean(term).lower() for term in ([terms] if isinstance(terms, str) else terms)}
    return {term for group in SYNONYM_GROUPS if direct.intersection(group) for term in group} - direct


def query_term_weights(
    text: str, tokenize: Callable[[str], Sequence[str]],
) -> tuple[set[str], set[str]]:
    """Keep time, negation and subjects as supporting evidence in a topical match."""
    text = _clean(text).lower()
    # Only mask spans when evaluating bigrams. Keep the original evidence and
    # match registered entities against the original text.
    topical = set(tokenize(_SUPPORTING_QUERY_PATTERN.sub(" ", text))) - _SUPPORTING_QUERY_TERMS
    topical = {term for term in topical if len(term) > 1}
    entities = {term for group in SYNONYM_GROUPS for term in group if term in text}
    # Longest match wins: "提神饮品" must not also expand the generic "饮品" group.
    entities = {
        term for term in entities
        if not any(term != other and term in other for other in entities)
    }
    if len(text) == 1 and text not in _SUPPORTING_QUERY_TERMS and text.isalpha():
        entities.add(text)
    if entities:
        topical = {
            term for term in topical
            if not any(term != entity and term in entity for entity in entities)
        }
    evidence = set(tokenize(text)) | {term for term in _SUPPORTING_QUERY_TERMS if term in text}
    return topical | entities, evidence - CHINESE_STOPWORDS


def query_context_score(evidence: set[str], content: str, polarity: int) -> float:
    time_overlap = sum(term in content for term in evidence & _TIME_TERMS)
    negated = bool(evidence & _NEGATION_TERMS)
    return time_overlap * 1.5 + (3.0 if negated and polarity == -1 else 0.0)

_PRIVATE = re.compile(
    r"(?<!\d)(?:\+?86[ -]*)?1[ -]*[3-9](?:[ -]*\d){9}(?!\d)|"
    r"(?<!\d)\+[1-9](?:[ -]*\d){7,14}(?!\d)|"
    r"(?<!\d)\d(?:[ -]*\d){14,18}(?:[ -]*[xX])?(?!\d)|"
    r"密码|口令|密钥|私钥|验证码|身份证|银行卡|手机号|"
    r"(?<![a-z0-9])(?:token|password|secret|api[_ -]?key|access_token|admin_token|refresh_token|client_secret)(?![a-z0-9])|"
    r"(?:[a-z]:[\\/]|\\\\|~[/\\]|/(?:etc|root|home|var|usr|mnt|opt|tmp|Users|run/secrets)/)\S+|"
    r"(?:^|[/\\\s])(?:\.env\b|\.ssh[/\\]|id_(?:rsa|ed25519)\b)|"
    r"(?i:sk-[a-z0-9_-]{16,}|AIza[0-9a-z_-]{20,}|gh[pousr]_[0-9a-z]{20,}|"
    r"github_pat_[0-9a-z_]{20,}|xox[baprs]-[0-9a-z-]{10,}|"
    r"eyJ[0-9a-z_-]{10,}\.[0-9a-z_-]{10,}|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"\bbearer\s+\S+|\bcookie\s*[:=])",
    re.IGNORECASE,
)
_UNRELIABLE = re.compile(
    r"大概|可能|也许|好像|听说|估计|猜|开玩笑|逗你|骗你的|狗头|滑稽|"
    r"假装|扮演|假设|如果|他说|她说|她觉得|他觉得|群友说|"
    r"(?<![a-z0-9])(?:doge|jk|cos(?:play)?)(?![a-z0-9])",
    re.IGNORECASE,
)
_QUESTION = re.compile(
    r"[?？]|(?:吗|嘛|么)(?=$|[,，。!！])|难道|岂不是|记不记得|是不是|会不会|能不能|为什么|怎么|什么|哪[里个]"
)
_CHATTER = re.compile(
    r"(?:早[安呀]|晚[安呀]|午安|早上好|你好|在吗|收到|好的?|行吧|可以|确实|谢谢|"
    r"笑死(?:了)?|没事|随便聊聊|无语|哈哈+|[哈啊哦嗯呵嘿嘻呀呃额6]+|\+1|111+|\[CQ:[^\]]+\]|\[[^\]]{1,8}\])+",
    re.IGNORECASE,
)
_SLOT_NAMES = {
    "昵称": "nickname", "称呼": "nickname", "名字": "nickname", "住址": "location",
    "居住地": "location", "职业": "job", "工作": "job", "生日": "birthday",
    "日程": "schedule", "偏好": "preference", "爱好": "hobby",
}


@dataclass(frozen=True)
class MemoryIntent:
    action: str
    content: str = ""
    slot: str = ""
    target_query: str = ""
    permanent: bool = False


@dataclass(frozen=True)
class MemoryAssertion:
    content: str
    kind: str
    slot: str
    polarity: int
    speaker_id: str
    subject_id: str
    confidence: float
    is_correction: bool = False


def contains_sensitive_text(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")
    return bool(_PRIVATE.search(re.sub(r"\s|[‐‑‒–—−]", lambda m: " " if m[0].isspace() else "-", normalized)))


def _clean(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().rstrip("。.!！ ").strip()


def is_memory_command_form(text: str) -> bool:
    return bool(re.match(r"^(?:长期记住|帮我记住|记住|忘掉|忘记|删除关于|把我的.+改成|更正|其实我(?:不再|不是))", _clean(text)))


def reliable_user_text(text: str) -> bool:
    cleaned = _clean(text)
    return bool(
        cleaned and not contains_sensitive_text(text) and not _QUESTION.search(cleaned)
        and not _UNRELIABLE.search(cleaned) and not _CHATTER.fullmatch(cleaned)
        and not re.match(r'^[>「『“"]', cleaned)
    )


def is_explicit_memory_request(text: str) -> bool:
    return parse_memory_command(text) is not None or (
        is_memory_command_form(text) and contains_sensitive_text(text)
    )


def is_explicit_unstructured_assertion(text: str) -> bool:
    """Permit an exact source excerpt for declarations outside the recognized slots."""
    return bool(re.match(
        r"^(?:我(?:的.{1,16}是|负责|就读于|毕业于|出生于)|"
        r"[A-Z][\w.-]*(?: [A-Z][\w.-]*)* (?:meets|is|has|starts|works|lives)\s)", text,
    ))


def parse_memory_command(text: str) -> MemoryIntent | None:
    """Recognize commands only when the whole utterance uses an explicit form."""
    text = _clean(text)
    if not text or _UNRELIABLE.search(text) or _QUESTION.search(text) or contains_sensitive_text(text):
        return None
    if match := re.fullmatch(r"(长期记住|帮我记住|记住)[ :：]*(.+)", text):
        content = match[2].strip()
        if content and not _CHATTER.fullmatch(content) and content not in {"了", "啦", "就好", "就行", "吧"}:
            return MemoryIntent("remember", content, permanent=match[1] == "长期记住")
    if match := re.fullmatch(r"(?:忘掉|忘记)[ :：]*(.+)|删除关于(.+)的记忆", text):
        target = (match[1] or match[2]).strip()
        if target and not re.match(r"(?:了|啦|怎么|要|带|说)", target):
            return MemoryIntent("forget", target_query=target)
    if match := re.fullmatch(r"把我的([^,，。]{1,12})改成(.+)", text):
        if match[1] in _SLOT_NAMES and match[2].strip():
            return MemoryIntent("correct", match[2].strip(), _SLOT_NAMES[match[1]], match[1])
    if match := re.fullmatch(r"更正[ :：]*(?:我的)?([^,，。]{1,12}?)(?:为|改成)(.+)", text):
        if match[1] in _SLOT_NAMES and match[2].strip():
            return MemoryIntent("correct", match[2].strip(), _SLOT_NAMES[match[1]], match[1])
    if match := re.fullmatch(r"(?:更正(?:一下)?[ :：]*|其实(?=我(?:不再|不是)))(.+)", text):
        content = match[1].strip()
        if content and content not in {"一下", "了", "完毕"}:
            return MemoryIntent("correct", content, target_query=content)
    return None


_ASSERTIONS = (
    ("fact", "nickname", r"(?:以后叫我|我叫|我的(?:昵称|名字)是)(.+)"),
    ("fact", "birthday", r"我的生日(?:是|在)(.+)"),
    ("fact", "location", r"我(?:现在)?(?:不再住在|不住在|住在|搬到|搬去了|家在)(.+)"),
    ("fact", "job", r"我(?:不再是|不是|是)(?!(?:觉得|说|想|要|能|可以|可能|应该|因为|所以|真的|真|太|很|都|也|就|还|又|再|不|没|在|有|把|被|给|让|跟|和|与|去|来|喜欢|讨厌|随便|开玩笑|逗|问问|试试|看看|听听|感觉|认为|怕|担心|打算|准备|正|刚|才|只|光|瞎|乱|胡|这|那|谁|哪|什么|怎么|为啥|为什么|干嘛|做什么|故意|无意|认真))(.+)"),
    ("fact", "job", r"我(?:在(?![想觉说是有要会能可正刚也都很太还又再这那谁哪什么怎么因为所以])(.+?)工作|的职业是(.+))"),
    ("preference", "food_like", r"(?:我)?(?:平时)?(?:最|很)?(?:喜欢|爱)(?:吃|喝)(.+)"),
    ("preference", "food_dislike", r"我?(?:(?:不再|不|讨厌)(?:喜欢|爱)?(?:吃|喝)|忌口)(.+)"),
    ("preference", "preference", r"我(?:平时)?(?:最|很)?(?:喜欢|爱)用(.+)"),
    ("preference", "hobby", r"(?:我(?:平时)?(?:不再|不)?(?:最)?(?:喜欢|爱好|讨厌)|我的爱好是)(.+)"),
    ("todo", "todo", r"我(?:还)?(?:要记得|待办是|得|需要|打算)(.+)"),
    ("temporary_state", "state", r"我(?:今天|现在|这会儿|目前)(.+)"),
    ("recent_event", "event", r"我(?:昨天|刚刚|上周|最近)(.+)"),
    ("fact", "slang", r"(?:本群|群里|我们群)(?:黑话|管|都叫)(.+)"),
    ("recent_event", "event", r"(?:本群|群里|我们群)(?:昨天|刚刚|上周|最近)(.+)"),
    ("fact", "schedule", r"(?:本群|群里|我们群)(?:约定|规定|每(?:天|日|周|星期|礼拜|月|年|晚|早)(?![都也很太真就还又再]))(.+)"),
    ("fact", "schedule", r"我(?:的日程是|每(?:天|日|周|星期|礼拜|月|年|晚|早)(?![都也很太真就还又再]))(.+)"),
)

_TEMPORARY_WINDOW = r"(?:今天|今晚|今早|本周|这周|这几天|这会儿|此刻|目前)"
_TEMPORARY = re.compile(
    rf"^(?:我{_TEMPORARY_WINDOW}|{_TEMPORARY_WINDOW}[,， ]*我)(.+)"
    rf"|^{_TEMPORARY_WINDOW}[,， ]*(?:不想|想|忙着|正在|有点|很|觉得|感冒|好累)(.*)"
    r"|^(?:我)?(?:现在(?:不想|想|很|有点)|不想|暂时不(?:想|吃|喝|用))(.+)"
)
_CORRECTION_PREFIX = re.compile(r"^(?:不对|说错了|其实)[,，:：\s]*")
_CURRENT_PREFIX = re.compile(r"^我(?:现在|以后)?(?:已经)?(?=不|是|喜欢|住在|叫|讨厌)")


def _correction_parts(body: str) -> tuple[str, str, bool]:
    """Return the current clause and an explicit former value, when supplied."""
    current = _CORRECTION_PREFIX.sub("", body)
    if match := re.fullmatch(r"别叫我(.+?)[,，]\s*(以后叫我.+)", current):
        return match[2], match[1], True
    if match := re.fullmatch(r"(我(?:以前|之前)|以前我?)(.+?)[,， ]*(?:我?现在|我?以后)(.+)", current):
        former = "我" + match[2].rstrip(",， ")
        return "我现在" + match[3], former, True
    if match := re.fullmatch(r"(我?)(.*?)不是(.+?)[,，]\s*(?:而)?是(.+)", current):
        subject, prefix, old, new = match.groups()
        if prefix in {"喜欢喝的", "喜欢吃的", "爱喝的", "爱吃的", "用的", "喝的", "吃的"}:
            verb = prefix[-2]
            return f"我改{verb}{new}", old, True
        if not prefix and new in expand_query_terms({old}) and old in _DRINK_TERMS:
            return f"我改喝{new}", old, True
        return f"{subject or '我'}{prefix}{new}" if prefix else f"我是{new}", old, True
    return current, "", current != body or bool(re.match(
        r"^(?:我)?(?:现在|以后|已经|从今以后|再也)(?:不|改|换)|"
        r"^我(?:不再|改[喝吃用]|换成|不(?:喝|吃|用).+了$)", current
    ))


_SHIFT_PREFERENCE = re.compile(
    r"(?:我)?(?:现在|以后|已经|从今以后|再也)?(?:已经)?"
    r"(?:(?P<negative>不再|不)(?P<avoid>喜欢|爱)?(?P<avoided>喝|吃|用)|"
    r"改(?P<action>喝|吃|用)|换成(?:了)?|(?P<positive>喜欢|爱)(?P<liked>喝|吃|用))(?P<value>.+?)了?"
)
_DRINK_TERMS = frozenset("饮品 奶茶 果茶 饮料 咖啡 拿铁 美式 摩卡 馥芮白 茶".split())


def _preference_shift(body):
    match = _SHIFT_PREFERENCE.fullmatch(body)
    if not match:
        return None
    negative = bool(match["negative"])
    slot = "food_dislike" if negative else "food_like"
    if "用" in (match["avoided"], match["action"], match["liked"]) or (
        not negative and not (match["action"] or match["liked"]) and match["value"] not in _DRINK_TERMS
    ):
        slot = "preference"
    return slot, -1 if negative else 1, match["value"]


def analyze_utterance(text: str, *, speaker_id="", chat_type="private", is_quote=False, is_ai=False) -> MemoryAssertion | None:
    """Resolve group assertions with a full chat_type such as group:123."""
    if is_quote or is_ai or not reliable_user_text(text):
        return None
    cleaned = _clean(text)
    if not cleaned or _QUESTION.search(cleaned) or _UNRELIABLE.search(cleaned):
        return None
    intent = parse_memory_command(cleaned)
    if intent and intent.action == "forget":
        return None
    body = intent.content if intent else cleaned
    current, _, conversational_correction = _correction_parts(body)
    correction = bool((intent and intent.action == "correct") or conversational_correction)
    group = chat_type.startswith("group:") and bool(chat_type[6:].strip())
    if _TEMPORARY.fullmatch(current):
        return MemoryAssertion(body, "temporary_state", "state", -1 if "不想" in current else 1,
                               speaker_id, speaker_id, .9)
    if intent and intent.slot:
        kind = "preference" if intent.slot in {"preference", "hobby"} else "fact"
        return MemoryAssertion(cleaned, kind, intent.slot, 1, speaker_id, speaker_id, .95, True)
    if correction and (shift := _preference_shift(current)):
        slot, polarity, _ = shift
        return MemoryAssertion(body, "preference", slot, polarity, speaker_id, speaker_id, .9, True)
    if correction:
        current = _CURRENT_PREFIX.sub("我", current)
    for kind, slot, pattern in _ASSERTIONS:
        if re.fullmatch(pattern, current):
            public = current.startswith(("本群", "群里", "我们群"))
            if public and not group:
                return None
            negative = re.match(r"(?:我)?(?:平时|现在)?(?:不|讨厌|忌口)", current)
            return MemoryAssertion(
                body, kind, slot, -1 if negative else 1, speaker_id,
                chat_type if public else speaker_id, .9, correction,
            )
    if intent and intent.action == "remember":
        return MemoryAssertion(body, "fact", "", 1, speaker_id, speaker_id, .9)
    return None


def normalize_memory_text(text: str) -> str:
    # Keep punctuation internal to values, such as 1.5, dates and C++.
    return re.sub(r"\s+", " ", _clean(text)).strip()


def _field(fact, key, default=None):
    if hasattr(fact, "keys"):
        return fact[key] if key in fact.keys() else default
    return getattr(fact, key, default)


def _comparison_slot(slot: str) -> str:
    return "food" if slot in {"food_like", "food_dislike"} else slot


def _entity(text: str, slot: str) -> str:
    if match := re.fullmatch(r"把我的[^,，。]{1,12}改成(.+)", text):
        return match[1].strip()
    text, _, correction = _correction_parts(text)
    if correction and (shift := _preference_shift(text)):
        if _comparison_slot(shift[0]) == _comparison_slot(slot):
            return shift[2]
    if correction:
        text = _CURRENT_PREFIX.sub("我", text)
        if slot == "hobby" and re.match(r"^我(?:不|讨厌)", text):
            text = text.removesuffix("了")
    for _, name, pattern in _ASSERTIONS:
        if _comparison_slot(name) == _comparison_slot(slot) and (match := re.fullmatch(pattern, text)):
            value = next(value for value in match.groups() if value is not None).strip()
            return "拿铁" if slot in {"food_like", "food_dislike"} and value == "拿铁咖啡" else value
    return text


def memory_value(content: str, slot: str) -> str:
    return _entity(normalize_memory_text(content), slot)


def cjk_bigrams(text: str) -> set[str]:
    return set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", text))


def memory_query_slots(text: str) -> tuple[str, ...]:
    terms = {
        "nickname": ("昵称", "称呼", "叫什么", "名字"),
        "location": ("住哪", "住在", "居住地", "住址", "家在哪", "定居", "落户"),
        "job": ("职业", "做什么工作", "在哪工作"),
        "birthday": ("生日",),
        "hobby": ("爱好", "兴趣"),
        "schedule": ("日程", "约定", "安排"),
        "todo": ("待办", "还要做"),
        "food_like": ("喜欢吃", "喜欢喝", "爱吃", "爱喝"),
        "food_dislike": ("不吃", "不喝", "忌口"),
    }
    return tuple(slot for slot, names in terms.items() if any(name in text for name in names))


def classify_fact_relation(existing, incoming) -> str:
    if _field(existing, "kind") != _field(incoming, "kind"):
        return "distinct"
    if _field(existing, "subject_id", "") != _field(incoming, "subject_id", ""):
        return "distinct"
    old_slot = _field(existing, "slot", "")
    slot = _field(incoming, "slot", "")
    if _comparison_slot(old_slot) != _comparison_slot(slot):
        return "distinct"
    old = normalize_memory_text(_field(existing, "content", ""))
    new = normalize_memory_text(_field(incoming, "content", ""))
    old_entity, new_entity = _entity(old, old_slot), _entity(new, slot)
    same_polarity = _field(existing, "polarity", 1) == _field(incoming, "polarity", 1)
    if old == new and same_polarity:
        return "exact_duplicate"
    old_terms, new_terms = cjk_bigrams(old), cjk_bigrams(new)
    union = old_terms | new_terms
    similarity = len(old_terms & new_terms) / len(union) if union else 0
    # Only a recognized, equal value can authorize a fuzzy merge.
    if slot and old_entity == new_entity and old_entity:
        if same_polarity and (similarity >= .2 or (old != old_entity and new != new_entity)):
            return "near_duplicate"
        if not same_polarity:
            return "update" if _field(incoming, "is_correction") else "conflict"
    if _field(incoming, "is_correction"):
        _, former, _ = _correction_parts(new)
        if former:
            former = _entity(former, old_slot)
            return "update" if former == old_entity else "distinct"
        if (
            _comparison_slot(slot) == "food" and _field(existing, "polarity", 1) == 1
            and new_entity in expand_query_terms({old_entity})
            and _preference_shift(_correction_parts(new)[0])
        ):
            return "possible_update"
        if slot == old_slot and slot in {"preference", "food_like"}:
            shift = re.match(r"^我?(?:现在|以后|已经)?(?:改([吃喝用])|换成)", _correction_parts(new)[0])
            if shift and (not shift[1] or re.search(rf"(?:喜欢|爱|改){shift[1]}", old)):
                return "uncertain_update"
    if slot in SINGLE_VALUE_SLOTS:
        if _field(incoming, "is_correction"):
            return "update"
        if same_polarity or old_entity == new_entity:
            return "conflict"
    return "distinct"


_FOLLOW_UP_RE = re.compile(
    r"^(?:那)?(?:然后|后来|那个|那次|具体|接着|继续|还有|为什么|为啥|怎么说|展开)"
    r"(?:呢|吗|啊|呀|吧|来着|说说|讲讲|说|讲|怎么样|怎么样呢|看)?$"
)
_TOPIC_TRANSITION_RE = re.compile(
    r"^(?:那|嗯|哦|好|行|算了)?(?:"
    r"换个话题|换一个话题|换话题|聊点别的|聊别的|说点别的|说别的|"
    r"不说这个|不聊这个|不提这个|别提这个|先不说这个|不说这些|不聊这些|"
    r"说回正题|言归正传|话说回来|对了|话说|扯远了|跑题了|转话题|"
    r"就这样|先这样|不提了|不说了|算了|结束这个话题)(?:吧|了|啊|呀|呢|哈|嘛)*$"
)
_EXPLICIT_RECALL_RE = re.compile(
    r"记得|记不记得|忘了|待办|喜欢|偏好|我(?:叫|的|住|上次)|日程"
)
_ALNUM_TERM_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]+")


def is_follow_up_query(text: str) -> bool:
    """Return True for short elliptical follow-ups such as 然后呢 / 具体说说."""
    compact = re.sub(r"[\s,，。!?！？~～]", "", _clean(text))
    return bool(compact) and bool(_FOLLOW_UP_RE.fullmatch(compact))


def _substantive_terms(text: str) -> set[str]:
    """Extract concrete topical terms, ignoring chatter, time and generic connectors."""
    cleaned = _clean(text).lower()
    compact = re.sub(r"[\s,，。!?！？~～]", "", cleaned)
    if not compact or _CHATTER.fullmatch(compact):
        return set()
    masked = _SUPPORTING_QUERY_PATTERN.sub(" ", cleaned)
    terms = cjk_bigrams(masked)
    terms |= set(_ALNUM_TERM_RE.findall(masked))
    return terms


def should_recall_memory(
    query_text: str, *, recent_context: str = "", topic_shift: bool = False,
) -> bool:
    cleaned = _clean(query_text)
    compact = re.sub(r"[\s,，。!?！？~～]", "", cleaned)
    if not compact or _CHATTER.fullmatch(compact) or len(compact) < 2:
        return False
    if _EXPLICIT_RECALL_RE.search(compact):
        return not (topic_shift and _TOPIC_TRANSITION_RE.fullmatch(compact))
    if topic_shift:
        if (
            _TOPIC_TRANSITION_RE.fullmatch(compact)
            or is_follow_up_query(compact)
            or not _substantive_terms(compact)
        ):
            return False
    if is_follow_up_query(compact):
        return bool(_substantive_terms(recent_context))
    return bool(_substantive_terms(compact))


def timestamp(value) -> float:
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return timestamp(datetime.fromisoformat(value))
    except (TypeError, ValueError, OverflowError):
        return 0.0


def compute_effective_score(fact, *, now) -> float:
    kind = _field(fact, "kind", "fact")
    base = {"preference": .8, "fact": .7, "temporary_state": .35, "recent_event": .45, "todo": .75}
    confirmed = timestamp(_field(fact, "last_confirmed_at") or _field(fact, "updated_at"))
    age = max(0.0, timestamp(now) - confirmed)
    half_life = DEFAULT_TTL.get(kind, 90 * 86400)
    confirmations = min(5, max(0, _field(fact, "confirmation_count", 0)))
    strength = base.get(kind, .7) + _field(fact, "importance", .65) + .5 * _field(fact, "confidence", .8)
    return (strength + confirmations * .08) * 2 ** (-age / half_life) + (2 if _field(fact, "pinned") else 0)
