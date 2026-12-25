"""Conservative classification. No text is retained or used for access control."""
import re
from dataclasses import replace
from datetime import datetime

from .clock import decay_toward, resolve_timezone
from .models import RelationState, number
from .policy import SomaPolicy

CATEGORIES = tuple("greeting normal_chat gratitude positive_feedback praise comfort_kindness "
                   "apology negative_feedback rejection stop_request farewell".split())
POSITIVE = frozenset(CATEGORIES[2:6])

# Pure source of truth for relationship progression (S16). Thresholds are half-open
# intervals on the effective composite score: [0,10), [10,25), [25,45), [45,65),
# [65,85), [85,100].
RELATION_STAGES = (
    ("acquaintance", "初识", "刚建立联系，交流礼貌克制"),
    ("warming", "逐渐熟悉", "已有多次交流，语气更放松"),
    ("casual", "自然随意", "日常对话自然流畅，可适度幽默"),
    ("close", "比较亲近", "熟悉彼此习惯，沟通轻松有温度"),
    ("familiar", "高度熟悉", "默契度高，回应更贴心简练"),
    ("bonded", "长期稳定亲近", "长期稳定信任，从容自然"),
)
RELATION_THRESHOLDS = (0, 10, 25, 45, 65, 85)
# Diminishing returns by stage: early daily chatting warms up smoothly, while
# high familiarity / long-term bonding takes sustained months of interaction.
_STAGE_GAIN = (1.0, .75, .50, .28, .14, .08)


def relation_score(relation: RelationState | None) -> float:
    """Effective composite progression score in [0, 100].

    Trust starts at a neutral baseline of 50; only earned trust above that
    baseline contributes. Tension and hurt gently damp the score, never erase
    earned progression, and inactivity never deducts trust.
    """
    if relation is None:
        return 0.0
    earned_trust = max(0.0, min(100.0, (relation.trust - 50.0) * 2.0))
    raw = (.45 * relation.familiarity
           + .35 * relation.closeness
           + .20 * earned_trust)
    strain = min(1.0, (relation.tension * .6 + relation.hurt * .4) / 100.0)
    return round(max(0.0, min(100.0, raw * (1.0 - .25 * strain))), 4)


def _stage_index(relation: RelationState | None) -> int:
    score = relation_score(relation)
    return sum(1 for threshold in RELATION_THRESHOLDS[1:] if score >= threshold)


def relation_stage(relation: RelationState | None) -> tuple[str, str, str]:
    """Return ``(stage_code, stage_label, description)`` for a relation state."""
    return RELATION_STAGES[_stage_index(relation)]


CARING = frozenset(("emotional_venting", "comfort_seeking", "seeking_comfort"))
SERIOUS = frozenset(("serious_question", "study_tech"))
CASUAL = frozenset(("casual_chat", "greeting", "daily_share", "sharing_daily", "playful_banter",
                    "teasing_joke", "brief_ack", "short_ack", "farewell"))
SKIP = frozenset(("command", "summary", "daily_digest", "repeat", "memory_extract", "admin"))
_IGNORE = re.compile(r'引用|转发|[「」『』“”"‘’]|^>|不是骂你|别误会|开(?:个)?玩笑|'
                     r'(?:笨|菜|蠢|傻|讨厌|烦)(?!.*谢谢).*哈哈|^哈{2,}$|doge|狗头|'
                     r'我(?:好菜|真笨|太笨|好笨)|代码|编程|报错|怎么写|如何|^[/#!！]|^总结|^\+1$', re.I)
_RULES = (
    ("stop_request", r"(?:请)?(?:停下|停止|别说了|别再说了|不要再说了|别回复了|不要回复|闭嘴|别打扰我)"),
    ("apology", r"(?:对不起|抱歉|不好意思|我错了).*"),
    ("gratitude", r"(?:谢谢|多谢|感谢|辛苦了).*"),
    ("praise", r"你(?:真|太|很|好)?(?:棒|厉害|优秀|聪明|可爱)[了呀啊啦]*"),
    ("positive_feedback", r"(?:很有用|有帮助|很有帮助|解决了|说得好|说得对|不错|很好|有用|好评|太好了).*"),
    ("comfort_kindness", r"(?:你也)?(?:别难过|别担心|好好休息|注意休息|加油|没关系|摸摸头|抱抱你).*"),
    ("rejection", r"(?:我)?(?:不喜欢你|讨厌你|不想和你聊了|不想理你)"),
    ("negative_feedback", r"你(?:说错了|答错了|说得不对|真差劲|真笨|好烦|太差了|真没用|真讨厌)"),
    ("greeting", r"你好呀?|嗨|早上好|早安|早|hello|hi"),
    ("farewell", r"再见|拜拜|晚安|回头见"),
)


class HeartEngine:
    daily_cap = 4.
    cooldown_seconds = 120

    def __init__(self, policy=SomaPolicy()):
        self.policy = policy

    @staticmethod
    def classify(text, intent="casual_chat", *, directed_at_bot=True, is_quoted=False,
                 has_quote=False, is_forwarded=False, is_bot_text=False, task_kind="chat"):
        text = text.strip()
        if (not directed_at_bot or is_quoted or has_quote or is_forwarded or is_bot_text or not text
                or task_kind != "chat" or intent in SKIP | SERIOUS | {"teasing_joke", "playful_banter"}
                or _IGNORE.search(text)):
            return ""
        if intent in CARING:
            return "normal_chat"
        for category, rule in _RULES:
            if re.fullmatch(rule, text.rstrip("。！!~～ "), re.I):
                return category
        return intent if intent in ("greeting", "farewell") else "normal_chat"

    @staticmethod
    def decay(state, now):
        dt = max(0, number(now)-max(state.updated_at, state.last_interaction))
        # Round tiny sub-micro unit drift so read-only projections stay deterministic
        # across repeated admin reads within the same instant.
        return replace(state, comfort=round(decay_toward(state.comfort, 60, dt, 14400), 5),
                       hurt=round(decay_toward(state.hurt, 0, dt, 21600), 5),
                       tension=round(decay_toward(state.tension, 0, dt, 7200), 5),
                       updated_at=max(state.updated_at, now))

    def apply(self, state, category, now):
        if category not in CATEGORIES:
            return state
        now = max(number(now), state.updated_at, state.last_interaction)
        in_cooldown = (
            category in state.cooldowns
            and now - state.cooldowns[category] < self.cooldown_seconds
        )
        if in_cooldown:
            # Pure scoring model is cooldown-idempotent; SomaEngine applies
            # interaction_count / last_interaction bookkeeping per confirmed delivery.
            return state
        s = self.decay(state, now)
        day = datetime.fromtimestamp(now, resolve_timezone(self.policy.timezone)).date().isoformat()
        used = s.daily_gain if s.daily_date == day else 0
        positive = category in POSITIVE
        negative = category in ("negative_feedback", "rejection")
        repair = category == "apology"
        base = 0 if negative or category == "stop_request" else .65 if positive else .12
        multiplier = _STAGE_GAIN[_stage_index(s)]
        gain = max(0, min(self.daily_cap - used, base * self.policy.relation_speed * multiplier))
        scored = gain > 0 or negative or repair
        return replace(
            s,
            familiarity=min(100, s.familiarity + gain),
            trust=min(100, s.trust + gain * .55),
            closeness=min(100, s.closeness + gain * .90),
            comfort=min(100, max(0, s.comfort + gain * 1.2 - (2 if negative else 0))),
            hurt=min(100, s.hurt * (.45 if repair else 1) + (4 if negative else 0)),
            tension=min(100, s.tension * (.4 if repair else 1) + (6 if negative else 0)),
            cooldowns={**s.cooldowns, category: now}, daily_date=day, daily_gain=used + gain,
            interaction_count=s.interaction_count + 1,
            scored_count=s.scored_count + (1 if scored else 0),
            last_interaction=now, revision=s.revision + 1,
        )
