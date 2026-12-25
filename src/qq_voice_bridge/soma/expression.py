"""Select short, authored tone suggestions without interpolating conversation data."""
from dataclasses import replace

from .heart import CARING, CASUAL, SERIOUS, relation_stage
from .models import EXPRESSION_FACTORS, SomaExpressionPlan
from .policy import SomaPolicy
from .rhythm import RhythmEngine

# Every base mood has a clean candidate voice list; selection strictly filters
# against the voices the current TTS actually offers.
_VOICES = {
    "平静": ("neutral", "平静"),
    "开心": ("happy", "开心"),
    "兴奋": ("happy", "excited", "兴奋"),
    "满足": ("happy", "开心", "平静"),
    "低落": ("calm", "平静", "gentle"),
    "焦虑": ("calm", "平静", "gentle"),
    "生气": ("calm", "neutral", "平静"),
    "委屈": ("gentle", "caring", "温柔", "平静"),
    "无聊": ("happy", "neutral", "平静"),
    "疲倦": ("calm", "平静", "neutral"),
}
_TONES = {
    "平静": "语气平和自然，顺着对方的话继续交流。",
    "开心": "语气可以轻快些。",
    "兴奋": "自然表达热情，给对方留出回应的空间。",
    "满足": "语气温和放松。",
    "低落": "表达平和些，认真回应对方。",
    "焦虑": "放缓语气，把意思说清楚。",
    "生气": "保持克制，专注对方的问题。",
    "委屈": "温和地说明想法。",
    "无聊": "顺着话题里有趣的细节交流。",
    "疲倦": "措辞简洁柔和，完整回应对方。",
}
# Subtle warmth/relaxation gradient across all six stages, never a single cliff.
_RELATION_TONES = {
    "acquaintance": ("保持礼貌克制，简短自然地回应。", "restrained", ("neutral", "平静")),
    "warming": ("语气自然放松，礼貌地接住对方的话。", "warm", ("neutral", "平静")),
    "casual": ("用自然随意的语气接话，顺着话题轻松交流。", "warm", ("neutral", "平静", "happy")),
    "close": ("用熟悉轻松的语气回应，带着温和的分寸感。", "warm", ("gentle", "平静", "neutral")),
    "familiar": ("用熟悉默契的语气接话，回应更贴心简练，尊重对方的边界。", "warm", ("gentle", "平静", "neutral")),
    "bonded": ("用从容自然的语气回应，信任彼此的分寸，不必刻意客套。", "warm", ("gentle", "平静", "neutral")),
}
_STAGE_WEIGHT = {
    "acquaintance": 0.0, "warming": .18, "casual": .38,
    "close": .58, "familiar": .76, "bonded": .90,
}
_RESTRAINED_GUIDANCE = "放缓语气，把意思说清楚，保持克制，不施加压力。"
_SERIOUS_VOICES = ("neutral", "平静")
_CARING_VOICES = ("caring", "gentle", "温柔", "neutral")
_CALM_VOICES = ("calm", "平静", "neutral")


def _body_signals(s, influence):
    """Return ``(pressure, tired, low_social, hungry)`` with smooth thresholds."""
    b = s.body
    pressure = max(
        100.0 if b.asleep else 0.0,
        b.sleepiness,
        b.fatigue,
        min(100.0, b.sleep_debt * 8.0),
        max(0.0, 65.0 - b.comfort) * 2.0,
    )
    return (
        pressure,
        pressure >= 88.0 - 18.0 * influence,
        b.social_energy <= 28.0 + 24.0 * influence,
        b.hunger >= 92.0 - 10.0 * influence,
    )


def _relation_profile(s, influence):
    """Return ``(stage_code, salience, strain)`` from stage, trust, familiarity and hurt/tension."""
    code, _, _ = relation_stage(s.relation)
    r = s.relation
    if r is None:
        return code, 0.0, 0.0
    strain = min(1.0, (r.tension * .6 + r.hurt * .4) / 60.0)
    trust_bonus = max(-1.0, min(1.0, (r.trust - 50.0) / 50.0))
    familiarity_bonus = r.familiarity / 100.0
    salience = (_STAGE_WEIGHT[code] * (0.75 + 0.15 * trust_bonus + 0.10 * familiarity_bonus)
                * (1.0 - 0.75 * strain) * influence)
    return code, salience, strain


def _mind_signals(s, influence, strain):
    """Return ``(mood_salient, low_stability, reserved, curious, concise)``."""
    m = s.mind
    return (
        m.intensity * (0.5 + 0.5 * influence) >= 0.24,
        m.stability < 55 and (strain > .2 or m.intensity > .2),
        m.security < 45 or strain > .35,
        m.curiosity >= 100.0 - 30.0 * influence,
        (m.expression_need <= 20.0 + 20.0 * (1.0 - influence)
         or m.social_need <= 18.0 + 18.0 * (1.0 - influence)),
    )


def _factor_tags(intent, *, tired, low_social, hungry, mood_salient, low_stability,
                 reserved, curious, concise, stage_code):
    tags = []

    def add(tag):
        if tag in EXPRESSION_FACTORS and tag not in tags:
            tags.append(tag)

    if intent in SERIOUS:
        add("serious_tech")
    elif intent in CARING:
        add("caring")
    if tired:
        add("sleepy")
    if low_social:
        add("low_social_energy")
    if hungry:
        add("hungry")
    if mood_salient:
        add("mood")
    if low_stability:
        add("low_stability")
    if reserved:
        add("reserved")
    if curious:
        add("curious")
    if concise:
        add("concise")
    add("relation_" + stage_code)
    return ",".join(tags[:6])


def _fingerprint(s, *, bucket, stage_code, tired, low_social, hungry, low_stability):
    """Coarse, redacted state bands for cache keying and anti-repetition."""
    b = s.body
    body_band = ("asleep" if b.asleep else "sleepy" if tired else
                 "low_social" if low_social else "hungry" if hungry else "steady")
    mind_band = str(min(3, int(s.mind.intensity * 4)))
    stability_band = ("fragile" if low_stability else
                      "steady" if s.mind.stability >= 65 else "calm")
    return f"{bucket}-{stage_code}-{body_band}-{s.mind.primary_emotion}-{mind_band}-{stability_band}"


class SomaExpressionBuilder:
    def __init__(self, policy=SomaPolicy()):
        self.policy = policy

    def build(self, snapshot, *, intent, task_kind="chat", is_raw_mode=False,
              emotion_enabled=True, available_voice_emotions=(), recent_history=()):
        p = self.policy
        s = snapshot
        effective = s.mode
        budget = 160 if intent in CARING else 40 if intent in SERIOUS else 90 if intent in CASUAL else 0
        if task_kind != "chat":
            budget = 0
        influence = p.expression_influence
        emotion = s.mind.primary_emotion
        _, tired, low_social, hungry = _body_signals(s, influence)
        stage_code, relation_salience, strain = _relation_profile(s, influence)
        mood_salient, low_stability, reserved, curious, concise = _mind_signals(s, influence, strain)
        bucket = "serious" if intent in SERIOUS else "caring" if intent in CARING else "chat"
        factors = _factor_tags(
            intent, tired=tired, low_social=low_social, hungry=hungry,
            mood_salient=mood_salient, low_stability=low_stability, reserved=reserved,
            curious=curious, concise=concise, stage_code=stage_code,
        )
        fingerprint = _fingerprint(
            s, bucket=bucket, stage_code=stage_code, tired=tired, low_social=low_social,
            hungry=hungry, low_stability=low_stability,
        )
        plan = SomaExpressionPlan(
            intent=intent if intent in CASUAL | CARING | SERIOUS else "",
            token_budget=budget, state_fingerprint=fingerprint, factors=factors,
        )
        if is_raw_mode or effective == "off" or p.mode == "off" or not p.inject_enabled:
            return replace(plan, skip_reason="disabled")
        if not budget or not emotion_enabled or s.health.status != "ok":
            return replace(plan, skip_reason="filtered")
        if influence <= 0:
            return replace(plan, skip_reason="low_salience")

        body = relation = ""
        voices = _VOICES.get(emotion, ("neutral", "平静"))
        # Priority 1: accuracy on serious/technical questions; never lazy or intimate.
        if intent in SERIOUS:
            guidance = "准确完整地回答，说明依据和必要步骤。"
            tendency = "clear"
            voices = _SERIOUS_VOICES
        # Priority 2: caring for emotional venting / comfort seeking, respecting stability.
        elif intent in CARING:
            guidance = "先理解对方说出的感受，温和地回应具体困扰。尊重对方的节奏，等对方需要时再提供建议。"
            tendency = "caring"
            voices = _CARING_VOICES
        # Priority 3: salient physical fatigue/sleepiness and social energy.
        elif tired:
            body = "sleepy"
            hint = RhythmEngine(p).sleep_hint()
            guidance = (hint + "，措辞简洁平和，完整回应对方的意思。" if low_social
                        else hint + "，完整回应对方的意思。")
            tendency = "gentle"
            voices = _CALM_VOICES
        elif low_social:
            guidance = "措辞简洁平和，给对方留出回应的空间。"
            tendency = "brief"
            voices = _CALM_VOICES
        elif hungry:
            body = "hungry"
            guidance = "措辞简练些，话题自然涉及饮食时可以顺势接话。"
            tendency = "brief"
        # Priority 4: primary mood, stability/security, curiosity, expression/social need.
        elif low_stability or s.mind.security < 45:
            guidance = _RESTRAINED_GUIDANCE
            tendency = "restrained"
            voices = _CALM_VOICES
        elif curious:
            guidance = "顺着对方提到的细节，轻轻带出一个自然的小问题。"
            tendency = "expressive"
        elif concise:
            guidance = "措辞简练平和，把重点说清楚。"
            tendency = "brief"
        elif mood_salient and emotion in _TONES:
            guidance = _TONES[emotion]
            tendency = "expressive"
        # Priority 5: subtle relation-stage gradient (not a single closeness cliff).
        elif relation_salience >= .20:
            relation = stage_code
            stage_guidance, tendency, stage_voices = _RELATION_TONES[stage_code]
            guidance = _RESTRAINED_GUIDANCE if strain > .25 else stage_guidance
            if strain > .25:
                tendency = "restrained"
            voices = stage_voices
        else:
            return replace(plan, skip_reason="low_salience")

        for prior in tuple(recent_history)[-3:]:
            if prior is None:
                continue
            if (prior.state_fingerprint == fingerprint
                    or (prior.inject and prior.guidance == guidance)):
                return replace(plan, skip_reason="repeated")
        voice = ""
        if p.voice_emotion_enabled and available_voice_emotions:
            voice = next((v for v in voices if v in available_voice_emotions), "")
        candidate_tokens = len(guidance) * 2
        candidate = dict(
            would_inject=True,
            would_use_voice_hint=voice,
            would_expression_tendency=tendency,
            would_body_summary=body,
            would_relation_summary=relation,
            estimated_candidate_tokens=candidate_tokens,
            primary_emotion=emotion,
        )
        if effective != "active":
            # Shadow mode computes the full candidate decision with zero actual injection.
            return replace(plan, skip_reason="shadow", candidate_guidance=guidance, **candidate)
        return replace(plan, inject=True, guidance=guidance, estimated_tokens=candidate_tokens,
                       voice_emotion_hint=voice, body_summary=body,
                       relation_summary=relation, expression_tendency=tendency,
                       actual_injected=True, actual_tokens=candidate_tokens, **candidate)
