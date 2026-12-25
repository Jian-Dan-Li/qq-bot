"""Base mood evolves without conversation content. Local offsets are projected on read."""
from dataclasses import replace

from .clock import decay_toward
from .heart import CARING, POSITIVE
from .models import MindState, number
from .policy import SomaPolicy


def _bound(x, low=0):
    return max(low, min(100, x))


class MindEngine:
    def __init__(self, policy=SomaPolicy()):
        self.policy = policy

    @staticmethod
    def derive(s, *, tired=0):
        v, a = s.valence, s.arousal
        scores = {
            "兴奋": min(v, a-35), "开心": min(v, 100-abs(a-52)*2) if a >= 35 else 0,
            "满足": min(v, 55-a), "生气": min(-v, a-30) if s.security >= 40 else 0,
            "委屈": min(-v, 65-s.security), "低落": min(-v, 75-a),
            "焦虑": min(a-30, 85-s.security), "无聊": min(45-a, 50-s.curiosity),
            "疲倦": tired-45, "平静": 12,
        }
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        return replace(s, primary_emotion=first, secondary_emotion=second if scores[second] > 12 else "",
                       intensity=min(1, max(0, scores[first]-12)/48) if first != "平静" else 0)

    def advance(self, state, body, elapsed_sec, *, activity=""):
        dt = max(0, number(elapsed_sec))*self.policy.emotion_recovery_speed
        night = body.asleep or activity in ("睡眠", "午休", "准备睡觉")
        tired = (body.fatigue+body.sleepiness)/2
        targets = MindState(
            valence=(body.comfort-75)*.35-(body.stress-20)*.3,
            arousal=_bound(43+.25*body.stress-.3*tired-(20 if night else 0)),
            stability=80-.25*body.stress, curiosity=60-.25*tired,
            security=75-.25*body.stress, social_need=25+.25*body.social_energy,
            expression_need=_bound(30+.25*body.social_energy-.2*tired-(15 if night else 0)))
        changes = {}
        for key in ("valence", "arousal", "stability", "curiosity", "security",
                    "social_need", "expression_need"):
            speed = self.policy.social_need_speed if key == "social_need" else 1
            changes[key] = decay_toward(getattr(state, key), getattr(targets, key), dt*speed, 5400)
        return self.derive(replace(state, **changes, updated_at=state.updated_at+max(0, elapsed_sec)),
                           tired=max(tired, 80 if night else 0))

    def decay_local(self, mood, now):
        dt = max(0, number(now)-mood.updated_at)*self.policy.emotion_recovery_speed
        changes = {k: decay_toward(getattr(mood, k), 0, dt, 1800)
                   for k in ("valence_offset", "arousal_offset", "tension_offset", "activity_density")}
        return replace(mood, **changes, updated_at=max(mood.updated_at, now))

    def react(self, mood, category, intent, now):
        return self.react_with_delta(mood, category, intent, now)[0]

    def react_with_delta(self, mood, category, intent, now):
        """Return the new mood and the exact numeric offset delta caused by this input."""
        m = self.decay_local(mood, now)
        strength = self.policy.emotion_sensitivity
        if intent in CARING:
            v, a, t = 2, -4, -12
        elif category in POSITIVE:
            v, a, t = 22, 8, -3
        elif category in ("negative_feedback", "rejection"):
            v, a, t = -8, 6, 8
        elif category == "apology":
            v, a, t = 5, -3, -9
        else:
            v, a, t = 0, 0, 0
        def shift(old, change):
            return max(-45, min(45, old+strength*change/(1+m.activity_density)))
        valence = shift(m.valence_offset, v)
        arousal = shift(m.arousal_offset, a)
        tension = shift(m.tension_offset, t)
        updated = replace(m, valence_offset=valence,
                          arousal_offset=arousal, tension_offset=tension,
                          activity_density=min(20, m.activity_density+1), last_message_at=m.updated_at)
        return updated, (valence - m.valence_offset, arousal - m.arousal_offset, tension - m.tension_offset)

    def project(self, base, mood, body):
        return self.derive(replace(base, valence=_bound(base.valence+mood.valence_offset, -100),
                                   arousal=_bound(base.arousal+mood.arousal_offset),
                                   security=_bound(base.security-mood.tension_offset)),
                           tired=80 if body.asleep else (body.fatigue+body.sleepiness)/2)
