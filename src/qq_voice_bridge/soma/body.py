"""Segmented homeostasis. Rates are in hours and independent of scheduler ticks."""
from dataclasses import replace
from datetime import datetime, timedelta

from .clock import decay_toward, resolve_timezone
from .models import BodyState, number
from .policy import SomaPolicy
from .rhythm import RhythmEngine


class BodyEngine:
    def __init__(self, policy=SomaPolicy()):
        self.policy = policy
        self.rhythm = RhythmEngine(policy)

    def advance(self, state, elapsed_sec, *, activity=None, plan=None, persona_key=("", ""),
                past_bedtime=False):
        seconds = max(0, number(elapsed_sec))
        if not seconds:
            return state
        if activity is not None:
            return self._segment(state, seconds, activity, past_bedtime)
        tz = resolve_timezone(self.policy.timezone)
        finish = state.updated_at + seconds
        # Beyond a season the initial transients have decayed away.
        if seconds > 90*86400:
            state = BodyState(updated_at=finish-90*86400)
        while state.updated_at < finish:
            local = datetime.fromtimestamp(state.updated_at, tz)
            key = local.date().isoformat()
            if plan is None or plan.date_key != key:
                plan = self.rhythm.plan_for(*persona_key, key)
            current = self.rhythm.current_activity(local, plan)
            midnight = (local+timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            boundary = min(finish, midnight.timestamp(), state.updated_at+3600)
            minute = local.hour*60+local.minute
            for block in plan.activities:
                if block.start_minute <= minute < block.end_minute:
                    end = local.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(minutes=block.end_minute)
                    if end.timestamp() > state.updated_at:
                        boundary = min(boundary, end.timestamp())
                    break
            if datetime.fromtimestamp(boundary, tz).utcoffset() != local.utcoffset():
                # Split at the UTC offset change, even if the planned wall time never occurs.
                lo, hi = int(state.updated_at), int(boundary)
                while hi-lo > 1:
                    mid = (lo+hi)//2
                    if datetime.fromtimestamp(mid, tz).utcoffset() == local.utcoffset():
                        lo = mid
                    else:
                        hi = mid
                boundary = min(boundary, hi)
            state = self._segment(state, boundary-state.updated_at, current, False)
        return state

    def _segment(self, s, seconds, activity, late):
        sleeping = activity in ("睡眠", "午休")
        rest = sleeping or activity in ("准备睡觉", "娱乐", "休息")
        meal = activity in ("早餐", "午饭", "晚饭")
        hours = seconds/3600
        rate = self.policy.body_intensity/.7
        sensitivity = 1+s.sleep_debt/16
        debt = max(0., min(23.5, s.sleep_debt+hours*(-.42 if sleeping else 1 if late else .18)))

        def move(value, target, half, speed=1):
            return decay_toward(value, target, hours*rate*speed, half)

        fatigue = move(s.fatigue, 5 if sleeping else 94, 2 if sleeping else 13,
                       1 if sleeping else sensitivity)
        stress = move(s.stress, 10 if rest else 48, 1.5 if rest else 10)
        hunger = move(s.hunger, 10 if meal else 92, .14 if meal else 14 if sleeping else 4)
        thirst = move(s.thirst, 12 if meal or rest else 42, .25 if meal else 2 if sleeping else .9)
        comfort = move(s.comfort, 96-.32*fatigue-.38*stress-.10*hunger, .8)
        return BodyState(
            energy=move(s.energy, 96 if sleeping else 8, 2 if sleeping else 10),
            sleepiness=move(s.sleepiness, 4 if sleeping else 98, 1.7 if sleeping else 9,
                            1 if sleeping else sensitivity),
            sleep_debt=debt, fatigue=fatigue, hunger=hunger, thirst=thirst,
            stress=stress, comfort=comfort, social_energy=move(s.social_energy, 90 if rest else 74, 2),
            asleep=sleeping, updated_at=s.updated_at+seconds,
        )

    def interact(self, state, *, positive=False, group=False, recent_count=0):
        """Caller supplies the persona-wide count of recent accepted deliveries."""
        number(recent_count, 0, integer=True)
        if recent_count >= (2 if group else 5):
            return state
        cost = (.25 if group else .6)*self.policy.body_intensity
        return replace(state, social_energy=state.social_energy-min(cost, state.social_energy*.02),
                       stress=state.stress*(.99 if positive else 1),
                       comfort=state.comfort+(100-state.comfort)*(.01 if positive else 0))
