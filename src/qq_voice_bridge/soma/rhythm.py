"""A day's bedtime belongs to the waking day, even when it falls after midnight."""
from datetime import date, datetime, time, timedelta

from .clock import make_seeded_rng, resolve_timezone
from .models import ActivityBlock, LifeEvent, RhythmPlan, number
from .policy import SomaPolicy


def _minute(value):
    return int(value[:2])*60 + int(value[3:])


def _activity(m, wake, bed, previous, nap, start, end, weekend):
    if m < previous:
        return "准备睡觉" if m >= previous-30 else "娱乐"
    if m < wake or m >= bed:
        return "睡眠"
    if m >= bed-30:
        return "准备睡觉"
    if nap and start <= m < end:
        return "午休"
    if m < wake+15:
        return "起床"
    if m < wake+50:
        return "早餐"
    if 720 <= m < 765:
        return "午饭"
    if 1080 <= m < 1130:
        return "晚饭"
    if 765 <= m < 840 or 960 <= m < 980:
        return "休息"
    if m >= 1130 or (weekend and m >= 840):
        return "娱乐"
    return "学习" if weekend or m < 720 else "工作"


def _relative_previous_sleep(minute):
    """Convert a stored minute-of-day bedtime into an offset from today's midnight."""
    if minute is None:
        return None
    if minute >= 720:
        return minute - 1440
    return minute


class RhythmEngine:
    def __init__(self, policy=SomaPolicy()):
        self.policy = policy

    def _times(self, account, persona, day, nonce=0):
        p = self.policy
        seed = make_seeded_rng(account, persona, day.isoformat(), nonce).getrandbits(63)
        rng = make_seeded_rng(seed)
        weekend = day.weekday() >= 5
        jitter = p.daily_jitter_minutes
        wake = _minute(p.weekend_wake if weekend else p.weekday_wake)
        bed = _minute(p.weekend_sleep if weekend else p.weekday_sleep)
        if bed <= wake:
            bed += 1440
        wake = max(0, min(1439, wake + rng.randint(-jitter, jitter)))
        bed = max(wake+1, min(wake+1440, bed + rng.randint(-jitter, jitter)))
        return seed, wake, bed

    def plan_for(self, account_id, persona_id, date_key, *, nonce=0, previous_sleep_minute=None):
        day = date.fromisoformat(date_key)
        p = self.policy
        weekend = day.weekday() >= 5
        seed, wake, bed = self._times(account_id, persona_id, day, nonce)
        if previous_sleep_minute is not None:
            inherited = number(previous_sleep_minute, 0, 1439, integer=True)
            previous = _relative_previous_sleep(inherited)
        else:
            previous = self._times(account_id, persona_id, day-timedelta(days=1))[2]-1440
        tomorrow = self._times(account_id, persona_id, day+timedelta(days=1))[1]
        start = _minute(p.nap_start)
        end = start+p.nap_duration_minutes
        points = sorted({0, 1440, wake, wake+15, wake+50, bed-30, bed, previous-30,
                         previous, start, end, 720, 765, 840, 960, 980, 1080, 1130})
        blocks = []
        for a, b in zip(points, points[1:]):
            if a < 0 or b > 1440:
                continue
            activity = _activity(a, wake, bed, previous, p.nap_enabled, start, end, weekend)
            if blocks and blocks[-1].activity == activity:
                a = blocks.pop().start_minute
            blocks.append(ActivityBlock(a, b, activity))
        return RhythmPlan(date_key, p.timezone, weekend, wake, bed % 1440, p.nap_enabled,
                          start, end % 1440, tuple(blocks), seed, previous % 1440, tomorrow,
                          number(nonce, 0, 2**63-1, integer=True))

    @staticmethod
    def current_activity(now_dt, plan):
        local = now_dt.astimezone(resolve_timezone(plan.timezone))
        m = local.hour*60 + local.minute
        for block in plan.activities:
            if block.start_minute <= m < block.end_minute:
                return block.activity
        bed = plan.sleep_minute
        if bed <= plan.wake_minute:
            bed += 1440
        previous = _relative_previous_sleep(plan.previous_sleep_minute)
        if previous is None:
            previous = bed-1440
        return _activity(m, plan.wake_minute, bed, previous, plan.nap_enabled,
                         plan.nap_start_minute, plan.nap_end_minute, plan.is_weekend)

    def next_transition(self, now_dt, plan, *, tomorrow=None):
        """Return (aware instant, activity). Compare instants in UTC across folds."""
        tz = resolve_timezone(plan.timezone)
        now = now_dt.timestamp()
        midnight = datetime.combine(now_dt.astimezone(tz).date(), time())
        current = self.current_activity(now_dt, plan)
        for offset, schedule in enumerate((plan, tomorrow)):
            day = midnight + timedelta(days=offset)
            if schedule is None:
                # Carry tonight's actual (possibly regenerated) bedtime across midnight.
                wake = plan.next_wake_minute if plan.next_wake_minute is not None else plan.wake_minute
                bed = plan.sleep_minute if plan.sleep_minute <= plan.wake_minute else 0
                for minute, activity in ((0, "娱乐"), (max(0, bed-30), "准备睡觉"),
                                         (bed, "睡眠"), (wake, "起床")):
                    if minute == 0 and activity == "娱乐" and bed <= 30:
                        continue
                    if activity == "准备睡觉" and not bed:
                        continue
                    if activity != current:
                        instant = (day + timedelta(minutes=minute)).replace(tzinfo=tz)
                        return datetime.fromtimestamp(instant.timestamp(), tz), activity
                continue
            points = {0, schedule.wake_minute, schedule.sleep_minute,
                      schedule.nap_start_minute, schedule.nap_end_minute}
            points.update(b.start_minute for b in schedule.activities)
            candidates = set()
            for m in points:
                wall = day + timedelta(minutes=m)
                early = wall.replace(tzinfo=tz).timestamp()
                late = wall.replace(tzinfo=tz, fold=1).timestamp()
                candidates.update((early, late))
                if early != late:
                    # A skipped or repeated wall minute can change state at the DST boundary.
                    lo, hi = sorted((int(early), int(late)))
                    old = datetime.fromtimestamp(lo, tz).utcoffset()
                    while hi-lo > 1:
                        mid = (lo+hi)//2
                        if datetime.fromtimestamp(mid, tz).utcoffset() == old:
                            lo = mid
                        else:
                            hi = mid
                    candidates.add(hi)
            for ts in sorted(candidates):
                if ts <= now:
                    continue
                instant = datetime.fromtimestamp(ts, tz)
                activity = self.current_activity(instant, schedule)
                if activity != current:
                    return instant, activity
        return datetime.fromtimestamp(now+86400, tz), current

    @staticmethod
    def life_event(timestamp, activity, event_type="simulated"):
        return LifeEvent(str(timestamp), timestamp, activity, event_type, f"日常安排为{activity}。")

    def sleep_hint(self):
        return "轻声简洁" if self.policy.sleep_simulation_mode == "natural" else "语气柔和"
