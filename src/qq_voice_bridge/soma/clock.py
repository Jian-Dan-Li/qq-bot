"""Wall time is for storage. Monotonic time is for maintenance intervals."""
import hashlib
import json
import random
import time
from datetime import datetime, timedelta, timezone, tzinfo

from .._scheduler import resolve_timezone as scheduler_timezone
from .models import number


class _Eastern(tzinfo):
    """Modern US Eastern rules (2007 onward) for hosts without zoneinfo data."""
    standard = timedelta(hours=-5)
    hour = timedelta(hours=1)

    @staticmethod
    def bounds(year):
        def sunday(month, day):
            d = datetime(year, month, day, 2)
            return d + timedelta(days=(6-d.weekday()) % 7)
        return sunday(3, 8), sunday(11, 1)

    def dst(self, dt):
        if dt is None:
            return timedelta()
        start, end = self.bounds(dt.year)
        local = dt.replace(tzinfo=None)
        if start <= local < start + self.hour:
            return self.hour * dt.fold
        if end - self.hour <= local < end:
            return self.hour * (1-dt.fold)
        return self.hour if start <= local < end else timedelta()

    def utcoffset(self, dt):
        return self.standard + self.dst(dt)

    def tzname(self, dt):
        return "EDT" if self.dst(dt) else "EST"

    def fromutc(self, dt):
        local = dt.replace(tzinfo=None) + self.standard
        start, end = self.bounds(local.year)
        fold = end-self.hour <= local < end
        if start <= local < end-self.hour:
            local += self.hour
        return local.replace(tzinfo=self, fold=int(fold))


_EASTERN = _Eastern()


def resolve_timezone(name, *, strict=False):
    try:
        return scheduler_timezone(name)
    except (ValueError, OSError):
        if name == "America/New_York":
            return _EASTERN
        if strict:
            raise ValueError("Invalid or unavailable timezone") from None
        return timezone.utc


def make_seeded_rng(*parts):
    data = json.dumps(parts, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return random.Random(int.from_bytes(hashlib.sha256(data).digest(), "big"))


def decay_toward(previous, baseline, elapsed_sec, half_life_sec):
    number(previous)
    number(baseline)
    number(half_life_sec, 1e-12)
    return baseline + (previous-baseline) * 2 ** (-max(0, number(elapsed_sec))/half_life_sec)


class SomaClock:
    def __init__(self, now=time.time, monotonic=time.monotonic):
        self._now = now
        self._monotonic = monotonic

    def now(self):
        return float(number(self._now()))

    def monotonic(self):
        return float(number(self._monotonic()))

    @staticmethod
    def elapsed(previous, now, *, maximum=366*86400):
        return min(number(maximum, 0), max(0, number(now)-number(previous)))
