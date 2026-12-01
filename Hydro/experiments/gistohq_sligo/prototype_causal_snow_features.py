"""Unfitted daily process-feature prototype; not production inference.

Published rain/snow partition equation is interpreted in percent. DDF is fixed
at 4 mm/(degC day), not fitted. Missing data and unknown initial SWE stay unknown.
Neither this module nor its caller accepts discharge observations.
"""
from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Day:
    valid_start_hour: int
    rain_release_hour: int
    temperature_release_hour: int
    precipitation_mm: float | None
    mean_temperature_c: float | None


@dataclass(frozen=True)
class Features:
    valid_end_hour: int
    release_hour: int
    snow_fraction: float | None
    snowfall_mm: float | None
    rain_mm: float | None
    swe_mm: float | None
    melt_mm: float | None
    gs30_mm: float | None
    gs120_mm: float | None
    initial_state_basis: str


class SnowFeatures:
    def __init__(self, *, initial_swe_mm=None, initial_state_basis='unknown'):
        if initial_swe_mm is not None:
            if not math.isfinite(initial_swe_mm) or initial_swe_mm < 0:
                raise ValueError('Invalid initial SWE')
            if initial_state_basis == 'unknown' or not initial_state_basis.strip():
                raise ValueError('Explicit initialization basis required')
        elif initial_state_basis != 'unknown':
            raise ValueError('State basis requires explicit initial state')
        self.swe = initial_swe_mm
        self.basis = initial_state_basis
        self.previous = None
        self.last_release = None
        self.history = deque(maxlen=120)

    def advance(self, day, *, issue_hour):
        ids = (day.valid_start_hour, day.rain_release_hour,
               day.temperature_release_hour, issue_hour)
        if any(type(v) is not int for v in ids) or day.valid_start_hour < 0:
            raise ValueError('Invalid hour identity')
        end = day.valid_start_hour+24
        release = max(day.rain_release_hour, day.temperature_release_hour)
        if min(day.rain_release_hour, day.temperature_release_hour) < end or release > issue_hour:
            raise ValueError('Unreleased or incomplete co-valid weather')
        if self.previous is not None and day.valid_start_hour != self.previous+24:
            raise ValueError('Explicit daily missing records required; no gaps/reordering')
        if self.last_release is not None and release < self.last_release:
            raise ValueError('Release stream must be chronological')
        p, t = day.precipitation_mm, day.mean_temperature_c
        if p is not None and (not math.isfinite(p) or p < 0):
            raise ValueError('Invalid precipitation')
        if t is not None and not math.isfinite(t):
            raise ValueError('Invalid temperature')
        swe, basis = self.swe, self.basis
        history = deque(self.history, maxlen=120)
        if p is None or t is None:
            swe = None
            basis = 'unknown_after_missing_weather'
            history.append(None)
            snow_fraction = snow = rain = melt = None
        else:
            snow_fraction = min(1., max(0., -48.2292*(math.tanh(.7205*(t-1.1662))-1.0223)/100.))
            snow = p*snow_fraction
            rain = p-snow
            history.append(snow)
            melt = None
            if swe is not None:
                available = swe+snow
                if not math.isfinite(available):
                    raise ValueError('Snow storage overflow')
                melt = available if max(t,0.) >= available/4. else 4.*max(t,0.)
                updated = available-melt
                if abs(math.fsum((swe, snow, -melt, -updated))) > 1e-12*max(1.,available):
                    raise ArithmeticError('Snow ledger')
                swe = updated

        def gross(n):
            values = list(history)[-n:]
            if len(values) != n or any(v is None for v in values):
                return None
            return math.fsum(values)

        result = Features(end, release, snow_fraction, snow, rain, swe, melt,
                          gross(30), gross(120), basis)
        self.swe, self.basis, self.history = swe, basis, history
        self.previous = day.valid_start_hour
        self.last_release = release
        return result
