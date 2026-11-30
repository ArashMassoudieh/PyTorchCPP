"""Standalone as-of adapter for the unfitted urban soil/routing hypothesis.

Not a native engine adapter, calibrated model or accepted research input.
Historical rainfall depths update the ledger; dry-gap/held-rate forecast copies
never do. PET values are explicitly available demand estimates, not future ET.
"""
from dataclasses import dataclass
from prototype_urban_soil_routing import Parameters, State, nonnegative, step


def hour(value):
    if type(value) is not int or not 0 <= value < 77016:
        raise ValueError('Expected presealed integer hour')


@dataclass(frozen=True)
class ReleasedRain:
    valid_end_hour: int
    rain_release_hour: int
    rain_depth_mm: float
    pet_demand_estimate_mm: float
    pet_estimate_release_hour: int


@dataclass(frozen=True)
class RateSnapshot:
    valid_seconds: int
    release_seconds: int
    rate_mm_h: float


@dataclass(frozen=True)
class Forecast:
    origin_hour: int
    target_hour: int
    ledger_valid_end_hour: int
    unknown_rain_gap_hours: int
    origin_state: State
    next_discharge_depth_mm: float
    forecast_rain_assumption: str
    initial_state_basis: str


class AsOfSoilRouting:
    def __init__(self, parameters, *, initial_state, initial_state_basis):
        parameters.validate()
        if not initial_state_basis.strip():
            raise ValueError('Explicit model initialization basis required')
        if not isinstance(initial_state, State):
            raise ValueError('Explicit initial model state required')
        for v in (initial_state.soil_mm, initial_state.fast_mm, initial_state.slow_mm):
            nonnegative(v)
        if initial_state.soil_mm > parameters.soil_capacity_mm:
            raise ValueError('Soil exceeds capacity')
        self.parameters = parameters
        self.state = initial_state
        self.basis = initial_state_basis
        self.valid_end = None
        self.last_issue = None

    def commit(self, forcing, *, issue_hour):
        for value in (forcing.valid_end_hour, forcing.rain_release_hour,
                      forcing.pet_estimate_release_hour, issue_hour):
            hour(value)
        if forcing.valid_end_hour < 1:
            raise ValueError('Rain interval starts before epoch')
        if not forcing.valid_end_hour <= forcing.rain_release_hour <= issue_hour:
            raise ValueError('Rain must be completed and released')
        if forcing.pet_estimate_release_hour > issue_hour:
            raise ValueError('PET estimate unavailable')
        if self.last_issue is not None and issue_hour < self.last_issue:
            raise ValueError('Cannot revise issue chronology')
        if self.valid_end is not None and forcing.valid_end_hour != self.valid_end+1:
            raise ValueError('Missing/duplicate/reordered rain: explicit segment restart required')
        result = step(self.state, self.parameters, forcing.rain_depth_mm,
                      forcing.pet_demand_estimate_mm)
        self.state = result.state
        self.valid_end = forcing.valid_end_hour
        self.last_issue = issue_hour
        return result

    def forecast(self, *, origin_hour, pet_demand_estimate_mm,
                 pet_estimate_release_hour, snapshot=None):
        for value in (origin_hour, origin_hour+1, pet_estimate_release_hour):
            hour(value)
        nonnegative(pet_demand_estimate_mm)
        if self.valid_end is None or self.valid_end > origin_hour:
            raise ValueError('No released state at origin')
        if origin_hour < self.last_issue or pet_estimate_release_hour > origin_hour:
            raise ValueError('Forecast would use information released after origin')
        gap = origin_hour-self.valid_end
        if gap > 168:
            raise ValueError('Unbounded unknown forcing gap')
        rate = 0.
        assumption = 'unknown future rainfall assumed zero'
        if snapshot is not None:
            times = (snapshot.valid_seconds, snapshot.release_seconds)
            if any(type(v) is not int for v in times):
                raise ValueError('Invalid snapshot identity')
            if not 0 <= snapshot.valid_seconds <= snapshot.release_seconds <= origin_hour*3600:
                raise ValueError('Snapshot unavailable at issue')
            if origin_hour*3600-snapshot.valid_seconds > 3600:
                raise ValueError('Snapshot too stale for declared one-hour hold policy')
            rate = nonnegative(snapshot.rate_mm_h)
            assumption = 'instantaneous rate held constant over next hour, not observed hour depth'
        # Separate copies preserve the history even across repeated forecasts.
        projected = self.state
        for _ in range(gap):
            projected = step(projected, self.parameters, 0., pet_demand_estimate_mm).state
        predicted = step(projected, self.parameters, rate, pet_demand_estimate_mm)
        return Forecast(origin_hour, origin_hour+1, self.valid_end, gap,
                        projected, predicted.discharge_depth_mm, assumption, self.basis)
