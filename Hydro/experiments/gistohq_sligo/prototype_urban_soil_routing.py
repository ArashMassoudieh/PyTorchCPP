#!/usr/bin/env python3
"""Unfitted reference prototype, not a production adapter or forecast skill claim.

Inputs are rainfall/PET DEPTHS (mm) over dt hours, never instantaneous rates
silently treated as accumulated rainfall. Caller must establish availability.
Five static parameters; three stores; no observations or target inputs.
"""
from dataclasses import dataclass
import math


def nonnegative(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError('Expected finite nonnegative value')
    return value


@dataclass(frozen=True)
class Parameters:
    impervious_fraction: float
    soil_capacity_mm: float
    percolation_tau_hours: float
    fast_tau_hours: float
    slow_tau_hours: float

    def validate(self):
        if not math.isfinite(self.impervious_fraction) or not 0 <= self.impervious_fraction <= 1:
            raise ValueError('Invalid impervious fraction')
        for x in (self.soil_capacity_mm, self.percolation_tau_hours,
                  self.fast_tau_hours, self.slow_tau_hours):
            if not math.isfinite(x) or x <= 0:
                raise ValueError('Capacity and time constants must be positive and finite')


@dataclass(frozen=True)
class State:
    soil_mm: float = 0.
    fast_mm: float = 0.
    slow_mm: float = 0.

    def total(self):
        return math.fsum((self.soil_mm, self.fast_mm, self.slow_mm))


@dataclass(frozen=True)
class Result:
    state: State
    discharge_depth_mm: float
    actual_et_depth_mm: float
    ledger_residual_mm: float


def fraction(dt, tau):
    # Stable at dt/tau close to zero; infinite positive ratio is a valid limit.
    return -math.expm1(-dt/tau)


def step(state, parameters, rain_depth_mm, pet_depth_mm, dt_hours=1.):
    """Specified operator split: infiltrate, ET, percolate, route pulse inflows.

    This is a parsimonious hypothesis, not HBV/SWMM or a calibrated basin model.
    Routing assumes inputs enter at the start of the timestep. It must not be
    described as exact integration for uniformly distributed rainfall.
    """
    parameters.validate()
    if not math.isfinite(dt_hours) or dt_hours <= 0:
        raise ValueError('dt must be positive and finite')
    for x in (state.soil_mm, state.fast_mm, state.slow_mm, rain_depth_mm, pet_depth_mm):
        nonnegative(x)
    if state.soil_mm > parameters.soil_capacity_mm:
        raise ValueError('Soil state exceeds capacity')
    before = nonnegative(state.total())
    total_water = nonnegative(before+rain_depth_mm)
    direct = parameters.impervious_fraction*rain_depth_mm
    pervious = rain_depth_mm-direct
    infiltrated = min(pervious, parameters.soil_capacity_mm-state.soil_mm)
    excess = pervious-infiltrated
    soil = state.soil_mm+infiltrated
    # PET basin-depth demand is applied to pervious area only.
    actual_et = min(soil, (1-parameters.impervious_fraction)*pet_depth_mm)
    soil -= actual_et
    percolated = soil*fraction(dt_hours, parameters.percolation_tau_hours)
    soil -= percolated
    fast = nonnegative(math.fsum((state.fast_mm, direct, excess)))
    slow = nonnegative(state.slow_mm+percolated)
    fast_out = fast*fraction(dt_hours, parameters.fast_tau_hours)
    slow_out = slow*fraction(dt_hours, parameters.slow_tau_hours)
    updated = State(soil, fast-fast_out, slow-slow_out)
    discharge = nonnegative(fast_out+slow_out)
    residual = math.fsum((before, rain_depth_mm, -actual_et, -discharge, -updated.total()))
    if not math.isfinite(residual) or abs(residual) > 2e-12*max(1., total_water):
        raise ArithmeticError('Water ledger failed')
    return Result(updated, discharge, actual_et, residual)
