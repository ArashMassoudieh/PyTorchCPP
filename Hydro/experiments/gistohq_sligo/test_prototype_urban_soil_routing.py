"""Numerical/structural acceptance only, no real data or fitted skill."""
import math
import random
import unittest
from prototype_urban_soil_routing import Parameters, State, step


class WaterLedgerTests(unittest.TestCase):
    def setUp(self):
        self.p = Parameters(.3, 50., 120., .5, 72.)

    def test_dry_empty(self):
        r = step(State(), self.p, 0., 10.)
        self.assertEqual(r.state, State())
        self.assertEqual(r.discharge_depth_mm, 0.)
        self.assertEqual(r.actual_et_depth_mm, 0.)

    def test_pure_impervious_pulse(self):
        p = Parameters(1., 50., 120., 1., 72.)
        r = step(State(), p, 10., 100.)
        self.assertAlmostEqual(r.discharge_depth_mm, 10.*(1-math.exp(-1)))
        self.assertEqual(r.state.soil_mm, 0.)
        self.assertEqual(r.actual_et_depth_mm, 0.)

    def test_full_soil_overflow_is_retained(self):
        r = step(State(50.), self.p, 20., 0.)
        self.assertAlmostEqual(r.state.fast_mm+r.discharge_depth_mm+r.state.slow_mm,
                               20.+50.-r.state.soil_mm)

    def test_long_random_ledger(self):
        rng = random.Random(42)
        state = State()
        rain_sum = et_sum = q_sum = 0.
        for _ in range(10000):
            rain = rng.expovariate(.2) if rng.random() < .15 else 0.
            r = step(state, self.p, rain, rng.random()*.2, .25)
            state = r.state
            self.assertTrue(0 <= state.soil_mm <= self.p.soil_capacity_mm)
            self.assertGreaterEqual(min(state.fast_mm, state.slow_mm), 0.)
            rain_sum += rain
            et_sum += r.actual_et_depth_mm
            q_sum += r.discharge_depth_mm
        self.assertAlmostEqual(rain_sum, et_sum+q_sum+state.total(), places=8)

    def test_future_causality(self):
        # Future rainfall appended to a sequence cannot change its saved prefix.
        def replay(rains):
            state = State(); outputs = []
            for rain in rains:
                r = step(state, self.p, rain, .1)
                state = r.state; outputs.append(r)
            return outputs
        self.assertEqual(replay([0., 2., 0.]), replay([0., 2., 0., 100.])[:3])

    def test_drought_drains_without_creating_water(self):
        state = State(50., 10., 20.)
        initial = state.total(); out = 0.
        for _ in range(2000):
            r = step(state, self.p, 0., .2)
            state = r.state; out += r.discharge_depth_mm+r.actual_et_depth_mm
        self.assertAlmostEqual(initial, state.total()+out, places=10)

    def test_invalid_inputs(self):
        for value in [float('nan'), float('inf'), -1.]:
            with self.assertRaises(ValueError): step(State(), self.p, value, 0.)
        with self.assertRaises(ValueError): step(State(51.), self.p, 0., 0.)
        with self.assertRaises(ValueError): step(State(), self.p, 0., 0., 0.)
        with self.assertRaises(ValueError): step(State(), Parameters(1.1, 50, 1, 1, 1), 0, 0)

    def test_tiny_and_large_time_ratios(self):
        for tau in [1e-300, 1e300]:
            p = Parameters(1., 50., 120., tau, tau)
            r = step(State(), p, 10., 0.)
            self.assertTrue(math.isfinite(r.discharge_depth_mm))
            self.assertAlmostEqual(r.state.total()+r.discharge_depth_mm, 10.)


if __name__ == '__main__':
    unittest.main()
