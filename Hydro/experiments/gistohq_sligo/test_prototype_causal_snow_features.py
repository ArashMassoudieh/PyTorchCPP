import math
import unittest
from prototype_causal_snow_features import Day, SnowFeatures


def day(i, p=10., t=-5.):
    return Day(i*24, (i+1)*24+1, (i+1)*24+24, p, t)


class SnowContractTests(unittest.TestCase):
    def test_reject_unreleased_temperature(self):
        s = SnowFeatures()
        with self.assertRaises(ValueError): s.advance(day(0), issue_hour=25)
        self.assertIsNone(s.previous)

    def test_unknown_initial_state_is_not_zero(self):
        z = SnowFeatures().advance(day(0), issue_hour=48)
        self.assertIsNone(z.swe_mm)
        self.assertIsNone(z.melt_mm)
        self.assertGreater(z.snowfall_mm, 0)

    def test_zero_requires_explicit_assumption(self):
        with self.assertRaises(ValueError): SnowFeatures(initial_swe_mm=0.)

    def test_snow_mass_balance(self):
        s = SnowFeatures(initial_swe_mm=0., initial_state_basis='synthetic_known_empty')
        prior = total_snow = total_melt = 0.
        for i in range(365):
            z = s.advance(day(i,t=-5 if i%10<5 else 8), issue_hour=(i+2)*24)
            self.assertAlmostEqual(z.rain_mm+z.snowfall_mm, 10.)
            self.assertAlmostEqual(prior+z.snowfall_mm, z.swe_mm+z.melt_mm)
            total_snow += z.snowfall_mm; total_melt += z.melt_mm
            prior = z.swe_mm
        self.assertAlmostEqual(total_snow, total_melt+prior)

    def test_rolling_history_and_missingness(self):
        s = SnowFeatures()
        for i in range(120):
            z = s.advance(day(i), issue_hour=(i+2)*24)
            if i<29: self.assertIsNone(z.gs30_mm)
        self.assertAlmostEqual(z.gs120_mm, 120*z.snowfall_mm)
        self.assertAlmostEqual(z.gs30_mm, 30*z.snowfall_mm)
        s.advance(day(120,p=None), issue_hour=122*24)
        for i in range(121,151):
            z = s.advance(day(i), issue_hour=(i+2)*24)
        self.assertIsNotNone(z.gs30_mm)
        self.assertIsNone(z.gs120_mm)
        self.assertIsNone(z.swe_mm)

    def test_gap_rejected_without_mutating_state(self):
        s = SnowFeatures(); s.advance(day(0),issue_hour=48)
        with self.assertRaises(ValueError): s.advance(day(2),issue_hour=96)
        self.assertEqual(s.previous,0)

    def test_future_causality(self):
        def run(future):
            s = SnowFeatures(); outputs=[]
            for i in range(31):
                outputs.append(s.advance(day(i,p=future if i==30 else 10.),issue_hour=(i+2)*24))
            return outputs
        self.assertEqual(run(0.)[:30],run(1000.)[:30])

    def test_finite_and_domain_guards(self):
        for value in [float('nan'),float('inf'),-1.]:
            with self.assertRaises(ValueError): SnowFeatures().advance(day(0,p=value),issue_hour=48)
        for temp in [-1e300,1e300]:
            z=SnowFeatures().advance(day(0,t=temp),issue_hour=48)
            self.assertTrue(math.isfinite(z.snow_fraction))
            self.assertTrue(0<=z.snow_fraction<=1)


if __name__ == '__main__': unittest.main()
