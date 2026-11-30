import unittest
from prototype_asof_soil_routing import AsOfSoilRouting, ReleasedRain, RateSnapshot
from prototype_urban_soil_routing import Parameters, State, step


class AsOfContractTests(unittest.TestCase):
    def make(self):
        return AsOfSoilRouting(Parameters(.3,50,120,.5,72),
            initial_state=State(), initial_state_basis='synthetic empty model initialization')

    def test_future_rain_rejected(self):
        s=self.make()
        with self.assertRaises(ValueError):s.commit(ReleasedRain(1,3,10,.1,1),issue_hour=2)
        self.assertIsNone(s.valid_end)
        self.assertEqual(s.state,State())

    def test_future_pet_rejected(self):
        with self.assertRaises(ValueError):self.make().commit(ReleasedRain(1,2,10,.1,3),issue_hour=2)

    def test_dry_gap_matches_scalar_replay(self):
        s=self.make();s.commit(ReleasedRain(1,2,10,.1,1),issue_hour=2)
        expected=step(s.state,s.parameters,0.,.1)
        f=s.forecast(origin_hour=2,pet_demand_estimate_mm=.1,pet_estimate_release_hour=1)
        self.assertEqual(f.origin_state,expected.state)
        self.assertEqual(f.next_discharge_depth_mm,step(expected.state,s.parameters,0.,.1).discharge_depth_mm)
        self.assertEqual(f.unknown_rain_gap_hours,1)

    def test_held_rate_copy_never_committed(self):
        s=self.make();s.commit(ReleasedRain(1,2,10,.1,1),issue_hour=2)
        saved=s.state
        f=s.forecast(origin_hour=2,pet_demand_estimate_mm=.1,pet_estimate_release_hour=1,
            snapshot=RateSnapshot(2*3600-600,2*3600-500,20.))
        self.assertEqual(s.state,saved)
        self.assertGreater(f.next_discharge_depth_mm,0.)
        s.commit(ReleasedRain(2,3,0.,.1,1),issue_hour=3)
        self.assertEqual(s.state,step(saved,s.parameters,0.,.1).state)

    def test_late_commit_cannot_be_used_in_past(self):
        s=self.make();s.commit(ReleasedRain(1,5,10,.1,1),issue_hour=5)
        with self.assertRaises(ValueError):s.forecast(origin_hour=2,pet_demand_estimate_mm=.1,pet_estimate_release_hour=1)

    def test_missing_and_duplicate_explicit(self):
        s=self.make();s.commit(ReleasedRain(1,2,10,.1,1),issue_hour=2)
        for valid in [1,3]:
            with self.assertRaises(ValueError):s.commit(ReleasedRain(valid,4,0,.1,1),issue_hour=4)
        self.assertEqual(s.valid_end,1)

    def test_snapshot_negative_late_and_stale(self):
        s=self.make();s.commit(ReleasedRain(1,2,10,.1,1),issue_hour=2)
        for snap in [RateSnapshot(7000,7300,1),RateSnapshot(0,0,1),RateSnapshot(7000,7100,-1)]:
            with self.assertRaises(ValueError):s.forecast(origin_hour=2,pet_demand_estimate_mm=.1,pet_estimate_release_hour=1,snapshot=snap)

    def test_repeated_forecasts_and_future_causality(self):
        a=self.make();b=self.make()
        for s in [a,b]:s.commit(ReleasedRain(1,2,10,.1,1),issue_hour=2)
        past=a.forecast(origin_hour=2,pet_demand_estimate_mm=.1,pet_estimate_release_hour=1)
        self.assertEqual(past,b.forecast(origin_hour=2,pet_demand_estimate_mm=.1,pet_estimate_release_hour=1))
        self.assertEqual(past,a.forecast(origin_hour=2,pet_demand_estimate_mm=.1,pet_estimate_release_hour=1))
        a.commit(ReleasedRain(2,3,1000,.1,1),issue_hour=3)
        b.commit(ReleasedRain(2,3,0,.1,1),issue_hour=3)
        self.assertEqual(past.origin_hour,2)
        self.assertNotEqual(a.state,b.state)

    def test_domain_seal_and_no_implicit_initializer(self):
        with self.assertRaises(ValueError):self.make().commit(ReleasedRain(77016,77016,1,0,0),issue_hour=77016)
        with self.assertRaises(ValueError):self.make().commit(ReleasedRain(1.,2,1,0,0),issue_hour=2)
        with self.assertRaises(TypeError):AsOfSoilRouting(Parameters(.3,50,120,.5,72))


if __name__=='__main__':unittest.main()
