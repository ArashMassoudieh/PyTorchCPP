import unittest
from review_physical_train_components import analyze
class Bounds(unittest.TestCase):
 def data(self,lo,hi):return [dict(observed=float(y),dry_next=lo*y,held_next=hi*y,anchored_next=float(y),origin_q=float(y)) for y in [1,2,3,4]]
 def test_envelope_can_contain_truth_without_forecast_claim(self):
  d=analyze(self.data(.5,1.5));b=d['NONDEPLOYABLE_ORACLE_fixed_state_rain_envelope'];self.assertEqual(b['optimistic_nse_upper_bound'],1);self.assertIn('USES_TARGET',b['label']);self.assertNotIn('r_squared',b)
 def test_storage_floor_cannot_be_fixed_by_rain_shrink(self):
  b=analyze(self.data(2,3))['NONDEPLOYABLE_ORACLE_fixed_state_rain_envelope'];self.assertTrue(b['rain_only_cannot_reach_point70_on_this_TRAIN_support']);self.assertEqual(b['unavoidable_sse'],b['storage_excess_sse']);self.assertEqual(b['unreachable_peak_sse'],0)
 def test_bad_envelope_rejected(self):
  with self.assertRaises(AssertionError):analyze(self.data(2,1))
if __name__=='__main__':unittest.main()
