import unittest
from verify_state_reference_pilot import integer,scores
class ScoreReviewTest(unittest.TestCase):
    def test_decimal_identity_does_not_round_fraction_to_integer(self):
        with self.assertRaises(ValueError):integer('17543.00000000000000000001')
    def test_perfect(self):
        r=scores({i:(float(i),float(i)) for i in range(1,5)},2.)
        self.assertEqual(r['nse'],1);self.assertEqual(r['r_squared'],1)
    def test_correlation_is_not_agreement(self):
        r=scores({i:(float(i),2.*i) for i in range(1,5)},2.)
        self.assertEqual(r['r_squared'],1);self.assertLess(r['nse'],0)
    def test_constant_prediction_is_not_a_correlation_success(self):
        r=scores({i:(float(i),2.) for i in range(1,5)},2.)
        self.assertIsNone(r['r_squared'])
if __name__=='__main__':unittest.main()
