import unittest,math
from diagnose_reliability_reference import reliability_reference
class Gate(unittest.TestCase):
 def test_agreement_recovers_old_anchor(self):self.assertEqual(reliability_reference(2,2,3,1),(3,1))
 def test_disagreement_shrinks_physical_increment(self):
  ref,w=reliability_reference(1,9,11,1);self.assertAlmostEqual(w,.2);self.assertAlmostEqual(ref,1.4)
 def test_domain_and_clip(self):
  self.assertEqual(reliability_reference(0,1,0,1)[0],0)
  for q in [0,-1,float('nan')]:
   with self.assertRaises(ValueError):reliability_reference(1,2,3,q)
if __name__=='__main__':unittest.main()
