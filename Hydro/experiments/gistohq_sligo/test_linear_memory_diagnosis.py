import unittest
import numpy as np
from diagnose_one_year_linear_memory import features,fit,predict
class Checks(unittest.TestCase):
 def test_future_does_not_enter_features(self):
  q={2:1.,3:2.,4:5.};rain={2:.5,3:.7,4:8.};before=features(3,q,rain,'ar2_rain_trend');q[4]=1e99;rain[4]=1e99;self.assertEqual(before,features(3,q,rain,'ar2_rain_trend'))
 def test_recovers_linear_law(self):
  x=np.array([[i,i*i] for i in range(1,10)],float);y=2+3*x[:,0]+.4*x[:,1];m=fit(x,y);np.testing.assert_allclose(predict(m,x),y,rtol=1e-12)
 def test_rank_failure_rejected(self):
  with self.assertRaises(ValueError):fit([[1,1],[2,2],[3,3]],[1,2,3])
if __name__=='__main__':unittest.main()
