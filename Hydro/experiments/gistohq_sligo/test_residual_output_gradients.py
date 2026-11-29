import math
import unittest
from diagnose_residual_output_gradients import derivatives
class OutputGradientTest(unittest.TestCase):
    def test_finite_difference_including_clipped_branch(self):
        ref,obs,qref,scale,flow=.3,.4,.1,.6,.2
        required=math.log1p(obs/qref)-math.log1p(ref/qref)
        for delta in [-3.,-1.,0.,.5]:
            with self.subTest(delta=delta):
                value=derivatives(delta,required,ref,obs,qref,scale,flow);eps=1e-6
                plus=derivatives(delta+eps*scale,required,ref,obs,qref,scale,flow)
                minus=derivatives(delta-eps*scale,required,ref,obs,qref,scale,flow)
                self.assertAlmostEqual((sum(plus[:2])-sum(minus[:2]))/(2*eps),value[2]+value[3],places=7)
    def test_perfect_prediction(self):
        required=math.log1p(.4/.1)-math.log1p(.3/.1)
        result=derivatives(required,required,.3,.4,.1,.6,.2)
        self.assertAlmostEqual(sum(result[:2]),0.)
        self.assertAlmostEqual(result[2]+result[3],0.)
if __name__=='__main__':unittest.main()
