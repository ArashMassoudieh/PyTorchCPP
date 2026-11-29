import unittest,tempfile
from pathlib import Path
from diagnose_one_year_checkpoint_mechanisms import rows,score,analyze
class Checks(unittest.TestCase):
    def test_exact_fit_and_scale_bias(self):
        d=[{'x':i,'observed':float(i),'predicted':float(i),'reference':2.*i,'origin_q':float(i),'rain':0.} for i in range(1,11)]
        a=analyze(d);self.assertEqual(a['checkpoint']['nse'],1);self.assertEqual(a['checkpoint']['r_squared'],1);self.assertLess(a['reference']['nse'],0);self.assertEqual(a['reference']['r_squared'],1)
    def test_partition_identity(self):
        d=[{'x':i,'observed':float(i),'predicted':0.,'reference':0.,'origin_q':float(i-1),'rain':float(i%2)} for i in range(1,11)]
        a=analyze(d);self.assertAlmostEqual(sum(a['partitions'][k]['sse_fraction'] for k in ['high_flow','remaining']),1)
    def test_reject_identity_before_scope(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.csv';p.write_text('target_x,observed,reference,predicted,origin_q,preissue_rate\n77016,nan,0,0,0,0\n')
            with self.assertRaisesRegex(ValueError,'Non-TRAIN'):rows(p,6551)
if __name__=='__main__':unittest.main()
