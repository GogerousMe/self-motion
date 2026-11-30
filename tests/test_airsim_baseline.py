import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from run_airsim_baseline import score
class AirSimScoringTests(unittest.TestCase):
    def test_invalid_formal_not_zero_and_constant_baseline(self):
        rows=[dict(frame=i,bearing_valid=i!=2,candidate_alpha_x_deg=6.,alpha_x_deg=6. if i!=2 else None) for i in range(4)]
        truth=[dict(frame=i,expected_heading_deg=7.) for i in range(4)];m=score(rows,truth,False,1)
        self.assertEqual(m['frames'],3);self.assertEqual(m['valid_frames'],2);self.assertEqual(m['candidate_mae_deg'],1);self.assertEqual(m['formal_mae_deg'],1);self.assertEqual(m['constant_zero_mae_deg'],7)
    def test_static_all_frame_false_alarm_and_null_truth(self):
        rows=[dict(frame=i,bearing_valid=i==0) for i in range(4)];truth=[dict(frame=i,expected_heading_deg=None) for i in range(4)];m=score(rows,truth,True,1)
        self.assertEqual(m['static_false_publications'],0);self.assertEqual(m['static_false_publications_all'],1);self.assertIsNone(m['candidate_mae_deg'])
        truth[0]['expected_heading_deg']=0
        with self.assertRaises(ValueError):score(rows,truth,True,1)
    def test_mismatched_frame_is_error(self):
        with self.assertRaises(ValueError):score([dict(frame=1)],[dict(frame=0)],False,0)
if __name__=='__main__':unittest.main()
