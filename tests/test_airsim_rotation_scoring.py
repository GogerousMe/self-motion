import unittest
from run_airsim_rotation_baseline import score

class RotationScoreTests(unittest.TestCase):
    def fixture(self):
        truth=[dict(frame=i,expected_heading_deg=i*.104) for i in range(30)]
        rows=[dict(frame=i,candidate_alpha_x_deg=max(0,i-4)*.104,alpha_x_deg=max(0,i-4)*.104,bearing_valid=True) for i in range(30)]
        return rows,truth
    def test_fixed_center_and_current_time_both_reported(self):
        rows,truth=self.fixture();m=score(rows,truth,'translation_rotation')
        self.assertAlmostEqual(m['center_candidate_mae_deg'],0)
        self.assertAlmostEqual(m['current_candidate_mae_deg'],.416)
        self.assertEqual(m['valid_frames'],10)
    def test_no_translation_has_no_heading_error(self):
        rows,truth=self.fixture()
        for t in truth:t['expected_heading_deg']=None
        for phase in ['static','rotation']:
            m=score(rows,truth,phase);self.assertFalse(m['translation_heading_defined']);self.assertIsNone(m['center_candidate_mae_deg'])
            self.assertEqual(m['false_publications_stable'],10);self.assertEqual(m['false_publications_all'],30)
    def test_rejecting_bad_candidate_does_not_hide_error(self):
        rows,truth=self.fixture();rows[25].update(bearing_valid=False,alpha_x_deg=None,candidate_alpha_x_deg=99)
        m=score(rows,truth,'translation_rotation')
        self.assertEqual(m['valid_frames'],9);self.assertGreater(m['center_candidate_mae_deg'],9)
        self.assertAlmostEqual(m['center_formal_mae_deg'],0)
    def test_bad_alignment_and_pure_rotation_numeric_truth_rejected(self):
        rows,truth=self.fixture()
        with self.assertRaises(ValueError):score(rows,truth,'rotation')
        truth[1]['frame']=99
        with self.assertRaises(ValueError):score(rows,truth,'translation_rotation')

if __name__=='__main__':unittest.main()
