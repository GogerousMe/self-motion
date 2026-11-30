from pathlib import Path
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'tools')]
from run_steady_translation_scope import local_metrics,acceptance,sampleable_points

class SteadyScopeMetricsTests(unittest.TestCase):
    def test_subpixel_image_edge_respects_bilinear_center_domain(self):
        np.testing.assert_array_equal(sampleable_points(np.array([[0,0],[79,79],[79.8,40],[-.1,40]]),80,80),[True,True,False,False])
    def rows(self):
        a=np.zeros((4,12));a[:,4:6]=1;a[:,6]=[-.8,-.3,.3,.8];a[:,7]=np.sqrt(1-a[:,6]**2);a[:,8:10]=a[:,6:8];a[:,11]=2
        return a

    def test_missing_vectors_are_not_counted_as_good_direction(self):
        a=self.rows();good=local_metrics(a)
        self.assertEqual(good['coverage'],1);self.assertEqual(good['direction_mae_deg'],0)
        self.assertAlmostEqual(good['horizontal_slope'],1)
        a[:,4]=0;a[:,8:10]=0;a[:,10]=180;missing=local_metrics(a)
        self.assertEqual(missing['coverage'],0);self.assertEqual(missing['correct_and_emitted_fraction'],0);self.assertIsNone(missing['direction_mae_deg'])

    def test_horizontal_compression_is_visible(self):
        a=self.rows();a[:,8]=.1*a[:,6];a[:,9]=np.sqrt(1-a[:,8]**2)
        self.assertAlmostEqual(local_metrics(a)['horizontal_slope'],.1)
        self.assertEqual(local_metrics(a)['left_sign_accuracy'],1)

    def test_heading_error_does_not_hide_low_local_or_publication_coverage(self):
        criterion=dict(local_mae_deg=22.5,local_coverage=.95,heading_coverage=.95,heading_gap_to_full_radial_diagnostic_deg=1)
        local=local_metrics(self.rows());head=dict(valid_fraction=1,candidate_mae_deg=1.2,formal_mae_deg=1.2);ideal=dict(candidate_mae_deg=.3,formal_mae_deg=.3)
        self.assertTrue(acceptance(local,head,ideal,criterion)['combined_screen'])
        self.assertFalse(acceptance(local,{**head,'valid_fraction':.5},ideal,criterion)['combined_screen'])
        self.assertFalse(acceptance({**local,'coverage':.5},head,ideal,criterion)['combined_screen'])

if __name__=='__main__':unittest.main()
