import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('coverage_tool',ROOT/'tools/screen_heading_coverage.py')
coverage=importlib.util.module_from_spec(spec);spec.loader.exec_module(coverage)


class CoverageTests(unittest.TestCase):
    def test_bins_keep_boundaries_and_out_of_range_explicit(self):
        angles=np.array([-21,-20,-17.5,-2.5,0,2.5,17.5,20,21,np.nan])
        np.testing.assert_array_equal(coverage.angle_bins(angles),[-1,0,1,4,4,5,8,8,-1,-1])

    def test_known_signed_translation_keeps_direction_and_disjoint_support(self):
        t=np.arange(200)*.1;r=np.tile(np.eye(3),(len(t),1,1))
        for direction in (-10,0,10):
            p=t[:,None]*np.array([np.sin(np.radians(direction)),0,np.cos(np.radians(direction))])*2
            summary,rows,_=coverage.screen_sequence(t,r,p,np.ones(len(t),bool),1.)
            self.assertTrue(rows)
            self.assertTrue(all(row['direction_center_deg']==direction for row in rows))
            self.assertTrue(all(row['rotation_profile']=='low_rotation' for row in rows))
            chosen=coverage.select_disjoint(rows,3)
            for i,a in enumerate(chosen):
                self.assertGreaterEqual(a['evaluation_start_frame']-a['start_frame'],20)
                for b in chosen[i+1:]: self.assertFalse(coverage.interval_overlap(a,b))

    def test_stationary_and_reverse_are_excluded_from_direction_trials(self):
        t=np.arange(120)*.1;r=np.tile(np.eye(3),(len(t),1,1))
        for p in (np.zeros((len(t),3)),np.stack((t*0,t*0,-t*2),axis=1)):
            _,rows,_=coverage.screen_sequence(t,r,p,np.ones(len(t),bool),1.)
            self.assertFalse(rows)

    def test_formal_long_window_is_selected_before_overlapping_short_diagnostic(self):
        common=dict(rotation_profile='low_rotation',direction_center_deg=0,reference_disagreement_p95_deg=0,
                    start_frame=0,support_start_time_s=0,support_end_time_s=10)
        long=dict(common,nominal_evaluation_s=6,evaluation_duration_s=6,rotation_step_p95_deg_s=.5)
        short=dict(common,nominal_evaluation_s=2,evaluation_duration_s=2,rotation_step_p95_deg_s=.1)
        selected=coverage.select_disjoint([short,long],3)
        self.assertEqual(selected,[long])

    def test_interpolation_handles_quaternion_sign_and_flags_ambiguous_times(self):
        poses=np.array([[0,0,0,0,0,0,0,1],[.02,.02,0,0,0,0,0,-1],[.04,.04,0,0,0,0,0,1]],float)
        r,p,valid,meta=coverage.interpolate_poses(poses,np.array([.01,.03]))
        np.testing.assert_allclose(p[:,0],[.01,.03])
        np.testing.assert_allclose(r,np.tile(np.eye(3),(2,1,1)))
        self.assertTrue(valid.all())
        duplicate=np.vstack((poses,poses[1]))
        _,_,valid,meta=coverage.interpolate_poses(duplicate,np.array([.01,.03]))
        self.assertEqual(meta['duplicate_timestamp_count'],1)
        self.assertFalse(valid.any())


if __name__=='__main__':unittest.main()
