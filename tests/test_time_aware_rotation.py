import unittest
from prototypes.time_aware_rotation import estimate_at
CFG=dict(frame_ms=104,observation_window_frames=4,history_endpoints=5,minimum_observations=3,maximum_extrapolation_frames=1,rate_residual_floor_deg_s=.1,robust_iterations=5)
class TimeAwareTests(unittest.TestCase):
    def rows(self):return [dict(frame=i,valid=i>=4,yaw_rate_deg_s=.4+1.2*(i-2)*.104,method='essential',jackknife_span_deg=.04) for i in range(30)]
    def test_window_average_at_exact_target(self):
        r=estimate_at(self.rows(),20,16,CFG);self.assertAlmostEqual(r['yaw_rate_deg_s'],.4+1.2*16*.104,places=8)
    def test_future_ignored(self):
        rows=self.rows();a=estimate_at(rows,20,16,CFG);rows[20]['yaw_rate_deg_s']=999;self.assertEqual(a,estimate_at(rows,20,16,CFG));self.assertLessEqual(max(a['source_frames']),19)
    def test_missing_without_gt_or_zero_fill(self):
        rows=self.rows()
        for i in range(15,20):rows[i]['valid']=False
        self.assertFalse(estimate_at(rows,20,16,CFG)['valid'])
if __name__=='__main__':unittest.main()
