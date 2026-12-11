import sys,json,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from relative_yaw_acceptance import score,validate_plan
from mstd.relative_yaw import intervals
P=json.loads((ROOT/'configs/prototypes/relative_yaw_acceptance_v01.json').read_text())

class YawAcceptanceTests(unittest.TestCase):
    def rows(self,truth=.2,bias=0):return intervals([dict(frame=i,valid=i>=4,yaw_delta_deg=truth+bias,yaw_rate_deg_s=(truth+bias)/.416) for i in range(100)],window_frames=4,frame_ms=104)
    def check(self,rows,truth=.2,phase='rotation'):
        return score(rows,[None]*4+[truth]*96,dict(name='test',phase=phase),368.,P)
    def test_perfect_pass(self):self.assertTrue(self.check(self.rows())['passed'])
    def test_small_persistent_bias_fails_drift_not_mean(self):
        r=self.check(self.rows(bias=.01));self.assertTrue(r['checks']['whole_errors']);self.assertFalse(r['checks']['composition'])
    def test_missing_cannot_hide_in_other_block_phase(self):
        rows=self.rows();rows[38].update(valid=False,yaw_delta_deg=None,yaw_rate_deg_s=None);r=self.check(rows);self.assertTrue(r['checks']['coverage']);self.assertFalse(r['checks']['composition'])
    def test_zero_rotation_crossing_fails(self):self.assertFalse(self.check(self.rows(truth=0,bias=.13),truth=0,phase='static')['checks']['zero_rotation'])
    def test_spike_run_not_hidden_by_mean(self):
        rows=self.rows()
        for i in [40,41,42]:rows[i].update(yaw_delta_deg=.6,yaw_rate_deg_s=.6/.416)
        self.assertFalse(self.check(rows)['checks']['spikes'])
    def test_new_plan_and_complete_windows(self):
        cfg=json.loads((ROOT/'configs/airsim/airsimnh_road090_relative_yaw_acceptance_v01.json').read_text());validate_plan(cfg,dict(frames=100,frame_ms=104,speed_mps=30/3.6))

if __name__=='__main__':unittest.main()
