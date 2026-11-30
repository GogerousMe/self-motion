import json,unittest
from pathlib import Path
import numpy as np
from prototypes.rotation_constrained_mt_v02 import filtered_observation,compensate,rotational_displacement
ROOT=Path(__file__).resolve().parents[1]

class RotationHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.cfg=json.loads((ROOT/'configs/prototypes/rotation_constrained_mt_v02.json').read_text())
    def rows(self,values):return [dict(frame=i,valid=v is not None,yaw_rate_deg_s=v,method='essential',duration_s=.416,jackknife_span_deg=.1) for i,v in enumerate(values)]
    def test_no_future_and_short_gap_not_gt_fill(self):
        rows=self.rows([1,1,1,None,None,99]);r=filtered_observation(rows,4,self.cfg);self.assertEqual(r['yaw_rate_deg_s'],1);self.assertEqual(r['source_frames'],[0,1,2]);self.assertEqual(r['source_observation_gap'],2)
        rows=self.rows([1,1,1,None,None,None]);self.assertFalse(filtered_observation(rows,5,self.cfg)['valid'])
    def test_single_outlier_does_not_replace_history(self):
        r=filtered_observation(self.rows([-1,-1,None,-3.5,-1]),4,self.cfg);self.assertEqual(r['yaw_rate_deg_s'],-1)
    def test_step_delay_explicit_not_relabelled_instantaneous(self):
        rows=self.rows([0,0,0,0,0,1,1,1,1]);first=next(i for i in range(4,9) if filtered_observation(rows,i,self.cfg)['yaw_rate_deg_s']>.5);self.assertEqual(first,7)
    def test_rotation_model_prevents_noisy_scale_manufacturing_translation(self):
        k=dict(fx_px=45.,fy_px=45.,cx_px=39.5,cy_px=23.5);rot=rotational_displacement(80,48,k,1.,104);flow=rot*1.3;v=rot/np.linalg.norm(rot,axis=0)*.3
        out,d=compensate(v,np.ones((48,80)),flow,np.ones((48,80),bool),k,dict(valid=True,yaw_rate_deg_s=1.,method='rotation_only'),self.cfg)
        self.assertTrue(d['rotation_dominant']);self.assertFalse(d['applied']);np.testing.assert_array_equal(out,v)

if __name__=='__main__':unittest.main()
