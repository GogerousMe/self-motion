import json,unittest
from pathlib import Path
import numpy as np
from prototypes.rotation_constrained_mt import rotational_displacement,compensate
ROOT=Path(__file__).resolve().parents[1]

class CompensationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.cfg=json.loads((ROOT/'configs/prototypes/rotation_constrained_mt_v01.json').read_text());cls.k=dict(fx_px=45.,fy_px=45.,cx_px=39.5,cy_px=23.5)
    def test_rotation_sign_and_pixel_units(self):
        r=rotational_displacement(80,48,self.k,1.,104);self.assertLess(r[0,24,40],0)
        self.assertAlmostEqual(r[0,24,40],-45*np.deg2rad(.104),places=3)
    def test_known_observed_scale_restores_translation_direction(self):
        y,x=np.indices((48,80));trans=np.stack((x-35,y-23.5))*.2;rot=rotational_displacement(80,48,self.k,1.,104);flow=trans+rot;amplitude=np.full((48,80),.3);v=flow/np.linalg.norm(flow,axis=0)*amplitude
        corrected,diag=compensate(v,np.ones((48,80)),flow,np.ones((48,80),bool),self.k,dict(valid=True,yaw_rate_deg_s=1.,duration_s=.416,jackknife_span_deg=.01),self.cfg)
        self.assertTrue(diag['applied']);np.testing.assert_allclose(corrected,trans/np.linalg.norm(trans,axis=0)*amplitude,atol=1e-6)
    def test_missing_rotation_is_not_zero_filled(self):
        v=np.ones((2,48,80),'f4')*.2;out,d=compensate(v,np.ones((48,80)),v,np.ones((48,80),bool),self.k,dict(valid=False),self.cfg)
        np.testing.assert_array_equal(v,out);self.assertEqual(d['reason'],'missing_rotation_observation')
    def test_pure_rotation_does_not_manufacture_translation(self):
        flow=rotational_displacement(80,48,self.k,-1.,104);v=flow/np.linalg.norm(flow,axis=0)*.3;out,d=compensate(v,np.ones((48,80)),flow,np.ones((48,80),bool),self.k,dict(valid=True,yaw_rate_deg_s=-1.),self.cfg)
        self.assertTrue(d['rotation_dominant']);np.testing.assert_array_equal(out,v)

if __name__=='__main__':unittest.main()
