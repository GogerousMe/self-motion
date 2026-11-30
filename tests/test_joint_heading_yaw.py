import json,unittest
from pathlib import Path
import numpy as np
from prototypes.joint_heading_yaw import JointHeadingYaw,depth_profiles
ROOT=Path(__file__).resolve().parents[1]

class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=json.loads((ROOT/'configs/prototypes/joint_heading_yaw_v01.json').read_text());cls.k=dict(fx_px=40.,fy_px=40.,cx_px=31.5,cy_px=15.5);cls.model=JointHeadingYaw(64,32,cls.k,cls.cfg)
    def field(self,heading,ratio,profile='uniform'):
        yy,xx=np.indices((32,64));x=(xx-31.5)/40;y=(yy-15.5)/40;rho=depth_profiles([profile],x.ravel(),y.ravel())[0].reshape(32,64);r=np.stack((x-np.tan(np.deg2rad(heading)),y));g=np.stack((-(1+x*x),-x*y));f=rho*r+ratio*g;return (f/np.linalg.norm(f,axis=0)).astype('f4')*.3
    def test_pure_translation(self):
        for h in [-10,0,10]:
            r=self.model.infer(self.field(h,0));self.assertTrue(r['bearing_valid']);self.assertLess(abs(r['alpha_x_deg']-h),1)
    def test_mixed_mechanism_matched_prior(self):
        r=self.model.infer(self.field(7.5,.04));self.assertTrue(r['bearing_valid']);self.assertLess(abs(r['alpha_x_deg']-7.5),2)
    def test_static_and_pure_rotation_not_translation(self):
        self.assertFalse(self.model.infer(np.zeros((2,32,64),'f4'))['bearing_valid'])
        yy,xx=np.indices((32,64));x=(xx-31.5)/40;y=(yy-15.5)/40;g=np.stack((-(1+x*x),-x*y));g=g/np.linalg.norm(g,axis=0)*.3
        for sign in [-1,1]:self.assertEqual(self.model.infer((sign*g).astype('f4'))['motion_mode'],'rotation')
    def test_does_not_accept_gt_or_wrong_units_inputs(self):
        with self.assertRaises(TypeError):self.model.infer(self.field(0,0),depth=np.ones((32,64)))
        with self.assertRaises(ValueError):self.model.infer(np.zeros((3,32,64)))
    def test_full_grid_prior_agrees_with_sampled_template(self):
        # Ground prior cannot change because inference samples a sparse grid.
        r=self.model.infer(self.field(7.5,.04,'ground'))
        self.assertGreater(r['score'],.9999)

if __name__=='__main__':unittest.main()
