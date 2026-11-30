import json,unittest
from pathlib import Path
import numpy as np
from prototypes.image_relative_yaw_v03 import solve_correspondences,camera_matrix,refine_pose,balanced_features
ROOT=Path(__file__).resolve().parents[1]

class RefinedYawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.cfg=json.loads((ROOT/'configs/prototypes/image_relative_yaw_v03.json').read_text());cls.k=dict(fx_px=368.,fy_px=368.,cx_px=319.5,cy_px=95.5)
    def test_noisy_mixed_and_pure_translation(self):
        rng=np.random.default_rng(67001);a=np.stack((rng.uniform(10,630,800),rng.uniform(10,182,800)),axis=1);z=rng.uniform(8,70,800);k=camera_matrix(self.k);p=(np.c_[a,np.ones(len(a))]@np.linalg.inv(k).T)*z[:,None]
        for delta in [-.416,0,.416]:
            angle=np.deg2rad(delta);r=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]);q=(p-[0,0,3.4])@r@k.T;b=q[:,:2]/q[:,2:];b+=rng.normal(0,.05,b.shape);result=solve_correspondences(a,b,self.k,(192,640),self.cfg,jackknife=False)
            self.assertTrue(result['valid']);self.assertLess(abs(result['yaw_delta_deg']-delta),.05)
    def test_static_and_gt_not_allowed(self):
        rng=np.random.default_rng(67002);a=rng.uniform([10,10],[630,182],(500,2));self.assertEqual(solve_correspondences(a,a,self.k,(192,640),self.cfg)['yaw_delta_deg'],0)
        with self.assertRaises(TypeError):solve_correspondences(a,a,self.k,(192,640),self.cfg,GT_yaw=1.)

if __name__=='__main__':unittest.main()
