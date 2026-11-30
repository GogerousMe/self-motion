import json,unittest
from pathlib import Path
import numpy as np
from prototypes.image_relative_yaw import solve_correspondences,camera_matrix,yaw_from_relative_rotation
ROOT=Path(__file__).resolve().parents[1]

class ImageYawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.cfg=json.loads((ROOT/'configs/prototypes/image_relative_yaw_v01.json').read_text());cls.k=dict(fx_px=368.,fy_px=368.,cx_px=319.5,cy_px=95.5)
    def points(self,delta=0,translation=0):
        rng=np.random.default_rng(43);uv=np.stack((rng.uniform(15,625,600),rng.uniform(12,180,600)),axis=1);z=rng.uniform(8,60,600);ki=np.linalg.inv(camera_matrix(self.k));p=(np.c_[uv,np.ones(len(uv))]@ki.T)*z[:,None];a=np.radians(delta);camera=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]);q=(p-np.array([0,0,translation]))@camera;q=q@camera_matrix(self.k).T;nextuv=q[:,:2]/q[:,2:];return uv,nextuv
    def test_rotation_sign(self):
        for d in [-.416,.416]:
            a,b=self.points(d);r=solve_correspondences(a,b,self.k,(192,640),self.cfg);self.assertTrue(r['valid']);self.assertAlmostEqual(r['yaw_delta_deg'],d,places=5)
    def test_translation_and_mixed(self):
        for d in [0,-.416,.416]:
            a,b=self.points(d,3.4);r=solve_correspondences(a,b,self.k,(192,640),self.cfg,jackknife=False);self.assertTrue(r['valid']);self.assertLess(abs(r['yaw_delta_deg']-d),.03)
    def test_static_and_missing(self):
        a,b=self.points();r=solve_correspondences(a,b,self.k,(192,640),self.cfg);self.assertTrue(r['valid']);self.assertEqual(r['yaw_delta_deg'],0)
        self.assertFalse(solve_correspondences(a[:3],b[:3],self.k,(192,640),self.cfg)['valid'])

if __name__=='__main__':unittest.main()
