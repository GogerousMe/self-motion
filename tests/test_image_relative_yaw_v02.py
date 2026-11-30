import json,unittest
from pathlib import Path
import numpy as np
import cv2
from prototypes.image_relative_yaw_v02 import consensus_index,balanced_features,solve_correspondences,camera_matrix
ROOT=Path(__file__).resolve().parents[1]

class ImprovedYawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.cfg=json.loads((ROOT/'configs/prototypes/image_relative_yaw_v02.json').read_text());cls.k=dict(fx_px=368.,fy_px=368.,cx_px=319.5,cy_px=95.5)
    def test_bad_hypothesis_cannot_dominate_majority(self):
        index,group=consensus_index([.41,.42,.415,1.5,-.2],.08,3)
        self.assertIn(index,[0,1,2]);self.assertEqual(set(group),{0,1,2})
        self.assertEqual(consensus_index([-.5,0,.5],.08,3),(None,[]))
    def test_low_contrast_cells_receive_features(self):
        image=np.zeros((192,640),'u1')
        for y in range(10,180,12):
            for x in range(10,630,12):cv2.rectangle(image,(x,y),(x+4,y+4),255 if y<64 else 25,-1)
        points=balanced_features(image,self.cfg).reshape(-1,2);self.assertGreater(len(points[points[:,1]>128]),20)
        for col in range(4):self.assertGreater(((points[:,0]>=col*160)&(points[:,0]<(col+1)*160)).sum(),20)
    def test_exact_mixed_correspondences(self):
        rng=np.random.default_rng(65001);a=np.stack((rng.uniform(10,630,800),rng.uniform(10,182,800)),axis=1);z=rng.uniform(8,70,800);k=camera_matrix(self.k);p=(np.c_[a,np.ones(len(a))]@np.linalg.inv(k).T)*z[:,None]
        for delta in [-.416,0,.416]:
            angle=np.deg2rad(delta);r=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]);q=(p-[0,0,3.4])@r@k.T;b=q[:,:2]/q[:,2:];result=solve_correspondences(a,b,self.k,(192,640),self.cfg)
            self.assertTrue(result['valid']);self.assertLess(abs(result['yaw_delta_deg']-delta),.03)

if __name__=='__main__':unittest.main()
