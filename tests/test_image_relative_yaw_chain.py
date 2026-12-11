import json,sys,unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from prototypes.image_relative_yaw_chain_v01 import estimate,follow
CFG=json.loads((ROOT/'configs/prototypes/image_relative_yaw_v03.json').read_text())

class ChainTests(unittest.TestCase):
    def images(self):
        im=np.random.default_rng(55231).integers(0,256,(192,640),dtype='u1')
        return [cv2.warpAffine(im,np.float32([[1,0,i],[0,1,0]]),(640,192)) for i in range(5)]
    def test_endpoint_correspondences_and_duration(self):
        captured={}
        def solve(a,b,k,shape,cfg):captured.update(a=a,b=b);return dict(valid=False,reason='diagnostic')
        with patch('prototypes.image_relative_yaw_chain_v01.solve_correspondences',solve):r=estimate(self.images(),{},CFG)
        delta=captured['b']-captured['a'];self.assertGreater(len(delta),60)
        np.testing.assert_allclose(np.median(delta,axis=0),[4,0],atol=.05)
        self.assertEqual(r['window_frames'],4);self.assertAlmostEqual(r['duration_s'],.416)
    def test_no_replenishment_of_failed_tracks(self):
        points=np.array([[[20.,20.]],[[40.,40.]]],dtype='f4');calls=[]
        def lk(a,b,p,unused,**kw):
            calls.append(len(p));s=np.ones((len(p),1),dtype='u1')
            if len(calls)==1:s[0]=0
            return p+1,s,np.zeros((len(p),1),'f4')
        with patch('prototypes.image_relative_yaw_chain_v01.cv2.calcOpticalFlowPyrLK',lk):_,alive=follow([np.zeros((80,80),'u1')]*5,points,True)
        self.assertEqual(calls,[2,1,1,1]);self.assertEqual(alive.tolist(),[False,True])
    def test_window_and_shape_validation(self):
        with self.assertRaises(ValueError):estimate(self.images()[:4],{},CFG)
        images=self.images();images[-1]=images[-1].astype('f4')
        with self.assertRaises(ValueError):estimate(images,{},CFG)

if __name__=='__main__':unittest.main()
