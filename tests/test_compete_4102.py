import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prototypes.mstd_compete_4102 import (competition, profile, confidence, pool,
                                         ZERO, HEAD, YAW, run_clip)
from prototypes.mstd_radial_4102 import geometry

class Compete(unittest.TestCase):
    def test_competition(self):
        mass = np.ones((1,4))/4
        tr = np.full((1,4,len(HEAD),len(YAW)),.1)
        tr[:,:,ZERO,65] = .6
        tr[:,:,ZERO+2,60] = [.99,.50,.50,.50]
        r,x = pool(mass,np.zeros((1,4,len(YAW))),tr,False)
        inhibition = competition(mass,r,tr,x)
        self.assertEqual(profile(x,'max',inhibition)[0].argmax(),60)
        self.assertEqual(profile(x,'select',inhibition)[0].argmax(),65)
        self.assertLess(pool(mass,np.zeros((1,4,len(YAW))),tr,True)[1][0,ZERO+2,60],x[0,ZERO+2,60])
        tr[:,:,ZERO+2,60] = .9
        x = tr.mean(1)
        self.assertEqual(profile(x,'select',competition(mass,r,tr,x))[0].argmax(),60)
        self.assertEqual(profile(x,'select',competition(mass,r+1,tr,x))[0].argmax(),65)

    def test_width_and_votes(self):
        c = np.zeros((2,len(YAW)))
        c[:,59:62] = [.7,1,.7]
        c[1,50] = .9
        tr = np.broadcast_to(c[:,None,None],(2,4,len(HEAD),len(YAW))).copy()
        tr[1,:2,:,40] = 1.1
        result = confidence(c,tr,np.full(c.shape,ZERO))
        np.testing.assert_array_equal(result['width_bins'],[3,3])
        np.testing.assert_array_equal(result['votes'],[4,2])
        np.testing.assert_array_equal(result['sufficient'],[True,False])
        self.assertGreater(result['confidence'][0],result['confidence'][1])

    def test_pose_free_readout(self):
        points = np.array([[x,y] for x in range(10,160,20) for y in (10,19,28,37)])
        k = dict(fx_px=92.,fy_px=92.,cx_px=79.5,cy_px=23.5)
        rot,radial = geometry(points,k)
        for w in (-1.,0.,1.):
            flow = np.stack([w*rot,radial[ZERO]*.4])
            _,out = run_clip(flow,np.ones((2,32)),points,k,[(0,1),(0,2)])
            self.assertEqual(len(out),12)
            for v in out.values():
                self.assertAlmostEqual(v['yaw'][0],w,delta=.02)
        with self.assertRaises(ValueError):
            run_clip(flow,np.ones((2,32)),points,k,[(0,1),(1,2)])
