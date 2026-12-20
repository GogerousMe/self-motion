import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/prototypes'))
from yaw_far_error_v01 import splits, held_out, top4, design, leave_out


class FarErrorTests(unittest.TestCase):
    def test_ties_and_mask(self):
        far = np.arange(32)[None,:]>=16
        chosen = top4(np.zeros((1,32)),far)
        np.testing.assert_array_equal(np.flatnonzero(chosen),np.arange(16,20))

    def test_no_test_labels(self):
        center = np.repeat(np.arange(12),2)
        x = np.arange(24*2,dtype=float).reshape(24,2,1)
        y = x.copy()
        far = np.ones((24,2),bool)
        pred = held_out(x,y,far,center)
        for train,test in splits(center):
            self.assertGreater(abs(center[train,None]-center[test]).min(),1)
            modified = y.copy()
            modified[~train] += 1000
            np.testing.assert_allclose(held_out(x,modified,far,center)[test],pred[test])

    def test_point_exclusion(self):
        xy = np.array([[x,y] for x in range(10,160,20) for y in range(6,48,12)])
        d = 1.+np.arange(32)[None,:]
        k = dict(cx_px=80,cy_px=24,fx_px=80,fy_px=80)
        a = design(xy,k,d,.104)
        flow = np.zeros((1,32,2))
        flow[:,20] = [10,-30]
        np.testing.assert_allclose(leave_out(a,flow,np.ones_like(d),.104)[:,20],0)
