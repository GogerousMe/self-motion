import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/prototypes'))
from yaw_influence_v01 import trace, single_changes
from yaw_spatial_consistency_v01 import design, weights, fit


class InfluenceTest(unittest.TestCase):
    def setUp(self):
        xy = np.array([[x,y] for x in range(10,160,20) for y in range(6,48,12)])
        d = 2.+np.arange(32)[None,:]
        k = dict(cx_px=80,cy_px=24,fx_px=80,fy_px=80)
        self.a = design(xy,k,d,.104)
        self.flow = np.zeros((1,32,2))
        self.flow[:,0,0] = 10
        self.w = weights(np.ones_like(d),self.flow*0)

    def test_final_weights(self):
        beta,w,coeff = trace(self.a,self.flow,self.w,.104)
        np.testing.assert_allclose(beta,fit(self.a,self.flow,self.w,.104))
        self.assertLess(w[0,0],self.w[0,0])
        np.testing.assert_allclose(beta[:,0],10*coeff[:,0],atol=1e-12)

    def test_repair_one(self):
        sens,fixed = single_changes(self.a,self.flow,self.w,.104,self.flow*0)
        self.assertTrue(np.isfinite(sens).all())
        self.assertEqual(fixed[0,0],0)
        np.testing.assert_allclose(fixed[0,1:],fit(self.a,self.flow,self.w,.104)[0,0])
