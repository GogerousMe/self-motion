import unittest
import numpy as np
from tools.prototypes.mstd_radial_4102 import HEAD,YAW,populations,decode,geometry,forward

class RadialTest(unittest.TestCase):
    def setUp(self):
        self.k=dict(fx_px=92.,fy_px=92.,cx_px=79.5,cy_px=23.5)
        self.points=np.array([[x,y] for x in range(10,160,20) for y in (10,19,28,37)])
        self.q=np.ones((3,32))
        self.rot,self.radial=geometry(self.points,self.k)

    def test_rotation(self):
        w=np.array([-1.,0.,1.])
        r,tr=populations(w[:,None,None]*self.rot,self.q,self.points,self.k)
        np.testing.assert_allclose(decode(r),w,atol=1e-6)
        np.testing.assert_allclose(decode(tr.max(1)),w,atol=.02)
        np.testing.assert_allclose(tr[1,:,60],1.)

    def test_joint(self):
        w=np.array([-.8,0.,1.2])
        h=np.array([12,16,21])
        z=np.tile(np.linspace(2.,12.,32),(3,1))
        v=np.array([4.,6.,8.])
        flow=w[:,None,None]*self.rot+v[:,None,None]*self.radial[h]/z[:,:,None]
        _,tr=populations(flow,self.q,self.points,self.k)
        np.testing.assert_allclose(decode(tr.max(1)),w,atol=.02)
        np.testing.assert_array_equal(tr.max(2).argmax(1),h)
        np.testing.assert_allclose(forward(flow,self.q,z,self.points,self.k,w,h),v,atol=1e-6)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            decode(np.ones((1,len(YAW))))
        with self.assertRaises(ValueError):
            populations(np.zeros((3,32,2)),self.q*0,self.points,self.k)
