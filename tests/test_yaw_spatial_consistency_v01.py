import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/prototypes'))
from yaw_spatial_consistency_v01 import design,leave_out,evaluate


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.xy=np.array([[i,j] for i in range(8) for j in range(4)])
        self.k=dict(cx_px=3.5,cy_px=1.5,fx_px=5,fy_px=5)
        self.d=np.broadcast_to(3+np.arange(32)%7,(32,32))
        self.q=np.ones((32,32))
        self.a=design(self.xy,self.k,self.d,.104)
        self.flow=np.broadcast_to(np.column_stack((np.sin(np.arange(32)),np.cos(np.arange(32)))),(32,32,2)).copy()

    def test_no_self_input(self):
        pred=leave_out(self.a,self.flow,self.q,.104)
        i=np.arange(32)
        self.flow[i,i]=[1e5,-1e6]
        self.q[i,i]=1e4
        changed=leave_out(self.a,self.flow,self.q,.104)
        np.testing.assert_array_equal(pred[i,i],changed[i,i])

    def test_exact_rigid_motion(self):
        x,y=((self.xy-[3.5,1.5])/5).T
        r=np.deg2rad(-1.)
        u=5*(x/self.d-r*(1+x*x))
        v=5*(y/self.d-r*x*y)
        flow=np.stack([u,v],axis=-1)
        for dt in (.026,.052,.104):
            pred,w,yaw=evaluate(flow,self.q,self.xy,self.k,self.d,dt)
            np.testing.assert_allclose(pred,flow,atol=1e-10)
            for value in yaw.values():np.testing.assert_allclose(value,-1.,atol=1e-10)
            np.testing.assert_allclose(w.sum(1),np.tile([.1,1.],(32,1)))

    def test_no_support(self):
        with self.assertRaises(ValueError):leave_out(self.a,self.flow,self.q*0,.104)
