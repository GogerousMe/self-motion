import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/prototypes'))
from yaw_axis_budget_v01 import initial_weights,predict


class AxisBudget(unittest.TestCase):
    def test_budget(self):
        q=np.linspace(0,1,32)
        for shared in (False,True):
            for ratio in (.1,.2,1):
                w=initial_weights(q,ratio,shared)
                np.testing.assert_allclose(w.reshape(2,32).sum(1),[ratio,1])
                np.testing.assert_allclose(w,initial_weights(q*3,ratio,shared))
                self.assertEqual(w[0]+w[32],0)

    def test_geometry(self):
        xy=np.array([[i,j] for i in range(8) for j in range(4)])
        k=dict(cx_px=3.5,cy_px=1.5,fx_px=5,fy_px=5)
        x,y=((xy-[3.5,1.5])/5).T
        q=np.linspace(.05,.8,32)
        z=3+np.arange(32)%7
        for rate in (-1,0,1):
            r=np.deg2rad(rate)
            flow=5*np.column_stack((x/z-r*(1+x*x),y/z-r*x*y))
            for dt in (.026,.052,.104):
                self.assertAlmostEqual(predict(flow,q,xy,k,z,dt),rate)
                disturbed=flow.copy()
                disturbed[3:6]+=3
                self.assertAlmostEqual(predict(disturbed,q,xy,k,z,dt),predict(disturbed,q*5,xy,k,z,dt))
            self.assertIsNone(predict(flow,q*0,xy,k,z,.104))

    def test_invalid(self):
        with self.assertRaises(ValueError):initial_weights(-np.ones(32))
        with self.assertRaises(ValueError):initial_weights(np.ones(32),0)
        with self.assertRaises(ValueError):initial_weights(np.full(32,np.nan))
