import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from run_time_split_4103 import projected_switch,reset_readout,fixed,integrate,decode,YAW
from check_time_split_4103 import causal,credits

class TimeSplitTest(unittest.TestCase):
    def test_explicit_weights(self):
        rows = np.array([(0,16),(0,17),(0,18),(1,16),(1,17)])
        x = np.arange(35,dtype=float).reshape(5,7)
        np.testing.assert_allclose(causal(x,rows),integrate(x,rows))

    def test_interaction_credit(self):
        values = np.array([[(i&3)==3, i>>3] for i in range(16)],float)
        np.testing.assert_allclose(credits(values),[[.5,0],[.5,0],[0,0],[0,1]])

    def test_no_leak(self):
        rows = np.array([(12,i) for i in range(30)])
        real = np.exp(-((YAW[None,:]+(np.arange(30)<10)[:,None])/.3)**2)
        clean = np.broadcast_to(np.exp(-(YAW/.3)**2),real.shape)
        w = reset_readout(real,rows,[10,20])
        np.testing.assert_allclose(w[10:],0,atol=1e-10)
        self.assertLess(decode(integrate(real,rows))[10],-.9)
        y = projected_switch(real,clean,rows,[10,20])
        np.testing.assert_allclose(y[10:],decode(integrate(real,rows))[10:])
        z = projected_switch(real,clean,rows,[5,20])
        np.testing.assert_allclose(z[20:],y[20:])

    def test_pose_center(self):
        points = np.array([[12,10],[31,37],[89,10],[108,19]])
        k = dict(fx_px=92.,fy_px=92.,cx_px=79.5,cy_px=23.5)
        flow = np.arange(24).reshape(3,4,2)*.01
        mass = np.ones((3,4))/4
        np.testing.assert_allclose(fixed(flow,mass,points,k),
                                   fixed(flow,mass,points,k,np.array([0.,np.nan,0.])))
