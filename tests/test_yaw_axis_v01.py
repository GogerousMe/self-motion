import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_axis_v01 import np, solve_axis, solve
from yaw_axis_precision_v01 import X,Y,C


class AxisTests(unittest.TestCase):
    def test_unit_precision(self):
        rng = np.random.default_rng(713)
        flow = rng.normal(size=(32,2))
        w = rng.uniform(.1,1,32)
        for depth in (None,rng.uniform(.1,.25,(32,9))):
            actual = solve_axis(flow,w,np.ones(32),depth,depth is not None)
            self.assertAlmostEqual(actual,solve(flow,w,depth,depth is not None))

    def test_preserves_exact_rotation_and_translation(self):
        rho = np.linspace(.5,1.5,32)
        depth = np.repeat(rho[:,None],9,axis=1)
        for rate in (-2.,0.,1.):
            k = np.tan(np.deg2rad(20))
            flow = np.column_stack((.25*rho*(1-k*X)-rate*C*(1+X*X),
                                    -.25*rho*k*Y-rate*C*X*Y))
            for d in (None,depth):
                actual = solve_axis(flow,np.ones(32),np.linspace(.2,1,32),d,d is not None)
                self.assertAlmostEqual(actual,rate,places=6)

    def test_invalid_precision(self):
        for f in (0.,1.1,np.nan):
            with self.assertRaises(ValueError):
                solve_axis(np.zeros((32,2)),np.ones(32),np.full(32,f))
