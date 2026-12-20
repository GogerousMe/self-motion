import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_soft_depth_v01 import np, solve
from neural_yaw_soft_depth_v01 import X,Y,C
from neural_yaw_reliability_filter_audit_v01 import weighted_solve


class SoftDepthTests(unittest.TestCase):
    def test_known_motion(self):
        rho=np.where(X<0,1.,.4)
        for speed in (-1.75,0.,.75):
            k=np.tan(np.deg2rad(8))
            f=np.column_stack([.2*rho*(1-k*X)-C*(1+X*X)*speed,
                               -.2*rho*k*Y-C*X*Y*speed])
            for adaptive in (True,False):
                self.assertAlmostEqual(solve(f,np.ones(32),np.repeat(rho[:,None],9,1),adaptive),speed,places=8)

    def test_parity_and_scale(self):
        rng=np.random.default_rng(4)
        f=rng.normal(size=(32,2))*.1
        w=rng.uniform(.1,1,32)
        inv=rng.uniform(.1,1,(32,9))
        self.assertAlmostEqual(solve(f,w),weighted_solve(f,w),places=9)
        self.assertAlmostEqual(solve(f,w,inv,True),solve(f,w,inv*17,True),places=9)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            solve(np.zeros((32,2)),np.ones(32),np.zeros((32,9)),True)
        with self.assertRaises(ValueError):
            solve(np.zeros((32,2)),np.zeros(32))
