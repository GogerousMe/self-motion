import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_vertical_v01 import assess, np, reduced
from neural_yaw_soft_depth_v01 import X,Y,C


class VerticalChecks(unittest.TestCase):
    def test_prediction_excludes_point(self):
        v = Y*(.2-C*X*1.8)
        q = np.ones(32)
        np.testing.assert_allclose(assess(v,q)[0],v,atol=1e-12)
        changed = v.copy()
        changed[0] += .5
        q[0] = .6
        pred,impact,factor = assess(changed,q)
        self.assertAlmostEqual(pred[0],v[0])
        self.assertGreater(impact[0],0)
        self.assertLess(factor[0],1)
        self.assertTrue(np.all((factor>=.2)&(factor<=1)))

    def test_support(self):
        with self.assertRaises(ValueError):
            assess(np.zeros(32),np.zeros(32))

    def test_reduced_recovery(self):
        solver = reduced(list(range(7)))
        a = solver.probe.matrix
        self.assertFalse(a[:7].any())
        t = np.random.default_rng(42).normal(size=(16,10))
        rates = (t@a.T)**2
        result,_ = solver.recover(rates)
        np.testing.assert_allclose((result@a.T)**2,rates/rates.sum(1,keepdims=True),atol=1e-7)
