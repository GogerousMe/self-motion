import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_depth_tolerance_v01 import np,batch,metrics
from yaw_local_scale_v01 import readout


class ToleranceTests(unittest.TestCase):
    def test_reference_solver_and_scale(self):
        rng = np.random.default_rng(140)
        f = rng.normal(0,.1,(20,32,2))
        q = rng.uniform(.05,1,(20,32))
        rho = rng.uniform(.4,2,(20,32))
        target = [readout(a,b,c)[0] for a,b,c in zip(f,q,rho)]
        np.testing.assert_allclose(batch(f,q,rho),target,atol=1e-9)
        np.testing.assert_allclose(batch(f,q,rho*np.arange(1,21)[:,None]),target,atol=1e-9)
        with self.assertRaises(ValueError):
            batch(f,q,0*rho)

    def test_sequence_boundaries(self):
        y = np.r_[np.zeros(16),np.ones(8)]
        a = y.copy()
        a[6:10] = .3
        m = metrics(a,y)
        self.assertEqual(m['false'],4)
        self.assertEqual(m['longest'],2)
        self.assertEqual(m['sign'],8)
