import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/prototypes'))
from yaw_axis_budget_v01 import initial_weights
from yaw_axis_reliability_v01 import weights,features,train,estimate

class TestAxisReliability(unittest.TestCase):
    def test_identity_and_independence(self):
        q=np.linspace(.05,1,32)[None]
        p=np.zeros((1,32,2))
        w=weights(q,p)
        np.testing.assert_allclose(w[0],initial_weights(q[0]))
        p[0,0,1]=5
        b=weights(q,p)
        np.testing.assert_allclose(w[:,:32],b[:,:32])
        self.assertLess(b[0,32],w[0,32])
        np.testing.assert_allclose(b.reshape(2,32).sum(1),[.1,1])
    def test_constant(self):
        x=features(np.zeros((2,32,9,28)))
        e=np.full((2,32,2),.5)
        np.testing.assert_allclose(estimate(x,train(x,e)),np.log1p(e))
    def test_bad(self):
        with self.assertRaises(ValueError):features(-np.ones((9,28)))
        with self.assertRaises(ValueError):weights(np.zeros((1,32)),np.zeros((1,32,2)))
