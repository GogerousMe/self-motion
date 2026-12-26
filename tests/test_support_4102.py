import unittest
import numpy as np
from tools.prototypes.mstd_support_4102 import balance, integrate
from tools.prototypes.mstd_speed_4102 import slow_support, bilateral

class SupportTest(unittest.TestCase):
    def test_bilateral(self):
        p = np.array([[1,2],[-2,1],[-1,2],[2,1]])
        q = np.array([[1,4,9,16]])
        np.testing.assert_array_equal(bilateral(q,p,0),[[3,8,3,8]])
        with self.assertRaises(ValueError):
            bilateral(q,p,1)

    def test_speed_symmetry(self):
        flow = np.array([[[0.,0.],[1.,0.],[-1.,0.],[0.,1.]]])/.104
        np.testing.assert_allclose(slow_support(np.ones((1,4)),flow),[[1,.5,.5,.5]])

    def test_balance(self):
        p = np.array([[1,1], [2,1], [1,-1], [-1,1], [-1,-1]])
        k = dict(cx_px=0, cy_px=0)
        q = np.array([[1,3,2,6,7]])
        np.testing.assert_allclose(balance(q,p,k),[[.0625,.1875,.25,.25,.25]])
        with self.assertRaises(ValueError):
            balance(q[:,:-1],p[:-1],k)

    def test_causal_reset(self):
        rows = [(0,1),(0,2),(0,4),(1,5)]
        a = np.array([[1],[0],[2],[0]])
        np.testing.assert_allclose(integrate(a,rows).ravel(),[1,np.exp(-.25),2,0])
        np.testing.assert_array_equal(integrate(a,rows)[:2],integrate(a[:2],rows[:2]))
