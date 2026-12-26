import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prototypes.mt_dual_4104 import compete,route,split,phase_guard,support,encode

class DualTest(unittest.TestCase):
    def test_route(self):
        e = np.array([1.,0.,0.,.1])
        p = np.array([1.,1.,0.,.8])
        pick,_ = compete(e,p,{},'q')
        np.testing.assert_array_equal(pick,[False,True,False,True])
        a = (np.tile([1.,2.],(4,1)),e)
        b = (np.tile([-2.,3.],(4,1)),p)
        v,q = route(a,b,pick)
        np.testing.assert_array_equal(v,[a[0][0],b[0][1],a[0][2],b[0][3]])
        np.testing.assert_array_equal(q,[1,1,0,.8])
        np.testing.assert_array_equal(route(a,b,pick,True)[1],[1,1,0,.1])
        self.assertIs(split(a,b)[1],b)
        with self.assertRaises(ValueError):
            split(a,(b[0][:-1],p[:-1]))

    def test_guard(self):
        z = np.ones((9,1,9,8),complex)
        power = np.full((1,1,9),8.)
        def score(w):
            return phase_guard(z,[4],1,power,power*0+w)['guard'].item()
        self.assertGreater(score(0),.99)
        self.assertEqual(score(1),0.)
        z[5::2] = -1
        z[6::2] = 1
        self.assertLess(score(0),1e-10)
        with self.assertRaises(ValueError):
            phase_guard(z,[3],1,power,power)

    def test_opposition(self):
        v = np.array([[1.,0.]])
        pop = encode(v)
        em,eo = support(-v,pop)
        pm,po = support(v,pop)
        self.assertGreater(pm.item(),em.item())
        self.assertGreater(eo.item(),po.item())
        q = np.ones(1)
        ev = dict(em=q,pm=q,eo=eo,po=po,guard=q.copy())
        self.assertTrue(compete(q,q,ev)[0].item())
        self.assertFalse(compete(q,q,ev,'no_opponent')[0].item())
        ev['guard'] *= 0
        self.assertFalse(compete(np.ones(1),np.ones(1),ev)[0].item())
        with self.assertRaises(ValueError):
            compete(q,np.array([np.nan]),ev)
