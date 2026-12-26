import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prototypes.mt_local_4103 import encode,signals,variants,readout

class MTTest(unittest.TestCase):
    def patch(self):
        j = np.zeros((2,32,9,6))
        j[...,0] = j[...,2] = 1
        j[...,3] = .5
        j[...,5] = .25
        return j

    def test_tuning(self):
        r = encode(np.array([[1,0],[-1,0],[0,0]],float))
        np.testing.assert_allclose(r.sum(-1),1)
        self.assertEqual(r[2,0],1)
        np.testing.assert_allclose(r[1,1:].reshape(6,8),np.roll(r[0,1:].reshape(6,8),4,axis=-1))

    def test_conflict(self):
        j = self.patch()
        j[:,:,4,3] *= -1
        s = signals(j)
        self.assertLess(s['agreement'][0,0,4],s['agreement'][0,0,0])
        self.assertLess(s['survival'][0,0,4],s['survival'][0,0,0])
        v0,_,_ = readout(j,s)
        for opts in [(True,False),(False,True)]:
            v,_,weights = readout(j,s,*opts)
            self.assertGreater(v[0,0,0],v0[0,0,0])
            np.testing.assert_allclose(weights.sum(-1),1)

    def test_constant_and_reliability(self):
        j = self.patch()
        j[:,0,:,2] = .1
        s = signals(j)
        variants1 = dict(variants(j,s))
        self.assertEqual(len(variants1),11)
        v0,q0,_ = variants1['base']
        self.assertFalse(np.allclose(q0,variants1['n'][1]))
        for key,(v,q,w) in variants(j,s):
            np.testing.assert_allclose(v,v0)
            np.testing.assert_array_equal(w,variants1[key][2])
            self.assertTrue(np.all(q>0))

    def test_order_independent(self):
        j = self.patch()
        j[:,4,2,3] *= -1
        p = np.roll(np.arange(32),7)
        for x,y in zip(readout(j,signals(j),True,True,True),
                       readout(j[:,p],signals(j[:,p]),True,True,True)):
            np.testing.assert_allclose(x[:,p],y)

    def test_ties_do_not_choose_upper_left(self):
        from check_mt_quality_4103 import quality_pool
        j = self.patch()
        _,_,a,w = quality_pool(j)
        self.assertTrue((a==-1).all())
        np.testing.assert_allclose(w,1/9)
        j[...,2] = .2
        j[:,:,7,2] = 1.
        _,_,a,w = quality_pool(j)
        self.assertTrue((a==7).all())
        self.assertTrue((w.argmax(-1)==7).all())
