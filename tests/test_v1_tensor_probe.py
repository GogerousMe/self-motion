import unittest
import numpy as np
from mstd.v1_tensor_probe import TensorProbe,motion,EXPONENTS


class TensorProbeTests(unittest.TestCase):
    def test_rate_magnitudes_recover_tensor_up_to_sign_and_gain(self):
        p=TensorProbe();rng=np.random.default_rng(4);t=rng.normal(size=(18,10));linear=t@p.matrix.T
        recovered,error=p.rates(linear**2)
        a=t/np.linalg.norm(t,axis=1)[:,None];b=recovered/np.linalg.norm(recovered,axis=1)[:,None]
        np.testing.assert_allclose(abs(np.sum(a*b,axis=1)),1,atol=1e-9)
        self.assertLess(error.max(),1e-10)
        scaled,_=p.rates(linear**2*np.linspace(.1,10,18)[:,None])
        np.testing.assert_allclose(recovered,scaled,atol=1e-10)
        np.testing.assert_allclose(p.linear(linear),t,atol=1e-12)

    def test_known_motion_tensor_and_local_sign_invariance(self):
        # A translating polynomial obeys d_t=-u*d_x-v*d_y.
        u,v=.6,-.4;rng=np.random.default_rng(8);spatial=rng.normal(size=(9,11,4));lookup={e:i for i,e in enumerate(EXPONENTS)}
        t=np.zeros((9,11,10))
        for j,e in enumerate([(3,0,0),(2,1,0),(1,2,0),(0,3,0)]):t[...,lookup[e]]=spatial[...,j]
        for ot in range(1,4):
            for oy in range(4-ot):
                ox=3-oy-ot;t[...,lookup[(ox,oy,ot)]]=-u*t[...,lookup[(ox+1,oy,ot-1)]]-v*t[...,lookup[(ox,oy+1,ot-1)]]
        f,_=motion(t,2);np.testing.assert_allclose(f,np.broadcast_to([u,v],f.shape),atol=1e-5)
        signs=rng.choice([-1,1],(9,11,1));g,_=motion(t*signs,2);np.testing.assert_allclose(f,g,atol=1e-12)

    def test_zero_and_invalid_inputs(self):
        p=TensorProbe();t,e=p.rates(np.zeros((3,4,28)));f,q=motion(t)
        self.assertTrue(np.isfinite(f).all());self.assertEqual(abs(f).max(),0)
        with self.assertRaises(ValueError):p.rates(np.full((2,28),-1.))


if __name__=='__main__':unittest.main()
