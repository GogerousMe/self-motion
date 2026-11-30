import unittest
import numpy as np
from mstd.multiscale_direction_candidate import predict84,head_from_v1

class CandidateTests(unittest.TestCase):
    def model(self):
        w=np.zeros((84,2));w[0,0]=1;w[28,1]=2
        return dict(kind='tanh84',mean=[0.]*84,scale=[1.]*84,w1=w.tolist(),b1=[0.,0.],w2=np.eye(2).tolist(),b2=[0.,0.])
    def test_preserves_scale_order_and_matches_explicit_formula(self):
        raw=np.zeros((3,28,8,8));raw[0,0]=.2;raw[1,0]=.3
        out=head_from_v1(self.model(),raw)
        np.testing.assert_allclose(out[...,0],np.tanh(.2));np.testing.assert_allclose(out[...,1],np.tanh(.6))
    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):predict84(self.model(),np.ones((2,28)))
        with self.assertRaises(ValueError):head_from_v1(self.model(),np.full((3,28,8,8),-1.))
        with self.assertRaises(ValueError):predict84(self.model(),np.full((2,84),np.nan))

if __name__=='__main__':unittest.main()
