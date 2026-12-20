import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_population_v01 import encode,fit,predict,np
from neural_yaw_soft_depth_v01 import X,Y,C


class PopulationTests(unittest.TestCase):
    def test_uniform_contrasts(self):
        x = encode(np.tile([.12,.03],(32,1)),np.linspace(.05,1,32))
        np.testing.assert_allclose(x.reshape(2,12)[:,6:],0,atol=1e-12)

    def test_direction(self):
        f = -C*np.column_stack([1+X*X,X*Y])
        w = np.ones(32)
        x = encode(f,w)
        self.assertTrue(np.all(x[6:12]<0))
        np.testing.assert_allclose(encode(-f,w),-x)
        np.testing.assert_allclose(encode(f[::-1],w,False),encode(f,w,False),atol=1e-12)

    def test_two_outputs(self):
        x = np.eye(4)
        model = fit(x,np.array([[1,0],[0,1],[-1,0],[0,-1]]))
        np.testing.assert_array_equal(predict(np.zeros(4),model),[0,0])
        with self.assertRaises(ValueError):
            encode(np.ones((32,2)),np.zeros(32))
