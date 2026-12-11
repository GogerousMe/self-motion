"""Numerical safeguards for gain and kernel diagnostic readouts."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_gain_check_v01.py'
SPEC=importlib.util.spec_from_file_location('gain_probe',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
np=MODULE.np


class GainReadoutTests(unittest.TestCase):
    def test_channel_fractions_ignore_independent_positive_cell_gains(self):
        rng=np.random.default_rng(29)
        x=rng.uniform(.1,10,(12,8,84))
        gains=rng.uniform(.05,20,(12,8,3,1))
        changed=(x.reshape(12,8,3,28)*gains).reshape(12,8,84)
        np.testing.assert_allclose(MODULE.normalize(x),MODULE.normalize(changed),atol=1e-12)

    def test_zero_response_is_finite(self):
        result=MODULE.normalize(np.zeros((3,8,84)))
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(result,0)

    def test_kernel_distances_and_constant_targets(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(20,5));q=rng.normal(size=(4,5))
        distances=MODULE.distance(x,x)
        np.testing.assert_allclose(distances,distances.T,atol=1e-12)
        np.testing.assert_allclose(np.diag(distances),0,atol=1e-12)
        for kind,param in [('linear',(1.,)),('rbf',(1.,.001))]:
            model=MODULE.fit(x,np.full(20,2.5),kind,param)
            np.testing.assert_allclose(MODULE.predict(model,q),2.5,atol=1e-12)


if __name__=='__main__':unittest.main()
