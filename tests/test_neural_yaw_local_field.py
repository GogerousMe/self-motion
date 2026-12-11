"""Unit/axis safeguards for the local-motion spatial diagnostic."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_local_field_check_v01.py'
SPEC=importlib.util.spec_from_file_location('local_probe',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)
np=MODULE.np


class LocalFieldTests(unittest.TestCase):
    def test_uniform_translation_has_zero_yaw(self):
        field=np.tile([-.3,.1],(32,1));coeff,error=MODULE.fit_field(field)
        np.testing.assert_allclose(coeff,[-.3,.1,0],atol=1e-10)
        self.assertLess(error,1e-10)

    def test_yaw_pattern_scale_and_sign(self):
        field=MODULE.basis()@np.array([.07,-.02,-1.5])
        coeff,error=MODULE.fit_field(field)
        np.testing.assert_allclose(coeff,[.07,-.02,-1.5],atol=1e-10)
        true=MODULE.true_field(1.,0.,30)
        self.assertAlmostEqual(MODULE.fit_field(true)[0][2],1.,places=4)

    def test_magnitude_recovery_preserves_known_local_flow(self):
        from mstd.v1_tensor_probe import steering_matrix,EXPONENTS
        u,v=.2,-.1
        tensor=np.zeros(10)
        for kx,ky,amplitude in [(1.,.2,1.),(-.3,1.,.7),(.5,.8,-.4)]:
            kt=-u*kx-v*ky
            tensor+=amplitude*np.array([kx**x*ky**y*kt**t for x,y,t in EXPONENTS])
        rates=(steering_matrix()@tensor)**2
        raw=np.broadcast_to(rates[None,:,None,None],(3,28,48,160))
        field,_=MODULE.recover(raw,MODULE.RateConstraints())
        np.testing.assert_allclose(field,np.tile([u,v],(32,1)),atol=2e-5)


if __name__=='__main__':unittest.main()
