import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prototypes.v1_phase_4103 import WAVELENGTH,phase,response,constraints,bank
from recover_mt_4103 import solve

class PhaseTest(unittest.TestCase):
    def test_phase_sign_and_wrap(self):
        phi = np.array([-.45,.3,3.5])
        z = np.exp(1j*.73)
        np.testing.assert_allclose(phase(z,z*np.exp(-1j*phi)),[-.45,.3,3.5-2*np.pi])
        np.testing.assert_allclose(bank().sum(0),0,atol=1e-14)

    def test_degenerate(self):
        resp = response(np.ones((9,19,19)),np.array([[[9,9]]]))
        j,power,_ = constraints(resp,1,[4])
        self.assertFalse(solve(j)[2].any())
        self.assertEqual(power.max(),0.)
        with self.assertRaises(ValueError):
            constraints(resp,1,[3])

    def test_subpixel_calibration(self):
        # Deterministic analytic unit fixture only. No generated training or evaluation data.
        t,y,x = np.mgrid[-4:5,:21,:21]
        for u,v in ((.025,0.),(-.1,.05),(0.,-.025),(0.,0.)):
            k = 2*np.pi/WAVELENGTH
            image = .5+.2*np.cos(k*(x-u*t))+.2*np.sin(k*(y-v*t))
            resp = response(image,np.array([[[10,10]]]))
            j,_,_ = constraints(resp,1,[4])
            velocity,_,valid = solve(j)
            self.assertTrue(valid.all())
            np.testing.assert_allclose(velocity.ravel(),[u,v],atol=.004)

    def test_window_alignment(self):
        t,y,x = np.mgrid[:33,:17,:17]
        image = np.cos(.1*t+x)+np.sin(.2*t+y)
        r = response(image,np.array([[[8,8]]]))
        for a,b in zip(constraints(r,4,[16]),constraints(r[::4],1,[4])):
            np.testing.assert_allclose(a,b)
