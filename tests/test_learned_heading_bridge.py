"""Numerical bridge checks, independent of saved experiment files."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from check_learned_heading import model, advance, swap_direction, vectors
from mstd.v1 import ArrayOps
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig
from mstd.learned_readout import eight_activity
from mstd.localization import rate_activity

class LearnedHeadingBridgeTests(unittest.TestCase):
    def config(self):
        return dict(intrinsics=dict(fx_px=40.,fy_px=40.,cx_px=39.5,cy_px=39.5),
            mstd_template_count=9,mstd_dynamics=vars(DynamicsConfig()),
            mstd_validity=vars(ValidityConfig(mode='geometry_support')),
            mstd_readout=vars(ReadoutConfig(mode='local_quadratic')))

    def test_ideal_heading_sign_and_empty_rejection(self):
        ops=ArrayOps();y,x=np.indices((80,80))
        for angle in (0,-7,7):
            net=model(ops,self.config(),80,80)
            field=np.stack([x-39.5-40*np.tan(np.deg2rad(angle)),y-39.5])
            field=field/np.linalg.norm(field,axis=0)*.5
            for _ in range(80):state=advance(net,field,.05)
            self.assertTrue(state['bearing_valid'])
            self.assertLess(abs(state['candidate_deg']-angle),1.)
        empty=advance(model(ops,self.config(),80,80),np.zeros((2,80,80)),.05)
        self.assertFalse(empty['bearing_valid'])
        self.assertIsNone(empty['alpha_x_deg'])

    def test_direction_swap_preserves_amplitude(self):
        original=np.array([[[3.]],[[4.]]]);learned=np.array([[[1.]],[[0.]]])
        np.testing.assert_allclose(swap_direction(original,learned),np.array([[[5.]],[[0.]]]))
        self.assertFalse(swap_direction(original,np.zeros_like(learned)).any())

    def test_normalization_preserves_direction(self):
        v=np.array([[.7,-.2]])
        activity=rate_activity(eight_activity(v).T.reshape(8,1,1))
        self.assertGreaterEqual(activity.min(),0.)
        self.assertLess(activity.sum(),1.)
        out=vectors(activity)[:,0,0]
        np.testing.assert_allclose(out/np.linalg.norm(out),v[0]/np.linalg.norm(v[0]))

if __name__=='__main__':unittest.main()
