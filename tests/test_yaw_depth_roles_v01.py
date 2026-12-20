import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/prototypes'))
from yaw_depth_roles_v01 import evaluate


class DepthRolesTest(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[x, y] for x in range(10, 160, 20) for y in range(6, 48, 12)])
        self.k = dict(cx_px=80, cy_px=24, fx_px=80, fy_px=80)
        self.depth = (3 + np.arange(32)*11 % 31)[None, :].astype(float)
        x, y = ((self.xy - [80, 24])/80).T
        r = np.deg2rad(1.)
        self.flow = 80*np.stack([(2*x-.1)/self.depth-r*(1+x*x),
                                2*y/self.depth-r*x*y], axis=-1)

    def estimates(self, d):
        return evaluate(self.flow, np.ones_like(d), self.xy, self.k, d, .104, self.flow)

    def test_known_motion(self):
        for name, beta in self.estimates(self.depth).items():
            if name != 'vertical_first':
                # Translation coefficients encode displacement per frame.
                scale = .104*np.mean(1/self.depth)
                np.testing.assert_allclose(beta[0], [1., .1*scale, 2*scale], atol=1e-8, err_msg=name)

    def test_relative_depth(self):
        scaled = self.estimates(7*self.depth)
        for name, beta in self.estimates(self.depth).items():
            np.testing.assert_allclose(beta, scaled[name], atol=1e-8)

    def test_bad_depth(self):
        with self.assertRaises(ValueError):
            self.estimates(self.depth*0)
