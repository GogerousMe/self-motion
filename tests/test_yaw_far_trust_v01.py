import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/prototypes'))
from yaw_far_trust_v01 import predict


class FarTrustTest(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[x, y] for x in range(10, 160, 20) for y in range(6, 48, 12)])
        self.k = dict(cx_px=80, cy_px=24, fx_px=80, fy_px=80)
        self.d = (3 + np.arange(32)*11 % 31)[None, :].astype(float)
        self.flow = np.zeros((1,32,2))

    def run_model(self):
        return predict(self.flow, np.ones_like(self.d), self.xy, self.k, self.d, .104)

    def test_tie_falls_back(self):
        r = self.run_model()
        self.assertFalse(r['use'][0])
        self.assertEqual(r['adaptive'][0], 0)

    def test_axis_restriction(self):
        for axis, key in enumerate(('h_seed', 'v_seed')):
            self.flow.fill(0)
            self.flow[0,0,axis] = 1
            r = self.run_model()
            self.assertEqual(r[key][0], 0)
            self.assertEqual(r['both_seed'][0], 0)
            self.assertGreater(abs(r['full_seed'][0]), 1e-9)
            pick = 'both' if r['both_spread'][0] < r['full_seed_spread'][0] else 'full_seed'
            self.assertEqual(r['adaptive'][0], r[pick][0])

    def test_bad_grid(self):
        self.xy[:, 0] = 0
        with self.assertRaises(ValueError):
            self.run_model()
