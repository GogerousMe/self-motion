import unittest

import numpy as np

from tools.stage49_mapanything_v01 import rates


class RateTest(unittest.TestCase):
    def test_pose_conventions(self):
        def yaw(deg):
            c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

        for speed, omega in [(0, 0), (0, 1), (5, -1), (-2, 0)]:
            poses = []
            for t in (-.052, 0, .052):
                pose = np.eye(4)
                pose[:3, :3] = yaw(179.99 + omega*t)
                pose[:3, 3] = [10, 3, 7] + yaw(179.99) @ [2*t, 0, speed*t]
                poses.append(pose)
            np.testing.assert_allclose(rates(poses), (speed, omega), atol=1e-9)

    def test_missing_pose(self):
        self.assertTrue(np.isnan(rates(np.full((3, 4, 4), np.nan))).all())
