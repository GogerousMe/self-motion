import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_protect_v01 import np, protect


class ProtectionTests(unittest.TestCase):
    def test_cutoff_and_floor(self):
        gap = np.array([0,.01,.02,.03,.04,1.])
        expected = [1,1,1,1/3.25,.2,.2]
        for sign in (-1,1):
            np.testing.assert_allclose(protect(gap*sign,np.zeros_like(gap)),expected)

    def test_common_shift(self):
        a = np.array([.01,.03,.09])
        np.testing.assert_allclose(protect(a,0.),protect(a+.2,.2))
