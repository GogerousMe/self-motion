"""Depth elimination, units and no-clipping safeguards for the low-speed probe."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_low_depth_separation_v01.py'
SPEC=importlib.util.spec_from_file_location('low_depth',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)
np=MODULE.np


def field(yaw,angle):
    x=(MODULE.POSITIONS[:,0]-(MODULE.W-1)/2)/MODULE.FX
    y=(MODULE.POSITIONS[:,1]-(MODULE.H-1)/2)/MODULE.FX
    c=MODULE.FX*.104*np.pi/180;k=np.tan(np.deg2rad(angle))
    depth_nuisance=np.random.default_rng(71).uniform(.02,.4,32)
    rotation=np.stack([-c*(1+x*x),-c*x*y],-1)*yaw
    return rotation+depth_nuisance[:,None]*np.stack([-1+k*x,k*y],-1)


class LowDepthTests(unittest.TestCase):
    def test_different_local_translation_magnitudes_do_not_force_yaw(self):
        for robust in [False,True]:
            for angle in [-11.,0.,8.]:
                self.assertAlmostEqual(MODULE.solve(field(0,angle),robust=robust)['yaw_rate_deg_s'],0,places=4)

    def test_yaw_scale_and_sign_with_unknown_depth(self):
        for yaw in [-1.25,.75]:
            for robust in [False,True]:
                self.assertAlmostEqual(MODULE.solve(field(yaw,8.),robust=robust)['yaw_rate_deg_s'],yaw,places=4)

    def test_out_of_core_rate_is_not_clipped_to_two(self):
        result=MODULE.solve(field(3.,-11.))
        self.assertAlmostEqual(result['yaw_rate_deg_s'],3.,places=4)


if __name__=='__main__':unittest.main()
