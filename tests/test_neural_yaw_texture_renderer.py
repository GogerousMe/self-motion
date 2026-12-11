"""Physical projection and repeatability checks for the controlled yaw images."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_texture_check_v01.py'
SPEC=importlib.util.spec_from_file_location('yaw_texture_renderer',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
np=MODULE.np


class RendererTests(unittest.TestCase):
    def test_zero_pose_matches_pinhole_intersection(self):
        u,v=MODULE.maps(0,0)
        y,x=np.indices((MODULE.H,MODULE.W))
        np.testing.assert_allclose(u,512+300*(x-(MODULE.W-1)/2)/MODULE.FX,atol=1e-4)
        np.testing.assert_allclose(v,512+300*(y-(MODULE.H-1)/2)/MODULE.FX,atol=1e-4)

    def test_yaw_reflection_and_rightward_sign(self):
        right,ry=MODULE.maps(2,0)
        left,ly=MODULE.maps(-2,0)
        base,_=MODULE.maps(0,0)
        np.testing.assert_allclose(right+left[:,::-1],1024,atol=1e-4)
        np.testing.assert_allclose(ry,ly[:,::-1],atol=1e-4)
        self.assertGreater(float((right-base).mean()),0)
        self.assertLess(float((left-base).mean()),0)

    def test_translation_and_texture_instances(self):
        u,v=MODULE.maps(0,0);shifted,sv=MODULE.maps(0,.1)
        np.testing.assert_allclose(shifted-u,5,atol=1e-4)
        np.testing.assert_array_equal(v,sv)
        for family in MODULE.FAMILIES:
            a=MODULE.texture(family,7100)
            np.testing.assert_array_equal(a,MODULE.texture(family,7100))
            self.assertFalse(np.array_equal(a,MODULE.texture(family,7101)))


if __name__=='__main__':unittest.main()
