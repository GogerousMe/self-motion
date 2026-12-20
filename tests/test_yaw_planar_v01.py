import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/prototypes'))
from planar_motion_v01 import estimate


class PlanarTests(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[x,y] for x in range(10,160,20) for y in range(6,48,12)])
        self.k = dict(cx_px=80,cy_px=24,fx_px=80,fy_px=80)
        self.z = 3.+np.arange(32)[None,:]
        x,y = ((self.xy-[80,24])/80).T
        w = np.deg2rad(-1.)
        self.flow = 80*np.stack([(3*x-.2)/self.z-w*(1+x*x),3*y/self.z-w*x*y],axis=-1)

    def solve(self,z,unit=None):
        return estimate(self.flow,np.ones_like(z),self.xy,self.k,z,.104,meters_per_unit=unit)

    def test_camera_units(self):
        result = self.solve(self.z,1.)
        np.testing.assert_allclose(result['omega_deg_s'],-1)
        np.testing.assert_allclose(result['vz_m_s'],3)

    def test_relative(self):
        left,right = self.solve(self.z),self.solve(5*self.z)
        self.assertNotIn('vz_m_s',right)
        for key in ('omega_deg_s','forward_normalized_s_inv'):
            np.testing.assert_allclose(left[key],right[key])
        np.testing.assert_allclose(self.solve(5*self.z,.2)['vz_m_s'],3)

    def test_bad_scale(self):
        with self.assertRaises(ValueError):
            self.solve(self.z,-1)

    def test_rank_failure(self):
        self.xy[:] = [80,24]
        self.assertFalse(self.solve(self.z)['valid'][0])
