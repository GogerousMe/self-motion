import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_direction_v01 import project,world_points,np,specifications
from yaw_joint_direction_v01 import U,V,X,Y,estimate


class DirectionTests(unittest.TestCase):
    def test_matches_projector(self):
        pixels = np.array([[12,10],[82,32],[142,41]])
        for layout in ('stripes4_10','plane4p5'):
            for angle in (-3,0,2):
                np.testing.assert_allclose(project(layout,angle,.13,0,pixels),
                                           world_points(layout,angle,.13,pixels))

    def test_forward(self):
        pixels = np.array([[12,10],[82,32],[142,41]])
        a = project('plane4p5',0,0,0,pixels)
        b = project('plane4p5',0,0,.45,pixels)
        np.testing.assert_allclose(b[:,:2],a[:,:2]*.9)
        for s in specifications():
            self.assertAlmostEqual(np.hypot(s['tx'],s['tz']),.085)

    def test_exact(self):
        w = np.linspace(.1,1,32)
        for yaw in (-1.5,0,.5):
            for x,z in ((0,.18),(.12,.12),(-.12,.12),(0,0)):
                flow = np.column_stack((U*yaw-x+X*z,V*yaw+Y*z))
                np.testing.assert_allclose(estimate(flow,w,'open'),[yaw,x,z],atol=1e-9)
                if x==z==0:
                    for mode in ('locked','vertical','lateral'):
                        self.assertAlmostEqual(estimate(flow,w,mode)[0],yaw)
