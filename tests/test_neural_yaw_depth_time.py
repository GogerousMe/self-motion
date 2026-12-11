"""Projection and cadence unit checks for the depth/cadence diagnostics."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_depth_time_check_v01.py'
SPEC=importlib.util.spec_from_file_location('depth_time',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)
np=MODULE.np


class DepthTimeTests(unittest.TestCase):
    def test_world_intersection_reprojects_to_same_camera_ray(self):
        p=MODULE.POSITIONS;angle=5.;tx=.3;a=np.deg2rad(angle)
        for layout in ['plane6','near_left','near_stripes']:
            world=MODULE.world_points(layout,angle,tx,p);x=world[:,0]-tx;z=world[:,2]
            xc=np.cos(a)*x-np.sin(a)*z;zc=np.sin(a)*x+np.cos(a)*z
            u=MODULE.FX*xc/zc+(MODULE.W-1)/2
            v=MODULE.FX*world[:,1]/zc+(MODULE.H-1)/2
            np.testing.assert_allclose(np.stack([u,v],-1),p,atol=1e-10)
            if layout=='near_left':self.assertTrue(np.all(world[world[:,2]==3,0]<0))

    def test_yaw_rate_units_survive_cadence_change(self):
        for dt in [.104,.052,.026]:
            flow=MODULE.true_field('plane6',5.,1.,0.,25,dt)
            coeff,_=MODULE.fit_field(flow*(.104/dt))
            self.assertAlmostEqual(coeff[2],1.,places=4)

    def test_signed_tensor_recovery_preserves_local_flow(self):
        from mstd.v1_tensor_probe import steering_matrix,EXPONENTS,TensorProbe
        u,v=.2,-.1;tensor=np.zeros(10)
        for kx,ky,amplitude in [(1.,.2,1.),(-.3,1.,.7),(.5,.8,-.4)]:
            kt=-u*kx-v*ky
            tensor+=amplitude*np.array([kx**x*ky**y*kt**t for x,y,t in EXPONENTS])
        linear=steering_matrix()@tensor
        field=MODULE.signed_flow(np.broadcast_to(linear[None,:,None,None],(3,28,48,160)),TensorProbe())
        np.testing.assert_allclose(field,np.tile([u,v],(32,1)),atol=2e-5)


if __name__=='__main__':unittest.main()
