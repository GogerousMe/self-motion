import unittest
import numpy as np
from airsim_motion_geometry import unproject,project,transform,flow_components
from collect_airsim_heading import camera_target

class GeometryTests(unittest.TestCase):
    def test_projection_identity(self):
        k=dict(fx_px=50.,fy_px=50.,cx_px=3.5,cy_px=2.5);z=np.full((6,8),10.)
        y,x=np.indices(z.shape);np.testing.assert_allclose(project(unproject(z,k),k),np.stack((x,y),axis=-1))
    def test_yaw_sign_and_depth_independence(self):
        k=dict(fx_px=100.,fy_px=100.,cx_px=4.,cy_px=3.)
        _,a=flow_components(np.full((6,8),10.),k,[0,0,0],[0,0,.1]);_,b=flow_components(np.full((6,8),20.),k,[0,0,0],[0,0,.1])
        np.testing.assert_allclose(a,b);self.assertAlmostEqual(a[0,3,4],-10.)
    def test_flow_matches_small_pose_step(self):
        k=dict(fx_px=100.,fy_px=100.,cx_px=4.,cy_px=3.);z=np.full((6,8),10.);dt=1e-6
        a=camera_target([0,0,0],0,0,0);b=camera_target([0,0,0],0,3*dt,-np.degrees(.1*dt))
        y,x=np.indices(z.shape);finite=(project(transform(unproject(z,k),a,b),k)-np.stack((x,y),axis=-1))/dt
        trans,rot=flow_components(z,k,[3,0,0],[0,0,.1]);np.testing.assert_allclose(np.moveaxis(trans+rot,0,-1),finite,atol=5e-6)

if __name__=='__main__':unittest.main()
