import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from airsim_depth_common_v01 import np,fit,DT
from neural_yaw_reliability_filter_audit_v01 import SAMPLE_XY
from airsim_motion_geometry import flow_components

class DepthYawTest(unittest.TestCase):
    def test_depth_geometry_and_sign(self):
        xy=np.array(SAMPLE_XY).reshape(32,9,2)[:,4]
        k=dict(fx_px=92.03,fy_px=92.03,cx_px=79.5,cy_px=23.5)
        x=(xy[:,0]-k['cx_px'])/k['fx_px']
        y=(xy[:,1]-k['cy_px'])/k['fy_px']
        depth=np.where(x>0,12.,4.)
        rho=1/depth
        q=np.ones(32)
        for rate in (-1.,0.,1.):
            omega=np.deg2rad(rate)
            # Camera FRD forward .7m/s and right .2m/s.
            f=np.column_stack((92.03*((-.2+.7*x)/depth-(1+x*x)*omega),
                               92.03*(.7*y/depth-x*y*omega)))*DT
            self.assertAlmostEqual(fit(f,q,xy,k,rho),rate,places=9)
            self.assertAlmostEqual(fit(f,q,xy,k,rho*13),rate,places=9)

    def test_single_point_covariance_not_required(self):
        xy=np.array(SAMPLE_XY).reshape(32,9,2)[:,4]
        k=dict(fx_px=92.,fy_px=92.,cx_px=79.5,cy_px=23.5)
        self.assertIsNone(fit(np.zeros((32,2)),np.zeros(32),xy,k))
        with self.assertRaises(ValueError):
            fit(np.zeros((32,2)),np.ones(32),xy,k,np.zeros(32))

if __name__=='__main__': unittest.main()
