import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from diagnose_yaw_homography_support import homography_diagnostic

class HomographyDiagnosticTests(unittest.TestCase):
    def points(self):return np.random.default_rng(65231).uniform([20,20],[620,170],(400,2))
    def test_exact_plane_has_full_support(self):
        a=self.points();H=np.array([[1.05,.01,-10],[.01,1.02,-2],[.00001,0,1.]])
        b=np.c_[a,np.ones(len(a))]@H.T;b=b[:,:2]/b[:,2:];K=np.array([[368,0,319.5],[0,368,95.5],[0,0,1.]])
        r=homography_diagnostic(a,b,K);self.assertTrue(r['available']);self.assertGreater(r['inlier_fraction'],.99)
    def test_pure_rotation_also_has_full_support_and_nonzero_yaw(self):
        a=self.points();K=np.array([[368,0,319.5],[0,368,95.5],[0,0,1.]]);v=np.radians(.8);R=np.array([[np.cos(v),0,-np.sin(v)],[0,1,0],[np.sin(v),0,np.cos(v)]]);H=K@R@np.linalg.inv(K);b=np.c_[a,np.ones(len(a))]@H.T;b=b[:,:2]/b[:,2:];r=homography_diagnostic(a,b,K)
        self.assertGreater(r['inlier_fraction'],.99);self.assertTrue(any(abs(c['yaw_delta_deg']-.8)<.01 for c in r['candidates']))

if __name__=='__main__':unittest.main()
