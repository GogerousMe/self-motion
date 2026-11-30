import unittest
import numpy as np
from diagnose_ground_direction_cause import replace_defined
class GroundCausalTests(unittest.TestCase):
    def test_only_known_directions_change_amplitude_support_background_fixed(self):
        v=np.random.default_rng(4).normal(size=(2,4,5)).astype('f4');v[:,1,2]=0;before=v.copy()
        xy=np.array([[1,2],[2,1],[3,2],[0,0]]);flow=np.array([[1,0],[0,1],[-2,1],[0,0]])
        out,mask=replace_defined(v,xy,flow)
        np.testing.assert_array_equal(v,before);np.testing.assert_array_equal(out[:,~mask],v[:,~mask]);np.testing.assert_array_equal(np.linalg.norm(v,axis=0)>0,np.linalg.norm(out,axis=0)>0)
        np.testing.assert_allclose(np.linalg.norm(v,axis=0),np.linalg.norm(out,axis=0),atol=1e-7,rtol=2e-7)
        np.testing.assert_array_equal(out[:,1,2],0);np.testing.assert_allclose(out[:,2,1],[np.linalg.norm(v[:,2,1]),0]);self.assertFalse(mask[0,0])
    def test_empty_or_zero_flow_is_identity(self):
        v=np.ones((2,3,4),dtype='f4')
        for xy,flow in [(np.zeros((0,2)),np.zeros((0,2))),(np.array([[1,1]]),np.zeros((1,2)))]:
            out,mask=replace_defined(v,xy,flow);np.testing.assert_array_equal(out,v);self.assertFalse(mask.any())
if __name__=='__main__':unittest.main()
