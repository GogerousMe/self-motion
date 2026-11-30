import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_residual_reliability import vote_fields
from mstd.tensor_pipeline import TensorMSTd
from mstd.v1 import ArrayOps
from mstd.data import V1Spec
from mstd.mstd import DynamicsConfig,horizontal_centers
from mstd.validity import ValidityConfig

class FrozenReliabilityTransferTests(unittest.TestCase):
    def test_no_new_support_or_direction_rotation(self):
        rng=np.random.default_rng(4);v=rng.normal(size=(2,12,16));v[:,0]=0;p=rng.random((12,16));result=vote_fields(v,p)
        np.testing.assert_array_equal(result['native'],v)
        for f in result.values():
            self.assertFalse(f[:,0].any())
            np.testing.assert_allclose(v[0]*f[1]-v[1]*f[0],0,atol=1e-12)
        np.testing.assert_allclose(result['reliable_native'],v*p)
        self.assertEqual(v.shape,result['reliable_equal'].shape)

    def test_uniform_confidence_is_template_score_invariant_with_same_support(self):
        spec=V1Spec(16,12,tuple(-np.arange(8)*np.pi/4),8.,8.,7.5,5.5)
        make=lambda:TensorMSTd(ArrayOps(),spec,horizontal_centers(spec,np.arange(-20,21,5)),DynamicsConfig(max_step_s=.001),ValidityConfig(mode='geometry_support'))
        v=np.asarray(make().templates[4])*.3;f=vote_fields(v,np.full((12,16),.4))
        a=make().step(dict(vectors=f['native'],support_vectors=v,evidence=.3),.104)
        b=make().step(dict(vectors=f['reliable_native'],support_vectors=v,evidence=.3),.104)
        np.testing.assert_allclose(a['template_scores'],b['template_scores'],atol=1e-6)
        self.assertEqual(a['validity']['active_fraction'],b['validity']['active_fraction'])
        self.assertEqual(a['mt_evidence'],b['mt_evidence'])

    def test_invalid_probability_rejected(self):
        for p in [np.full((2,3),-1),np.full((2,3),1.1),np.full((2,3),np.nan)]:
            with self.assertRaises(ValueError):vote_fields(np.ones((2,2,3)),p)

if __name__=='__main__':unittest.main()
