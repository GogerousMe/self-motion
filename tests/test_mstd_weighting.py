import unittest
import numpy as np
from mstd.mstd_weighting import heading_input
from mstd.tensor_pipeline import TensorMSTd
from mstd.v1 import ArrayOps
from mstd.data import V1Spec
from mstd.mstd import horizontal_centers
from mstd.validity import ValidityConfig


class WeightingTests(unittest.TestCase):
    def network(self):
        spec=V1Spec(8,6,tuple(-np.arange(8)*np.pi/4),4.,4.,3.5,2.5)
        return TensorMSTd(ArrayOps(),spec,horizontal_centers(spec,[-20,-10,0,10,20]),
                          validity_config=ValidityConfig(mode='geometry_support'))

    def test_native_retains_original_field_and_gate(self):
        rng=np.random.default_rng(53);v=rng.normal(size=(2,6,8));mask=rng.random((6,8))>.4
        mt=heading_input(v,mask)
        np.testing.assert_array_equal(mt['vectors'],v*mask[None])
        np.testing.assert_array_equal(mt['support_vectors'],v*mask[None])
        old=self.network().step(dict(vectors=v*mask[None],evidence=mt['evidence']),.05)
        new=self.network().step(mt,.05)
        self.assertEqual(old,new)

    def test_equal_preserves_direction_and_physical_support(self):
        v=np.ones((2,6,8))*.001;v[0]*=2;mask=np.ones((6,8),bool);mask[0]=False
        native=heading_input(v,mask);equal=heading_input(v,mask,'equal')
        np.testing.assert_allclose(np.linalg.norm(equal['vectors'],axis=0),mask)
        np.testing.assert_array_equal(equal['support_vectors'],native['support_vectors'])
        self.assertEqual(equal['evidence'],native['evidence'])
        result=self.network().step(equal,.05)
        self.assertEqual(result['validity']['active_fraction'],0.)
        self.assertFalse(result['bearing_valid'])
        self.assertIsNone(result['alpha_x_deg'])
        self.assertIn('evidence',result['validity']['rejected_by'])

    def test_reference_strength_and_empty_gate(self):
        v=np.zeros((2,6,8));v[0]=.2;ref=np.full_like(v,.4);mask=np.ones((6,8),bool)
        mt=heading_input(v,mask,'reference',ref)
        np.testing.assert_allclose(np.linalg.norm(mt['vectors'],axis=0),np.linalg.norm(ref,axis=0))
        np.testing.assert_allclose(mt['vectors'][1],0.)
        for mode in ('native','equal','reference'):
            empty=heading_input(v,~mask,mode,ref)
            self.assertFalse(empty['vectors'].any());self.assertEqual(empty['evidence'],0.)
            self.assertFalse(self.network().step(empty,.05)['bearing_valid'])

    def test_bad_inputs_rejected(self):
        v=np.ones((2,6,8));mask=np.ones((6,8),bool)
        for bad in (np.ones((6,8)),np.ones((2,6,8),bool)):
            with self.assertRaises(ValueError):heading_input(v,bad)
        with self.assertRaises(ValueError):heading_input(v,mask,'unknown')
        with self.assertRaises(ValueError):heading_input(v,mask,'reference',np.ones((2,3,4)))
        with self.assertRaises(ValueError):self.network().step(dict(vectors=v,evidence=1.,support_vectors=np.ones((2,3,4))),.05)

    def test_torch_scoring_uses_same_original_support(self):
        try:op=ArrayOps('torch','cpu')
        except (ImportError,RuntimeError):self.skipTest('optional torch unavailable')
        rng=np.random.default_rng(17);v=rng.normal(size=(2,6,8))*.01;mask=rng.random((6,8))>.2
        mt=heading_input(v,mask,'equal');reference=self.network();actual=TensorMSTd(op,reference.spec,reference.centers,validity_config=reference.validity_config)
        target=reference.step(mt,.05)
        converted={k:op.array(value) if isinstance(value,np.ndarray) else value for k,value in mt.items()}
        result=actual.step(converted,.05)
        np.testing.assert_allclose(result['template_scores'],target['template_scores'],atol=1e-6)
        np.testing.assert_allclose(result['activity'],target['activity'],atol=1e-6)
        self.assertAlmostEqual(result['validity']['active_fraction'],target['validity']['active_fraction'],places=6)
        self.assertEqual(result['valid'],target['valid'])

if __name__=='__main__':unittest.main()
