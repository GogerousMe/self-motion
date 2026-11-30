import unittest
import numpy as np
from mstd.spatial_relation_readout import factor_features,predict
from mstd.direction_field_audit import audit_field,partition
from mstd.selfmotion import Camera,Motion

class RelationReadoutTests(unittest.TestCase):
    def test_factorization_retains_relative_neighborhood_energies(self):
        x=np.random.default_rng(40).random((4,420));f=factor_features(x);s=f[:,:420].reshape(4,15,28);rel=np.expm1(f[:,420:])
        reconstructed=(s/28*rel[:,:,None]/15).reshape(4,420)
        np.testing.assert_allclose(reconstructed,x/x.sum(axis=1,keepdims=True),atol=1e-12)
        np.testing.assert_allclose(f,factor_features(x*7),atol=1e-12)
        np.testing.assert_array_equal(factor_features(np.zeros((1,420))),np.zeros((1,435)))

    def test_inference_has_no_truth_or_region_selection(self):
        x=np.random.default_rng(5).random((2,420));w=np.random.default_rng(4).normal(0,.03,(435,3))
        m=dict(kind='factorized_relation_v1',mean=np.zeros(435),scale=np.ones(435),w1=w,b1=np.zeros(3),w2=np.ones((3,2)),b2=np.zeros(2))
        np.testing.assert_allclose(predict(m,x),predict(m,x*3),atol=1e-12)
        with self.assertRaises(ValueError):factor_features(-x)

    def test_decoded_and_published_metrics_separate_missing_directions(self):
        labels=partition(Camera(),Motion(speed_mps=3),26);gt=labels['gt'];unit=gt/np.maximum(np.linalg.norm(gt,axis=2,keepdims=True),1e-12)
        amp=np.ones((80,80));amp[:,:40]=0;field=np.moveaxis(unit*amp[:,:,None],-1,0)
        a=audit_field(field,labels,np.ones((9,2,80,80)),decoded_prediction=unit)
        self.assertLess(a['all_defined']['mae'],1e-5)
        self.assertLess(a['published_defined']['mae'],1e-5)
        self.assertLess(a['published_defined']['n'],a['all_defined']['n'])

if __name__=='__main__':unittest.main()
