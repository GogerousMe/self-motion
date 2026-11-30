import unittest
import numpy as np
from check_ground_decodability import features,predict
class DiagnosticIsolationTests(unittest.TestCase):
    def test_extraction_preserves_raw_and_batch_independence(self):
        raw=np.random.default_rng(9).uniform(0,20,(3,28,12,12)).astype('f4');before=raw.copy();q=np.array([[0,0],[6,7],[11,11]]);x=features(raw,q)
        np.testing.assert_array_equal(raw,before);self.assertEqual(x.shape,(3,757))
        for i in range(3):np.testing.assert_array_equal(x[i:i+1],features(raw,q[i:i+1]))
    def test_frozen_predictor_no_batch_or_truth_dependency(self):
        rng=np.random.default_rng(8);x=rng.normal(size=(10,757));model=dict(mean=np.zeros(757),scale=np.ones(757),w1=rng.normal(size=(757,4)),b1=np.zeros(4),w2=rng.normal(size=(4,3)),b2=np.zeros(3),w3=rng.normal(size=(3,2)),b3=np.zeros(2))
        p=predict(model,x);np.testing.assert_allclose(np.linalg.norm(p,axis=1),1);np.testing.assert_allclose(p[:3],predict(model,x[:3]),atol=1e-12)
if __name__=='__main__':unittest.main()
