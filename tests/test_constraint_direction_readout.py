import unittest
import numpy as np
from mstd.constraint_direction_readout import RateConstraints,predict_encoded,head_from_v1
from mstd.v1_tensor_probe import TensorProbe,motion


class ConstraintReadoutTests(unittest.TestCase):
    def test_fast_recovery_agrees_with_exact_information(self):
        rng=np.random.default_rng(67);p=TensorProbe();t=rng.normal(size=(150,10));rates=(t@p.matrix.T)**2
        solver=RateConstraints();got,error=solver.recover(rates);a=t/np.linalg.norm(t,axis=1,keepdims=True);b=got/np.linalg.norm(got,axis=1,keepdims=True)
        np.testing.assert_allclose(abs((a*b).sum(axis=1)),1,atol=1e-9)
        self.assertLess(error.max(),1e-6)

    def test_observable_features_match_motion_and_gain_invariance(self):
        rng=np.random.default_rng(14);p=TensorProbe();t=rng.normal(size=(9,11,10));r=(t@p.matrix.T)**2;raw=np.repeat(np.moveaxis(r,-1,0)[None],3,axis=0)
        solver=RateConstraints();x=solver.features(raw);self.assertEqual(x.shape,(9,11,32))
        for radius,index in [(0,6),(4,17)]:
            f,_=motion(t,radius);f/=np.maximum(np.linalg.norm(f,axis=-1,keepdims=True),1e-12);np.testing.assert_allclose(x[...,index:index+2],f,atol=1e-5)
        np.testing.assert_allclose(x,solver.features(raw*.2),atol=1e-5)

    def test_zero_residual_exact_and_rotation_preserves_magnitude(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(7,469));old=rng.normal(size=(7,2))
        model=dict(use_constraints=True,mean=np.zeros(469),scale=np.ones(469),w1=rng.normal(0,.01,(469,4)),b1=np.zeros(4),w2=np.zeros((4,1)),b2=np.zeros(1))
        np.testing.assert_array_equal(predict_encoded(model,x,old),old)
        model['b2']=[.4];got=predict_encoded(model,x,old);np.testing.assert_allclose(np.linalg.norm(got,axis=1),np.linalg.norm(old,axis=1),atol=1e-13)
        model['use_constraints']=False;expected=predict_encoded(model,x,old);x[:,-32:]+=1000
        np.testing.assert_array_equal(predict_encoded(model,x,old),expected)

    def test_actual_v1_entry_full_grid_matches_sampled_positions(self):
        from mstd.spatial_relation_readout import head_from_v1 as baseline_head
        rng=np.random.default_rng(5);probe=TensorProbe();t=rng.normal(size=(9,11,10));rates=(t@probe.matrix.T)**2;raw=np.repeat(np.moveaxis(rates,-1,0)[None],3,axis=0);saved=raw.copy()
        base=dict(kind='factorized_relation_v1',mean=np.zeros(435),scale=np.ones(435),w1=rng.normal(0,.02,(435,3)),b1=np.zeros(3),w2=rng.normal(0,.05,(3,2)),b2=np.ones(2)*.1)
        model=dict(base=base,use_constraints=True,mean=np.zeros(469),scale=np.ones(469),w1=rng.normal(0,.02,(469,4)),b1=np.zeros(4),w2=np.zeros((4,1)),b2=np.zeros(1))
        np.testing.assert_array_equal(head_from_v1(model,raw),baseline_head(base,raw))
        model['b2']=[.2];full=head_from_v1(model,raw);positions=np.array([[0,0],[5,4],[10,8]])
        np.testing.assert_allclose(head_from_v1(model,raw,positions=positions),full[positions[:,1],positions[:,0]],atol=1e-12)
        np.testing.assert_array_equal(raw,saved)


if __name__=='__main__':unittest.main()
