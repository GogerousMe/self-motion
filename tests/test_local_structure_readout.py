import unittest
import numpy as np
from mstd.local_structure_readout import features
from mstd.spatial_direction_readout import v1_features
from mstd.local_structure_readout import head_from_v1


class LocalStructureTests(unittest.TestCase):
    def test_native_preserves_impulse_which_average_attenuates(self):
        raw=np.zeros((3,28,11,13));raw[1,9,5,6]=25
        pos=np.array([[6,5]])
        self.assertEqual(features(raw,pos)[0,28+9],25)
        self.assertAlmostEqual(v1_features(raw,pos)[0,28+9],1)
        self.assertEqual(np.count_nonzero(raw),1)

    def test_constant_fields_preserved_and_full_grid_matches_positions(self):
        rng=np.random.default_rng(42);raw=rng.random((3,28,8,9));pos=np.array([[0,0],[8,7],[4,3]])
        all_features=features(raw)
        np.testing.assert_array_equal(features(raw,pos),all_features[pos[:,1],pos[:,0]])
        const=np.broadcast_to(raw[:,:,:1,:1],raw.shape)
        np.testing.assert_allclose(features(const),v1_features(const),atol=1e-13)

    def test_border_uses_replication_not_wraparound(self):
        raw=np.ones((3,28,7,7));raw[:,:,:,-1]=99
        v=features(raw,np.array([[0,0]]))[0].reshape(5,84)
        np.testing.assert_array_equal(v,np.ones((5,84)))
        raw[:,:,0,0]=17
        v=features(raw,np.array([[0,0]]))[0].reshape(5,84)
        for i in [0,1,3]:np.testing.assert_array_equal(v[i],np.full(84,17))

    def test_pooled_adapter_exact_and_validation(self):
        raw=np.arange(3*28*8*9,dtype=float).reshape(3,28,8,9)
        np.testing.assert_array_equal(features(raw,sampling='pooled5'),v1_features(raw))
        with self.assertRaises(ValueError):features(raw,sampling='unknown')
        with self.assertRaises(ValueError):features(raw,np.array([[-1,0]]))

    def test_evaluation_routes_each_model_to_its_actual_input(self):
        from evaluate_full_support_relations import forward
        rng=np.random.default_rng(1734);raw=rng.random((3,28,8,9));pos=np.array([[0,0],[4,3],[8,7]])
        model=dict(kind='factorized_relation_v1',mean=np.zeros(435),scale=np.ones(435),w1=rng.normal(0,.04,(435,3)),b1=np.zeros(3),w2=rng.normal(0,.08,(3,2)),b2=np.zeros(2))
        outputs={}
        for mode in ['pooled5','native5']:
            model['input_sampling']=mode
            full=forward(model,v1_features(raw).reshape(-1,420),raw).reshape(8,9,2)
            np.testing.assert_allclose(full,head_from_v1(model,raw),atol=1e-13)
            np.testing.assert_allclose(forward(model,v1_features(raw,pos),raw,pos),full[pos[:,1],pos[:,0]],atol=1e-13)
            np.testing.assert_allclose(head_from_v1(model,raw*.2),full,atol=1e-12)
            outputs[mode]=full
        self.assertGreater(abs(outputs['pooled5']-outputs['native5']).max(),1e-4)
        with self.assertRaises(ValueError):forward(model,v1_features(raw))


if __name__=='__main__':unittest.main()
