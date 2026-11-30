import unittest
import numpy as np
from mstd.spatial_direction_readout import v1_features,predict,head_from_v1,OFFSETS_XY,encode_features

class SpatialDirectionTests(unittest.TestCase):
    def test_scale_slot_and_neighbor_coordinates_preserved(self):
        y,x=np.indices((12,14));raw=np.zeros((3,28,12,14),float)
        for s in range(3):raw[s,0]=100*s+10*y+x
        features=v1_features(raw,np.array([[7,6]])).reshape(5,3,28)
        for i,(dx,dy) in enumerate(OFFSETS_XY):
            for s in range(3):self.assertAlmostEqual(features[i,s,0],100*s+10*(6+dy)+7+dx)
        replicated=v1_features(raw,np.array([[7,6]]),'replicated_center').reshape(5,84)
        np.testing.assert_array_equal(replicated,np.broadcast_to(replicated[0],replicated.shape))

    def test_constant_field_boundaries_and_sampled_full_agree(self):
        raw=np.broadcast_to(np.arange(84).reshape(3,28,1,1),(3,28,12,14)).copy().astype(float)
        before=raw.copy();features=v1_features(raw)
        np.testing.assert_allclose(features,np.broadcast_to(np.tile(np.arange(84),5),features.shape))
        positions=np.array([[0,0],[13,11],[7,6]])
        np.testing.assert_array_equal(v1_features(raw,positions),features[positions[:,1],positions[:,0]])
        np.testing.assert_array_equal(raw,before)

    def test_shift_equivariance_away_from_boundaries(self):
        raw=np.random.default_rng(19).random((3,28,20,22))
        a=v1_features(raw);b=v1_features(np.roll(raw,1,axis=-1))
        np.testing.assert_allclose(a[5:-5,5:-6],b[5:-5,6:-5],atol=1e-12)

    def test_prediction_and_invalid_inputs(self):
        w1=np.zeros((420,2));w1[84,0]=1;w1[28,1]=1
        model=dict(kind='tanh_spatial_v1_v1',mean=np.zeros(420),scale=np.ones(420),w1=w1,b1=np.zeros(2),w2=np.eye(2),b2=np.zeros(2),feature_mode='neighborhood',offsets_xy=OFFSETS_XY)
        raw=np.zeros((3,28,10,12));raw[0,0]=.2;raw[1,0]=.4
        out=head_from_v1(model,raw)
        np.testing.assert_allclose(out,np.broadcast_to(np.tanh([.2,.4]),out.shape))
        for bad in [np.full((3,28,10,12),-1.),np.full((3,28,10,12),np.nan)]:
            with self.assertRaises(ValueError):v1_features(bad)
        with self.assertRaises(ValueError):v1_features(raw,np.array([[1.2,2.]]))
        with self.assertRaises(ValueError):predict(model,np.zeros((1,84)))

    def test_spectrum_is_invariant_to_each_population_gain(self):
        rng=np.random.default_rng(20);x=rng.random((7,5,3,28));x[0,0]=0;before=x.copy()
        gains=np.exp(rng.uniform(-4,4,(7,5,3,1)))
        a=encode_features(x.reshape(7,420),'channel_spectrum')
        b=encode_features((x*gains).reshape(7,420),'channel_spectrum')
        np.testing.assert_allclose(a,b,atol=1e-12)
        np.testing.assert_array_equal(x,before)
        np.testing.assert_array_equal(a.reshape(7,5,3,28)[0,0],np.zeros((3,28)))
        np.testing.assert_allclose(a.reshape(7,5,3,28)[1:].mean(axis=-1),1)

    def test_legacy_raw_encoding_is_unchanged(self):
        x=np.random.default_rng(17).random((4,420));w=np.random.default_rng(18).normal(0,.02,(420,3))
        m=dict(kind='tanh_spatial_v1_v1',mean=np.zeros(420),scale=np.ones(420),w1=w,b1=np.ones(3),w2=np.ones((3,2)),b2=np.zeros(2))
        np.testing.assert_array_equal(predict(m,x),np.tanh(x@w+1)@np.ones((3,2)))
        m['feature_encoding']='channel_spectrum'
        np.testing.assert_allclose(predict(m,x),predict(m,2*x),atol=1e-12)
        with self.assertRaises(ValueError):encode_features(-x,'channel_spectrum')

    def test_shared_gain_preserves_full_spatial_ratios(self):
        x=np.arange(1.,421.)[None];before=x.copy()
        a=encode_features(x,'shared_patch_gain',reference_rate=12.)
        np.testing.assert_allclose(a.mean(axis=1),12.)
        np.testing.assert_allclose(a/x,np.full(x.shape,12./x.mean()))
        np.testing.assert_allclose(a,encode_features(x*2,'shared_patch_gain',12.),atol=1e-12)
        # Neighbor slots keep their original relative energy; local spectrum
        # normalization would instead give every slot/scale the same total.
        old=x.reshape(5,3,28).sum(axis=(1,2));new=a.reshape(5,3,28).sum(axis=(1,2))
        np.testing.assert_allclose(new/new[0],old/old[0]);np.testing.assert_array_equal(x,before)

    def test_shared_gain_weak_and_empty_inputs_keep_raw_values(self):
        x=np.stack([np.zeros(420),np.full(420,.1),np.full(420,3.)]);a=encode_features(x,'shared_patch_gain',12.,minimum_rate=.2)
        np.testing.assert_array_equal(a[:2],x[:2]);np.testing.assert_allclose(a[2],12.)
        with self.assertRaises(ValueError):encode_features(x,'shared_patch_gain',None)
        with self.assertRaises(ValueError):encode_features(x,'shared_patch_gain',12.,-1.)

if __name__=='__main__':unittest.main()
