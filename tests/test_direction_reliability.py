import unittest
import numpy as np
from mstd.selfmotion import Camera,Motion
from mstd.reliability_scenes import fixed_world,frame,samples
from mstd.reliability_replay import reduce_fields,replay
from mstd.tensor_pipeline import TensorMSTd
from mstd.data import V1Spec
from mstd.mstd import DynamicsConfig,horizontal_centers
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig
from mstd.v1 import ArrayOps
from mstd.direction_reliability import FEATURES,observable_fields
from mstd.motion_validity import direction_digest


class DirectionReliabilityTests(unittest.TestCase):
    def test_no_ground_truth_features(self):
        for name in FEATURES:
            for prohibited in ['depth','ground_truth','heading','speed','displacement']:
                self.assertNotIn(prohibited,name)

    def test_observables_are_finite_and_do_not_mutate_direction(self):
        import copy
        rng=np.random.default_rng(52)
        direction=dict(schema='mstd-independent-direction-v1',weights_28x2=(rng.normal(size=(28,2))*.001).tolist(),bias_2=[.001,.001],
            radius=2,directions_rad=(-np.arange(8)*np.pi/4).tolist())
        gate=dict(schema='mstd-motion-validity-v1',direction_readout=direction,direction_digest=direction_digest(direction),feature_mode='profile',
            classifier=dict(coefficient=[0.]*30,bias=0.),threshold=.1)
        original=copy.deepcopy(gate)
        x,v,mask=observable_fields(rng.random((3,28,12,16)).astype('f4'),rng.integers(0,256,(12,16),dtype='u1'),gate)
        self.assertEqual(x.shape,(12,16,len(FEATURES)));self.assertEqual(v.shape,(12,16,2))
        self.assertTrue(np.isfinite(x).all());self.assertTrue(mask.all());self.assertEqual(gate,original)
        self.assertTrue((x[:,:,5]>=0).all() and (x[:,:,5]<=1).all())
        self.assertTrue((x[:,:,7]>=0).all() and (x[:,:,7]<=1).all())

    def test_scene_pairing_static_and_analytic_radial_flow(self):
        camera=Camera();world=fixed_world(camera,12001)
        for scene in ('plane','ground','cloud'):
            initial=frame(camera,scene,Motion(heading_deg=0),0,50,12001,world)
            for angle in [-15,0,15]:
                motion=Motion(speed_mps=6,heading_deg=angle)
                np.testing.assert_array_equal(initial,frame(camera,scene,motion,0,50,12001,world))
                xy,flow,z=samples(camera,scene,motion,20,50,world)
                foe=np.array([camera.cx+camera.fx*np.tan(np.deg2rad(angle)),camera.cy])
                radial=xy-foe;den=np.linalg.norm(radial,axis=1)*np.linalg.norm(flow,axis=1);keep=den>1e-8
                self.assertTrue(keep.any())
                np.testing.assert_allclose(np.sum(radial[keep]*flow[keep],axis=1)/den[keep],1,atol=1e-8)
            np.testing.assert_array_equal(initial,frame(camera,scene,Motion(mode='static'),25,50,12001,world))

    def test_batched_replay_matches_original_dynamics_and_gate(self):
        spec=V1Spec(16,12,tuple(-np.arange(8)*np.pi/4),8.,8.,7.5,5.5)
        make=lambda:TensorMSTd(ArrayOps(),spec,horizontal_centers(spec,np.arange(-20,21,5)),
            DynamicsConfig(max_step_s=.001),ValidityConfig(mode='geometry_support'),ReadoutConfig(mode='local_quadratic'))
        rng=np.random.default_rng(14)
        for dt in (.05,.104):
            nets=[make() for _ in range(3)];reduced=[];expected=[]
            for i in range(6):
                fields=[rng.normal(size=(2,12,16))*.2 for _ in range(3)];supports=[v*.1 for v in fields]
                reduced.append(reduce_fields(nets[0],fields,supports));row=[]
                for net,v,s in zip(nets,fields,supports):row.append(net.step(dict(vectors=v,support_vectors=s,evidence=float(np.linalg.norm(s,axis=0).mean())),dt))
                expected.append(row)
            actual=replay(make(),reduced,dt)
            for a,e in zip(actual,expected):
                for x,y in zip(a,e):
                    np.testing.assert_allclose(x['activity'],y['activity'],atol=1e-7)
                    np.testing.assert_allclose(x['template_scores'],y['template_scores'],atol=1e-7)
                    self.assertEqual(x['valid'],y['valid']);self.assertEqual(x['validity']['rejected_by'],y['validity']['rejected_by'])

if __name__=='__main__':unittest.main()
