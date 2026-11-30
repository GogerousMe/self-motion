import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from mstd.learned_readout import eight_activity,UNITS,fit_ridge,predict,select_readout,summarize_vectors
from mstd.readout_calibration import protocol,make_cases,render_case,prepare_suite,verify_suite
from mstd.v1_recording import iter_stimulus
from mstd.v1 import MotionEnergyV1
from mstd.readout_pooling import SpatialReadoutPool

class IndependentReadoutTests(unittest.TestCase):
    def test_torch_cpu_feature_branch_matches_numpy(self):
        try:import torch
        except ImportError:self.skipTest('optional torch not installed')
        torch.set_num_threads(1)
        p=protocol('smoke');c=next(c for c in make_cases(p) if c['kind']=='texture' and c['moving'] and c['angle_deg']==45 and c['speed_px_frame']==1)
        images,_,_=render_case(p,c)
        numpy_model=MotionEnergyV1(32,32,.05,'numpy','cpu');tensor_model=MotionEnergyV1(32,32,.05,'torch','cpu')
        for i,image in enumerate(images):
            nr=numpy_model.step(image,i*.05);tr=tensor_model.step(image,i*.05)
        npool=SpatialReadoutPool(numpy_model.ops,32,32,2)(nr.sum(axis=0))
        tpool=SpatialReadoutPool(tensor_model.ops,32,32,2)(tr.sum(dim=0))
        yy=np.array([9,13,17,21]);xx=np.array([11,15,19,23])
        actual=tpool[:,torch.as_tensor(yy),torch.as_tensor(xx)].cpu().numpy().T
        np.testing.assert_allclose(actual,npool[:,yy,xx].T,rtol=3e-4,atol=2e-3)

    def test_off_grid_eight_channel_synthesis_and_folded_weights(self):
        rng=np.random.default_rng(9);v=rng.normal(size=(500,2))
        np.testing.assert_allclose(eight_activity(v)@UNITS,2*v,atol=2e-14)
        x=rng.normal(size=(300,28));true=rng.normal(size=(28,2));y=x@true+[.3,-.7]
        m=fit_ridge(x,y,np.ones(300),1e-9)
        np.testing.assert_allclose(predict(m,x),y,atol=2e-7)
        actual=np.maximum(x@np.array(m['weights_28x8'])+m['bias_8'],0)
        np.testing.assert_allclose(actual,eight_activity(predict(m,x)),atol=3e-14)

    def test_test_labels_cannot_change_selection_or_gate(self):
        rng=np.random.default_rng(8);cases=[];ids=[];xx=[];yy=[]
        for split in ['train','validation','test']:
            for moving,target in [(True,[1,0]),(True,[0,1]),(False,[0,0])]:
                i=len(cases);cases.append(dict(split=split,moving=moving));ids.extend([i]*30)
                x=rng.normal(0,.03,size=(30,28));x[:,:2]+=target
                xx.extend(x);yy.extend([target]*30)
        x=np.array(xx);y=np.array(yy);ids=np.array(ids);kwargs=dict(features_by_radius={0:x,2:x+.01},case_ids=ids,cases=cases)
        first=select_readout(targets=y,**kwargs)
        changed=y.copy();changed[ids>=6]=rng.normal(100,20,size=(90,2))
        second=select_readout(targets=changed,**kwargs)
        for key in ['weights_28x2','bias_2','radius','regularization','confidence_threshold','selection']:
            self.assertEqual(first[key],second[key])

    def test_zero_predictions_are_rejections_not_correct_zero_degrees(self):
        result=summarize_vectors(np.zeros((4,2)),np.array([[1,0],[0,1],[0,0],[0,0]]),[True,True,False,False],0)
        self.assertIsNone(result['direction_mae_deg']);self.assertEqual(result['coverage'],0)
        self.assertEqual(result['undefined_moving'],2);self.assertEqual(result['static_false_motion_fraction'],0)

    def test_renderer_displacement_static_and_split_isolation(self):
        p=protocol('smoke');cases=make_cases(p)
        self.assertFalse(set(p['seeds']['train'])&set(p['seeds']['test']))
        c=next(c for c in cases if c['kind']=='texture' and c['moving'] and c['angle_deg']==0 and c['speed_px_frame']==1)
        images,masks,flow=render_case(p,c)
        np.testing.assert_array_equal(flow,[1,0])
        # A rightward 1px translation moves the previous pixel to x+1.
        np.testing.assert_array_equal(images[1,:,1:],images[0,:,:-1])
        static=dict(c,moving=False,speed_px_frame=0.,photometric='steady',angle_deg=None)
        s,_,f=render_case(p,static);np.testing.assert_array_equal(s[0],s[-1]);np.testing.assert_array_equal(f,[0,0])
        flicker=dict(static,photometric='brightness');z,_,f=render_case(p,flicker)
        self.assertTrue(np.any(z[0]!=z[1]));np.testing.assert_array_equal(f,[0,0])
        # A minimal fixture exercises native DAT and provenance validation.
        small=copy.deepcopy(p);small.update(train_directions=[0],speeds=[1.])
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'fixture';m=prepare_suite(folder,small);verify_suite(folder/'manifest.json')
            first=m['cases'][0];read=list(iter_stimulus(folder/first['stimulus']))
            expected,_,_=render_case(small,first);np.testing.assert_array_equal(read[2][1],expected[2])
            path=folder/first['stimulus'];payload=bytearray(path.read_bytes());payload[-1]^=1;path.write_bytes(payload)
            with self.assertRaisesRegex(ValueError,'checksum'):verify_suite(folder/'manifest.json')

if __name__=='__main__':unittest.main()
