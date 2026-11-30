import copy
import unittest
import numpy as np
from mstd.learned_readout import fit_ridge,predict
from mstd.motion_validity import SPEC,features,fit_logistic,scores,select_gate,direction_digest,calibrate_threshold

class MotionValidityTests(unittest.TestCase):
    def test_validation_margin_and_test_only_holdout_layout(self):
        cases=[dict(moving=False),dict(moving=True)];p=np.r_[np.linspace(.01,.05,100),np.linspace(.2,.9,100)];ids=np.r_[np.zeros(100,int),np.ones(100,int)]
        threshold,bounds=calibrate_threshold(p,ids,cases,SPEC)
        self.assertTrue(bounds['separated']);self.assertLess(bounds['static95_lower_bound'],threshold);self.assertLess(threshold,bounds['motion99_upper_bound'])
        from mstd.readout_calibration import protocol,make_cases
        config=protocol('full');config['seeds']=dict(train=[],validation=[],test=[401,402]);rows=make_cases(config)
        self.assertEqual(len(rows),332);self.assertEqual({c['split'] for c in rows},{'test'});self.assertEqual([c['index'] for c in rows],list(range(332)))

    def test_nonlinear_checkpoint_numpy_inference_matches_torch(self):
        try:import torch
        except ImportError:self.skipTest('optional torch not installed')
        from mstd.motion_validity import fit_tanh,classifier_logits
        rng=np.random.default_rng(4);x=rng.normal(size=(100,3));y=((x[:,0]*x[:,1])>0).astype(float)
        c=fit_tanh(x,y,np.ones(100),dict(seed=3,hidden_units=4,max_iterations=15,regularization=.01))
        self.assertLess(c['objective_history'][-1],c['objective_history'][0])
        z=torch.as_tensor((x-c['normalization_mean'])/c['normalization_scale'],dtype=torch.float64)
        expected=(torch.tanh(z@torch.tensor(c['hidden_weights'],dtype=torch.float64)+torch.tensor(c['hidden_bias'],dtype=torch.float64))@torch.tensor(c['output_weights'],dtype=torch.float64)+c['output_bias']).numpy()
        np.testing.assert_allclose(classifier_logits(c,x),expected,atol=1e-12)

    def fixture(self):
        rng=np.random.default_rng(54);raw=[];targets=[];ids=[];cases=[]
        for split in ['train','validation','test']:
            for moving in [True,False]:
                ci=len(cases);cases.append(dict(id=f'c{ci}',split=split,moving=moving,kind='texture',angle_deg=0 if moving else None,speed_px_frame=1. if moving else 0.,photometric='steady'))
                x=rng.uniform(.1,.2,size=(40,28));x[:,0 if moving else 1]+=2
                raw.extend(x);targets.extend([[1.,0.] if moving else [0.,0.]]*40);ids.extend([ci]*40)
        raw=np.array(raw);y=np.array(targets);ids=np.array(ids)
        base=fit_ridge(raw[:80],y[:80],np.ones(80),.001);base.update(radius=2,directions_rad=(-np.arange(8)*np.pi/4).tolist(),confidence_threshold=.1)
        return raw,y,ids,cases,base

    def test_logistic_fit_is_stable_and_reduces_loss(self):
        rng=np.random.default_rng(2);x=rng.normal(size=(300,3));y=(x[:,0]>.1).astype(float)
        model=fit_logistic(x,y,np.ones(300),.01)
        self.assertTrue(model['converged']);self.assertTrue(np.all(np.diff(model['objective_history'])<=1e-10))
        from mstd.motion_validity import sigmoid
        pred=sigmoid(x@np.array(model['coefficient'])+model['bias'])>.5
        self.assertGreater((pred==y).mean(),.97)

    def test_test_labels_do_not_select_gate_and_direction_stays_frozen(self):
        raw,y,ids,cases,base=self.fixture();frozen=copy.deepcopy(base);spec=dict(SPEC,feature_modes=['profile'],regularizations=[.01],max_train_samples_per_case=30,nonlinear_candidate={'enabled':False})
        first=select_gate(raw,y,ids,cases,base,spec)
        changed=y.copy();changed[ids>=4]=100
        changed_cases=copy.deepcopy(cases)
        for c in changed_cases:
            if c['split']=='test':c['moving']=not c['moving']
        second=select_gate(raw,changed,ids,changed_cases,base,spec)
        self.assertEqual(base,frozen)
        for key in ['feature_mode','classifier','threshold','selection']:self.assertEqual(first[key],second[key])
        np.testing.assert_array_equal(predict(first['direction_readout'],raw),predict(base,raw))
        self.assertEqual(direction_digest(base),first['direction_digest'])

    def test_gate_detects_frozen_direction_tampering_and_rejects_negative_rates(self):
        raw,y,ids,cases,base=self.fixture();gate=select_gate(raw,y,ids,cases,base,dict(SPEC,feature_modes=['profile'],regularizations=[.01],nonlinear_candidate={'enabled':False}))
        values=scores(gate,raw);self.assertTrue(np.isfinite(values).all());self.assertTrue(((values>=0)&(values<=1)).all())
        gate['direction_readout']['bias_2'][0]+=.01
        with self.assertRaisesRegex(ValueError,'frozen'):scores(gate,raw)
        with self.assertRaisesRegex(ValueError,'nonnegative'):features(-raw,base,'profile')

if __name__=='__main__':unittest.main()
