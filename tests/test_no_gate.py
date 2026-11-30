"""No-gate ablation keeps the original amplitude, directions and default."""
import unittest
from copy import deepcopy
from pathlib import Path
import numpy as np
from mstd.learned_mt import LearnedMTConfig,LearnedDirectionMT
from mstd.model import load_model_config
from mstd.v1 import ArrayOps,MotionEnergyV1
from mstd.spatial_direction_readout import v1_features
from mstd.learned_readout import predict,eight_activity,UNITS
ROOT=Path(__file__).resolve().parents[1]
class NoGateTests(unittest.TestCase):
    def test_exact_original_ungated_amplitude_and_old_vector_preservation(self):
        cfg=load_model_config(ROOT/'configs/model_constraint_residual_reliable_v01.json')['mt_direction_readout']
        for k in ['model','gate']:cfg[k+'_path']=str(ROOT/cfg[k+'_path'])
        old=LearnedDirectionMT(ArrayOps(),19,19,50,LearnedMTConfig(**cfg));new=LearnedDirectionMT(ArrayOps(),19,19,50,LearnedMTConfig(**{**cfg,'motion_gate_enabled':False}))
        v1=MotionEnergyV1(19,19);im=np.random.default_rng(42).integers(0,256,(19,19),dtype='u1')
        for i in range(12):raw=v1.step(np.roll(im,i,axis=1),i*.05)
        a=old.step(raw);b=new.step(raw);central=v1_features(raw).reshape(-1,420)[:,:84].reshape(-1,3,28).sum(1)
        act=eight_activity(predict(old.gate['direction_readout'],central));act/=1+act.sum(1,keepdims=True)
        np.testing.assert_allclose(np.linalg.norm(b['vectors'],axis=0),np.linalg.norm(act@UNITS,axis=1).reshape(19,19),atol=1e-7)
        keep=np.linalg.norm(a['vectors'],axis=0)>0;np.testing.assert_array_equal(a['vectors'][:,keep],b['vectors'][:,keep]);np.testing.assert_array_equal(a['vectors'],b['legacy_vectors'])
    def test_default_and_mutually_exclusive_rescue(self):
        self.assertTrue(LearnedMTConfig().motion_gate_enabled)
        with self.assertRaises(ValueError):LearnedMTConfig(motion_gate_enabled=0)
        with self.assertRaises(ValueError):LearnedMTConfig(motion_gate_enabled=False,rescue_enabled=True)
if __name__=='__main__':unittest.main()
