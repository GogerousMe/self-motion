import unittest,tempfile
from pathlib import Path
from copy import deepcopy
import numpy as np
from mstd.model import load_model_config,VisionModel
from mstd.simulation import simulate
from mstd.calibration import write_stimulus
ROOT=Path(__file__).resolve().parents[1]
class CorrectedReliabilityTests(unittest.TestCase):
    def config(self):
        cfg=load_model_config(ROOT/'configs/model_corrected_reliability_candidate_v01.json')
        for k in ['model','gate']:cfg['mt_direction_readout'][k+'_path']=str(ROOT/cfg['mt_direction_readout'][k+'_path'])
        cfg['heading_weighting']['model_path']=str(ROOT/cfg['heading_weighting']['model_path']);cfg['intrinsics']=dict(fx_px=12.,fy_px=12.,cx_px=9.,cy_px=9.);cfg['progress_every']=0;return cfg
    def test_keeps_native_field_and_only_scales_votes(self):
        cfg=self.config();new=VisionModel(19,19,cfg);off=deepcopy(cfg);off['heading_weighting']['enabled']=False;reference=VisionModel(19,19,off)
        image=np.random.default_rng(17).integers(0,256,(19,19),dtype='u1')
        for i in range(9):
            im=np.roll(image,i,axis=1);a=new.step(im,i*.05);b=reference.step(im,i*.05)
            np.testing.assert_array_equal(a['mt']['vectors'],b['mt']['vectors'])
            state=a['heading_weighting'];p=np.asarray(state['confidence']);self.assertTrue(((p>=0)&(p<=1)).all())
            np.testing.assert_allclose(state['vectors'],a['mt']['vectors']*p[None],rtol=2e-7,atol=1e-8)
    def test_rejects_wrong_direction_or_gate_mode(self):
        cfg=self.config();cfg['mt_direction_readout']['motion_gate_enabled']=True
        with self.assertRaisesRegex(ValueError,'hard gate'):VisionModel(19,19,cfg)
        cfg=self.config();cfg['mt_direction_readout']['mode']='factorized_baseline'
        with self.assertRaises(ValueError):VisionModel(19,19,cfg)
    def test_image_and_identical_v1_replay(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name);im=np.random.default_rng(53).integers(0,256,(19,19),dtype='u1');dat=path/'frames.dat';write_stimulus(dat,19,19,(np.roll(im,i,axis=1).tobytes() for i in range(9)))
            cfg=self.config();cfg.update(input=dict(kind='stimulus_dat',path=str(dat)),output=str(path/'image'));a=simulate(cfg)
            cfg.update(input=dict(kind='v1_recording',path=str(path/'image/monitors/v1')),output=str(path/'replay'));cfg['layers']['v1']=False;cfg['heading_weighting']['stimulus_path']=str(dat);b=simulate(cfg)
            self.assertEqual(a['last_mstd'],b['last_mstd'])
            for key in ['mt_vectors','heading_weighting_confidence','heading_weighting_vectors']:
                np.testing.assert_array_equal(np.fromfile(path/'image/monitors'/key/'values.f32',dtype='f4'),np.fromfile(path/'replay/monitors'/key/'values.f32',dtype='f4'))
if __name__=='__main__':unittest.main()
