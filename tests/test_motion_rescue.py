"""Safety invariants of the opt-in additive motion gate, not model accuracy."""
from copy import deepcopy
from pathlib import Path
import tempfile,json,unittest
from unittest.mock import patch
import numpy as np
from mstd.model import load_model_config,model_config
from mstd.motion_rescue import MotionRescue,RESCUE_FEATURES,rescue_decision,temporal_maps
from mstd.learned_mt import LearnedDirectionMT,LearnedMTConfig
from mstd.v1 import ArrayOps,MotionEnergyV1
from mstd.readout_pooling import SpatialReadoutPool
from mstd.calibration import write_stimulus
from mstd.simulation import simulate

ROOT=Path(__file__).resolve().parents[1]


class MotionRescueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=load_model_config(ROOT/'configs/model_motion_rescue_candidate_v01.json')
        for key in ['model','gate','rescue']:
            cls.cfg['mt_direction_readout'][key+'_path']=str(ROOT/cls.cfg['mt_direction_readout'][key+'_path'])
        cls.cfg['heading_weighting']['model_path']=str(ROOT/cls.cfg['heading_weighting']['model_path'])
        cls.cfg['intrinsics']=dict(fx_px=12.,fy_px=12.,cx_px=9.,cy_px=9.);cls.cfg['progress_every']=0
        cls.model=json.loads(Path(cls.cfg['mt_direction_readout']['rescue_path']).read_text())
        cls.gate=json.loads(Path(cls.cfg['mt_direction_readout']['gate_path']).read_text())
        im=np.random.default_rng(31).integers(0,256,(19,19),dtype='u1');cls.images=[np.roll(im,i,axis=1) for i in range(10)]
        v1=MotionEnergyV1(19,19)
        for i,im in enumerate(cls.images):cls.raw=v1.step(im,i*.05)

    def test_additive_acceptance_preserves_each_old_pixel_and_legacy_monitor(self):
        cfg=self.cfg['mt_direction_readout'];op=ArrayOps()
        off=LearnedDirectionMT(op,19,19,50,LearnedMTConfig(**{**cfg,'rescue_enabled':False}))
        on=LearnedDirectionMT(op,19,19,50,LearnedMTConfig(**cfg))
        with patch.object(on.rescue,'step',return_value=(np.ones((19,19),bool),np.ones((19,19)))):
            old=off.step(self.raw);new=on.step(self.raw,self.images[-1])
        np.testing.assert_array_equal(old['vectors'],new['legacy_vectors'])
        keep=np.linalg.norm(old['vectors'],axis=0)>0
        np.testing.assert_array_equal(old['vectors'][:,keep],new['vectors'][:,keep])
        self.assertFalse(np.any(new['rescue_added'][keep]))
        np.testing.assert_allclose(np.linalg.norm(new['vectors'],axis=0),np.linalg.norm(new['support_vectors'],axis=0),atol=1e-7)

    def test_static_temporal_guard_even_if_classifier_says_motion(self):
        model=deepcopy(self.model);model['classifier']['coefficient']=[0.]*15;model['classifier']['bias']=100.
        rescue=MotionRescue(19,19,self.gate,self.cfg['mt_direction_readout']['gate_sha256'],model)
        for _ in range(12):
            propose,p=rescue.step(self.raw,self.images[0]);self.assertFalse(propose.any());self.assertTrue((p>.99).all())

    def test_causal_delayed_window_and_reset(self):
        rescue=MotionRescue(19,19,self.gate,self.cfg['mt_direction_readout']['gate_sha256'],self.model)
        pool=SpatialReadoutPool(ArrayOps(),19,19,2)
        with patch('mstd.motion_rescue.rescue_decision',side_effect=lambda m,x:(x,np.zeros((19,19)))):
            for i,image in enumerate(self.images):
                features,_=rescue.step(self.raw,image)
                expected=temporal_maps(self.images[max(0,i-4)],self.images[max(0,i-5)],self.images[max(0,i-7)],pool)
                np.testing.assert_array_equal(features[...,-3:],expected)
            rescue.reset();features,_=rescue.step(self.raw,self.images[-1]);np.testing.assert_array_equal(features[...,-3:],0)

    def test_compatibility_rejects_wrong_gate_and_missing_image(self):
        with self.assertRaisesRegex(ValueError,'mismatch'):MotionRescue(19,19,self.gate,'0'*64,self.model)
        r=MotionRescue(19,19,self.gate,self.cfg['mt_direction_readout']['gate_sha256'],self.model)
        with self.assertRaisesRegex(ValueError,'companion'):r.step(self.raw,None)
        with self.assertRaises(ValueError):model_config({**self.cfg,'mt_backend':'rate'})
        with self.assertRaises(ValueError):model_config({**self.cfg,'mt_direction_readout':{**self.cfg['mt_direction_readout'],'mode':'factorized_baseline'}})

    def test_normal_image_entry_matches_v1_replay_and_monitor_off(self):
        with tempfile.TemporaryDirectory() as name:
            tmp=Path(name);dat=tmp/'image.dat';write_stimulus(dat,19,19,(im.tobytes() for im in self.images))
            cfg=deepcopy(self.cfg);cfg.update(input=dict(kind='stimulus_dat',path=str(dat)),output=str(tmp/'image'))
            report=simulate(cfg)
            cfg.update(input=dict(kind='v1_recording',path=str(tmp/'image/monitors/v1')),output=str(tmp/'replay'));cfg['layers']['v1']=False;cfg['monitors']['v1']=False;cfg['heading_weighting']['stimulus_path']=str(dat)
            again=simulate(cfg);self.assertEqual(report['last_mstd'],again['last_mstd'])
            for key in ['mt_vectors','mt_legacy_vectors','mt_rescue_added','mt_rescue_probability','heading_weighting_confidence','mstd_scores']:
                np.testing.assert_array_equal(np.fromfile(tmp/'image/monitors'/key/'values.f32',dtype='f4'),np.fromfile(tmp/'replay/monitors'/key/'values.f32',dtype='f4'))
            cfg['output']=str(tmp/'silent');cfg['monitors']['mt_motion_rescue']=False
            self.assertEqual(simulate(cfg)['last_mstd'],again['last_mstd'])

    def test_torch_image_argument_is_converted_to_host(self):
        try:op=ArrayOps('torch','cpu')
        except RuntimeError:self.skipTest('optional torch unavailable')
        cfg=LearnedMTConfig(**self.cfg['mt_direction_readout']);cpu=LearnedDirectionMT(ArrayOps(),19,19,50,cfg);torch=LearnedDirectionMT(op,19,19,50,cfg)
        for image in self.images:
            a=cpu.step(self.raw,image);b=torch.step(op.array(self.raw),op.torch.tensor(image))
            np.testing.assert_array_equal(a['vectors'],op.host(b['vectors']))
            np.testing.assert_array_equal(a['rescue_added'],op.host(b['rescue_added']))


if __name__=='__main__':unittest.main()
