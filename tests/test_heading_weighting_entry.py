from copy import deepcopy
from pathlib import Path
import tempfile,json,unittest
import numpy as np
from mstd.model import VisionModel,model_config,load_model_config
from mstd.simulation import simulate
from mstd.direction_reliability import observable_fields,confidence
from mstd.tensor_pipeline import TensorMSTd
from mstd.v1 import ArrayOps
from mstd.calibration import write_stimulus,file_sha256

ROOT=Path(__file__).resolve().parents[1]

class HeadingWeightingEntryTests(unittest.TestCase):
    def cfg(self):
        c=load_model_config(ROOT/'configs/model_constraint_residual_reliable_v01.json')
        for key in ('model','gate'):c['mt_direction_readout'][key+'_path']=str(ROOT/c['mt_direction_readout'][key+'_path'])
        c['heading_weighting']['model_path']=str(ROOT/c['heading_weighting']['model_path'])
        c['progress_every']=0;c['intrinsics']=dict(fx_px=12.,fy_px=12.,cx_px=9.,cy_px=9.)
        return c

    def images(self):
        first=np.random.default_rng(67).integers(0,256,(19,19),dtype=np.uint8)
        return [np.roll(first,i,1) for i in range(8)]

    def test_weighting_matches_frozen_formula_and_keeps_MT_and_support(self):
        cfg=self.cfg();weighted=VisionModel(19,19,cfg);off=deepcopy(cfg);off['heading_weighting']['enabled']=False;baseline=VisionModel(19,19,off)
        m=weighted.mstd;ref=TensorMSTd(ArrayOps(),m.spec,m.centers,m.config,m.validity_config,m.readout_config)
        images=self.images()
        for i,image in enumerate(images):
            a=baseline.step(image,i*.05);b=weighted.step(image,i*.05)
            np.testing.assert_array_equal(a['v1'],b['v1']);np.testing.assert_array_equal(a['mt']['vectors'],b['mt']['vectors'])
            features,_,_=observable_fields(a['v1'],images[max(0,i-4)],weighted.mt.gate)
            p=confidence(weighted.heading_weighting.model,features)
            votes=(a['mt']['vectors'].astype(float)*p[None]).astype('f4')
            np.testing.assert_array_equal(b['heading_weighting']['vectors'],votes)
            native=ref.step(dict(vectors=votes,support_vectors=a['mt']['vectors'],evidence=a['mt']['evidence']),.05)
            np.testing.assert_array_equal(native['activity'],b['mstd']['activity'])
            self.assertEqual(native['valid'],b['mstd']['valid'])
            self.assertEqual(a['mt']['evidence'],b['mt']['evidence'])
        weighted.reset();again=weighted.step(images[0],0)
        fresh=VisionModel(19,19,cfg).step(images[0],0)
        np.testing.assert_array_equal(again['heading_weighting']['vectors'],fresh['heading_weighting']['vectors'])

    def test_image_and_native_V1_replay_match_including_monitors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);dat=tmp/'input.dat';write_stimulus(dat,19,19,(v.tobytes() for v in self.images()[:5]))
            cfg=self.cfg();cfg.update(input={'kind':'stimulus_dat','path':str(dat)},output=str(tmp/'image'))
            original=simulate(cfg)
            cfg.update(input={'kind':'v1_recording','path':str(tmp/'image/monitors/v1')},output=str(tmp/'replay'));cfg['layers']['v1']=False
            replay=simulate(cfg);self.assertEqual(original['last_mstd'],replay['last_mstd'])
            for name in ['mt_vectors','heading_weighting_vectors','heading_weighting_confidence']:
                self.assertEqual(file_sha256(tmp/'image/monitors'/name/'values.f32'),file_sha256(tmp/'replay/monitors'/name/'values.f32'))
            cfg['output']=str(tmp/'silent');cfg['monitors']['heading_weighting']=False
            self.assertEqual(simulate(cfg)['last_mstd'],replay['last_mstd'])
            self.assertFalse((tmp/'silent/monitors/heading_weighting_vectors').exists())
            self.assertEqual(file_sha256(tmp/'image/readout_artifacts/reliability.json'),cfg['heading_weighting']['model_sha256'])

    def test_bad_dependency_and_missing_replay_images_fail(self):
        for change in [dict(mt_backend='python_spiking'),dict(layers={'mstd':False}),dict(mt_direction_readout={'mode':'factorized_baseline'})]:
            c=self.cfg();c.update(change)
            with self.assertRaises(ValueError):model_config(c)
        c=self.cfg();c['layers']['v1']=False;c['input']['kind']='v1_recording'
        with self.assertRaisesRegex(ValueError,'original image'):VisionModel(19,19,c).step(np.zeros((3,28,19,19)),0)

if __name__=='__main__':unittest.main()
