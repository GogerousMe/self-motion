from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
from mstd.model import VisionModel, model_config
from mstd.readout_pooling import SpatialReadoutPool
from mstd.v1 import ArrayOps

PROJECTION = str(Path(__file__).resolve().parents[1]/'configs/v1_projection.json')


class ReadoutPoolingTests(unittest.TestCase):
    def test_constant_fields_and_boundary_support(self):
        ops = ArrayOps('numpy','cpu')
        pool = SpatialReadoutPool(ops,7,5,2)
        field = np.broadcast_to(np.arange(1,9,dtype='f4')[:,None,None],(8,5,7)).copy()
        np.testing.assert_allclose(pool(field),field,atol=1e-6)
        gradient = np.arange(35,dtype='f4').reshape(1,5,7)
        result = pool(gradient)
        for y in range(5):
            for x in range(7):
                expected = gradient[:,max(0,y-2):y+3,max(0,x-2):x+3].mean()
                self.assertAlmostEqual(float(result[0,y,x]),float(expected),places=5)

    def test_rotation_and_channel_permutation_equivariance(self):
        ops = ArrayOps('numpy','cpu')
        pool = SpatialReadoutPool(ops,7,7,2)
        field = np.random.default_rng(8).random((8,7,7)).astype('f4')
        np.testing.assert_allclose(pool(np.rot90(field,axes=(1,2))),np.rot90(pool(field),axes=(1,2)),atol=1e-7)
        np.testing.assert_array_equal(pool(np.roll(field,1,axis=0)),np.roll(pool(field),1,axis=0))
        original = field.copy()
        zero = SpatialReadoutPool(ops,7,7,0)(field)
        np.testing.assert_array_equal(zero,field)
        zero *= 0
        np.testing.assert_array_equal(field,original)

    def test_normal_model_preserves_spikes_and_supplies_pooled_vectors_to_mstd(self):
        settings = model_config(dict(backend='numpy',device='cpu',mt_backend='python_spiking',
            layers=dict(v1=False),input=dict(kind='v1_recording',path='unused'),mt_radius=0,
            projection_config=PROJECTION,frame_ms=5,spiking=dict(seed=43,substeps=32,input_weight=.1),
            intrinsics=dict(fx_px=10,fy_px=10,cx_px=9,cy_px=9),
            mstd_validity=dict(mode='geometry_support'),mstd_readout=dict(mode='local_quadratic')))
        baseline = VisionModel(19,19,settings)
        candidate_settings = deepcopy(settings)
        candidate_settings['mt_readout_radius'] = 2
        candidate = VisionModel(19,19,candidate_settings)
        generator = np.random.default_rng(92)
        changed = False
        for frame in range(3):
            raw = generator.uniform(0,250,(3,28,19,19)).astype('f4')
            first = baseline.step(raw,frame*.005)
            second = candidate.step(raw,frame*.005)
            for key in ('direction_rates','pooled_rates'):
                np.testing.assert_array_equal(first['mt'][key],second['mt'][key])
            np.testing.assert_array_equal(first['mt']['activity'],second['mt']['unpooled_activity'])
            expected = candidate.mt.readout_pool(first['mt']['activity'])
            np.testing.assert_allclose(second['mt']['activity'],expected,atol=1e-7)
            vectors = second['mt']['vectors']
            norm = max(float(np.linalg.norm(vectors,axis=0).sum()),1e-12)
            scores = np.maximum((candidate.mstd.templates*vectors).sum(axis=(1,2,3))/norm,0)
            np.testing.assert_allclose(second['mstd']['template_scores'],scores,atol=1e-7)
            changed |= bool(np.max(abs(first['mt']['activity']-second['mt']['activity']))>1e-6)
        self.assertTrue(changed)

    def test_legacy_config_defaults_and_invalid_radius(self):
        self.assertEqual(model_config()['mt_readout_radius'],0)
        for radius in (-1,True,2.5):
            with self.assertRaises(ValueError):
                model_config(dict(mt_readout_radius=radius))
        with self.assertRaises(ValueError):
            model_config(dict(mt_readout_radius=2,mt_backend='rate'))

    def test_torch_cpu_agrees_with_numpy(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch unavailable')
        torch.set_num_threads(1)
        field = np.random.default_rng(13).random((8,5,7)).astype('f4')
        reference = SpatialReadoutPool(ArrayOps('numpy','cpu'),7,5,2)(field)
        ops = ArrayOps('torch','cpu')
        actual = SpatialReadoutPool(ops,7,5,2)(ops.array(field))
        np.testing.assert_allclose(ops.host(actual),reference,atol=1e-7)

    def test_simulation_records_prepool_and_actual_readout_with_units(self):
        from mstd.calibration import write_stimulus
        from mstd.simulation import simulate
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'input.dat'
            write_stimulus(source,19,19,[bytes([150])*19*19]*2)
            settings = dict(backend='numpy',device='cpu',mt_backend='python_spiking',mt_radius=0,
                mt_readout_radius=2,frame_ms=2,projection_config=PROJECTION,
                input=dict(path=str(source)),output=str(root/'run'),progress_every=0)
            report = simulate(settings)
            self.assertEqual(report['model']['mt_readout_radius'],2)
            actual = root/'run/monitors/mt_readout_activity'
            raw = root/'run/monitors/mt_unpooled_readout_activity'
            metadata = json.loads((actual/'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['spatial_readout_radius'],2)
            self.assertEqual(metadata['units'],'dimensionless')
            a = np.fromfile(actual/'values.f32',dtype='<f4').reshape(2,8,19,19)
            b = np.fromfile(raw/'values.f32',dtype='<f4').reshape(2,8,19,19)
            pool = SpatialReadoutPool(ArrayOps('numpy','cpu'),19,19,2)
            for first,second in zip(a,b):
                np.testing.assert_allclose(first,pool(second),atol=1e-7)


if __name__=='__main__':
    unittest.main()
