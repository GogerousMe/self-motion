"""Normal entry checks: frozen mathematical reference, units, replay, isolation."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mstd.constraint_direction_readout import RateConstraints, combine, predict_encoded
from mstd.learned_mt import LearnedDirectionMT, LearnedMTConfig
from mstd.learned_readout import UNITS, eight_activity, predict
from mstd.model import VisionModel, load_model_config, model_config
from mstd.motion_validity import scores
from mstd.simulation import simulate
from mstd.spatial_direction_readout import v1_features
from mstd.spatial_relation_readout import predict as base_predict
from mstd.v1 import ArrayOps, MotionEnergyV1
from mstd.calibration import write_stimulus
from mstd.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]


class LearnedMTEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_model_config(ROOT / 'configs/model_constraint_residual_v01.json')
        for key in ('model', 'gate'):
            cls.cfg['mt_direction_readout'][key + '_path'] = str(ROOT / cls.cfg['mt_direction_readout'][key + '_path'])
        cls.cfg['progress_every'] = 0
        cls.cfg['intrinsics'] = dict(fx_px=12., fy_px=12., cx_px=9., cy_px=9.)
        cls.images = [np.random.default_rng(19).integers(0, 256, (19, 19), dtype=np.uint8)]
        cls.images = [np.roll(cls.images[0], i, axis=1) for i in range(12)]
        v1 = MotionEnergyV1(19, 19)
        for i, im in enumerate(cls.images):
            cls.raw = v1.step(im, i * .05)

    def test_exact_frozen_reference_amplitude_and_eight_channel_synthesis(self):
        cfg = LearnedMTConfig(**self.cfg['mt_direction_readout'])
        new = LearnedDirectionMT(ArrayOps(), 19, 19, 50, cfg)
        old = LearnedDirectionMT(ArrayOps(), 19, 19, 50, LearnedMTConfig(**{**self.cfg['mt_direction_readout'], 'mode': 'factorized_baseline'}))
        encoded, h0 = combine(self.raw, new.model['base'], RateConstraints())
        h1 = predict_encoded(new.model, encoded, h0)
        x = v1_features(self.raw)
        np.testing.assert_allclose(h0, base_predict(new.model['base'], x))
        central = x.reshape(-1, 420)[:, :84].reshape(-1, 3, 28).sum(1)
        head = predict(new.gate['direction_readout'], central)
        a = eight_activity(head)
        a /= 1 + a.sum(1, keepdims=True)
        keep = (scores(new.gate, central) > new.gate['threshold']) & (np.linalg.norm(head, axis=1) > 1e-12)
        amplitude = np.linalg.norm((a @ UNITS) * keep[:, None], axis=1).reshape(19, 19)
        for net, head in ((old, h0), (new, h1)):
            result = net.step(self.raw)
            expected = np.moveaxis(head / np.maximum(np.linalg.norm(head, axis=-1, keepdims=True), 1e-12), -1, 0) * amplitude
            np.testing.assert_allclose(result['vectors'], expected, atol=4e-8, rtol=2e-7)
            np.testing.assert_allclose(np.linalg.norm(result['vectors'], axis=0), amplitude, atol=4e-8)
            np.testing.assert_allclose(np.einsum('dyx,dc->cyx', result['activity'], UNITS), result['vectors'], atol=6e-8)
            self.assertAlmostEqual(result['evidence'], float(amplitude.mean()))

    def test_no_spikes_or_feedback_and_hash_failure_before_output(self):
        for extra in (dict(monitors={'spikes': True}), dict(heading_feedback={'enabled': True}),
                      dict(mt_spatial={'enabled': True}), dict(mt_readout_radius=2)):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                model_config({**self.cfg, **extra})
        bad = deepcopy(self.cfg)
        bad['mt_direction_readout']['model_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'checksum'):
            VisionModel(19, 19, bad)
        self.assertEqual(model_config()['mt_backend'], 'rate')
        for backend in ('rate', 'python_spiking'):
            cfg = model_config(dict(mt_backend=backend, mt_radius=0))
            self.assertEqual(cfg['mt_backend'], backend)

    def test_torch_cpu_adapter_matches_numpy_on_identical_v1(self):
        try:
            op = ArrayOps('torch', 'cpu')
        except RuntimeError:
            self.skipTest('PyTorch is optional')
        replay = {**self.cfg, 'layers': {'v1': False}, 'input': {'kind': 'v1_recording'}}
        cpu = VisionModel(19, 19, replay)
        a = cpu.step(self.raw, 0)
        devices = ['cpu'] + (['cuda'] if op.torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch_model = VisionModel(19, 19, {**replay, 'backend': 'torch', 'device': device})
                b = torch_model.step(self.raw, 0)
                np.testing.assert_allclose(a['mt']['vectors'], op.host(b['mt']['vectors']), atol=5e-8)
                np.testing.assert_allclose(a['mstd']['activity'], b['mstd']['activity'], atol=3e-7)
                self.assertEqual(a['mstd']['bearing_valid'], b['mstd']['bearing_valid'])

    def test_image_entry_and_same_v1_replay_are_equivalent_and_monitors_are_passive(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            dat = tmp / 'image.dat'
            write_stimulus(dat, 19, 19, (im.tobytes() for im in self.images[:5]))
            cfg = deepcopy(self.cfg)
            cfg.update(input={'kind': 'stimulus_dat', 'path': str(dat)}, output=str(tmp / 'image'))
            first = simulate(cfg)
            cfg.update(input={'kind': 'v1_recording', 'path': str(tmp / 'image/monitors/v1')}, output=str(tmp / 'replay'))
            cfg['layers']['v1'] = False
            cfg['monitors']['v1'] = False
            again = simulate(cfg)
            self.assertEqual(first['last_mstd'], again['last_mstd'])
            for name in ('mt_normalization', 'mt_vectors', 'mstd_activity', 'mstd_scores'):
                np.testing.assert_array_equal(np.fromfile(tmp / 'image/monitors' / name / 'values.f32', dtype='<f4'),
                                              np.fromfile(tmp / 'replay/monitors' / name / 'values.f32', dtype='<f4'))
            meta = json.loads((tmp / 'image/monitors/mt_normalization/metadata.json').read_text())
            self.assertEqual(meta['units'], 'dimensionless')
            self.assertEqual(meta['shape'], [5, 8, 19, 19])
            self.assertIsNotNone(first['last_mstd']['candidate_alpha_x_deg'])
            cfg['output'] = str(tmp / 'silent')
            cfg['monitors'].update(mt_normalization=False, mstd=False, summary=False)
            self.assertEqual(simulate(cfg)['last_mstd'], again['last_mstd'])

    def test_normal_cli_preserves_explicit_camera_and_frame_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            dat = tmp / 'image.dat'
            write_stimulus(dat, 19, 19, (im.tobytes() for im in self.images[:2]))
            config = tmp / 'config.json'
            config.write_text(json.dumps(self.cfg), encoding='utf-8')
            camera = dict(fx_px=17., fy_px=18., cx_px=8., cy_px=9.)
            intrinsics = tmp / 'camera.json'
            intrinsics.write_text(json.dumps(camera), encoding='utf-8')
            cli_main(['simulate', '--config', str(config), '--stimulus', str(dat), '--output', str(tmp / 'cli'),
                      '--frame-ms', '104', '--intrinsics', str(intrinsics)])
            report = json.loads((tmp / 'cli/model_report.json').read_text())
            self.assertAlmostEqual(report['model']['frame_interval_s'], .104)
            self.assertEqual(report['model']['intrinsics_px'], camera)
            self.assertTrue(report['model']['mt_direction_readout']['domain_shift'])


if __name__ == '__main__':
    unittest.main()
