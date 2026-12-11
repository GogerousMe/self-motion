"""Numerical learning, invalidity, timing and portable inference for spatial v01."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]/'tools/prototypes/neural_relative_yaw_spatial_v01.py'
SPEC = importlib.util.spec_from_file_location('spatial_yaw', SOURCE)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
np = M.np


def features(u=0., v=0.):
    x = np.zeros((1, 1408))
    p = x[:, 896:].reshape(1, 32, 16)
    p[..., 0] = p[..., 2] = .5
    p[..., 6] = u
    p[..., 7] = v
    p[..., 8] = .5
    p[..., 14] = 1
    return x


def constant_model(config, rate=3.):
    dimensions = 32*(config['population']['directions']*len(config['population']['speeds_px_frame'])+1)
    return M.SpatialYaw(config, 'learned_spatial', M.random_dictionary(dimensions, config),
        dict(mean=np.zeros(config['spatial']['units']), scale=np.ones(config['spatial']['units']),
             weight=np.zeros(config['spatial']['units']), intercept=np.array(rate)))


class SpatialYawTests(unittest.TestCase):
    def setUp(self):
        self.cfg = M.read_config()

    def test_population_keeps_position_direction_scale_and_confidence(self):
        positive = features(.2)
        negative = features(-.2)
        x, valid, _ = M.population(positive, self.cfg)
        reverse = M.population(negative, self.cfg)[0]
        self.assertTrue(valid[0])
        self.assertEqual(x.shape, (1, 2080))
        self.assertTrue(np.all(x >= 0))
        # The response to .2px/frame peaks at that speed and the input direction.
        self.assertEqual(np.argmax(x.reshape(32, 65)[0]), 3*8)
        self.assertEqual(np.argmax(reverse.reshape(32, 65)[0]), 3*8+4)
        changed = positive.copy()
        changed[:, 896:].reshape(1, 32, 16)[:, 7, 6] = -.2
        result = M.population(changed, self.cfg)[0].reshape(32, 65)
        self.assertFalse(np.array_equal(result[7], x.reshape(32, 65)[7]))
        np.testing.assert_array_equal(result[:7], x.reshape(32, 65)[:7])
        weak = positive.copy()
        weak[:, 896:].reshape(1, 32, 16)[..., 8] = .25
        np.testing.assert_allclose(M.population(weak, self.cfg)[0], x*.5)

    def test_support_requires_spatial_extent_and_zero_input_is_missing(self):
        zero, valid, _ = M.population(np.zeros((1, 1408)), self.cfg)
        self.assertFalse(valid[0])
        self.assertEqual(float(zero.sum()), 0)
        stripe = features()
        p = stripe[:, 896:].reshape(1, 32, 16)
        p[:, 16:, 14] = 0
        self.assertFalse(M.population(stripe, self.cfg)[1][0])  #16 points but only2 rows

    def test_input_only_dictionary_learns_reconstruction_and_encoding_is_deterministic(self):
        cfg = json.loads(json.dumps(self.cfg))
        cfg['spatial'].update(units=2, sparsity=.001)
        rng = np.random.default_rng(12)
        truth = np.zeros((2, 24))
        truth[0, :8] = 1
        truth[1, 16:] = 1
        x = rng.uniform(0, 2, (80, 2))@truth
        basis, _ = M.learn_dictionary(x, cfg)
        random = M.random_dictionary(24, cfg)
        h = M.encode(x, basis, cfg)
        self.assertLess(np.linalg.norm(x-h@basis), np.linalg.norm(x-M.encode(x, random, cfg)@random)*.2)
        np.testing.assert_array_equal(h, M.encode(x, basis, cfg))
        self.assertTrue(np.all(basis >= 0) and np.all(h >= 0))
        np.testing.assert_allclose(np.linalg.norm(basis, axis=1), 1)

    def test_supervised_readout_train_scaling_and_dev_selection(self):
        rng = np.random.default_rng(72)
        x = rng.normal(size=(120, 3))
        dx = rng.normal(size=(40, 3))
        y = x@np.array([1., -2., .5])+.3
        dy = dx@np.array([1., -2., .5])+.3
        readout, choice = M.fit_readout(x, y, dx, dy, np.repeat([0, 1], 20), self.cfg)
        np.testing.assert_allclose(readout['mean'], x.mean(0))
        prediction = ((dx-readout['mean'])/readout['scale'])@readout['weight']+readout['intercept']
        self.assertLess(np.mean(abs(prediction-dy)), .05)
        self.assertEqual(len(choice['choices']), 5)

    def test_roundtrip_tamper_detection_and_no_prediction_clipping(self):
        model = constant_model(self.cfg)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'model'
            model.save(path)
            restored = M.SpatialYaw.load(path)
            np.testing.assert_array_equal(model.predict_features(features())[0], restored.predict_features(features())[0])
            self.assertEqual(float(restored.predict_features(features())[0][0]), 3.)
            self.assertEqual(model.model_sha256, restored.model_sha256)
            metadata = json.loads((path/'model.json').read_text())
            metadata['config']['frame_interval_s'] = .1
            (path/'model.json').write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                M.SpatialYaw.load(path)

    def test_native_time_alignment_null_invalid_and_signature_rejection(self):
        model = constant_model(self.cfg)
        rates = np.zeros((32, 9, 28))
        signature = M.input_signature(self.cfg)
        result = model.step(rates, 24, .104, signature)
        self.assertFalse(result['valid'])
        self.assertIsNone(result['yaw_rate_deg_s'])
        self.assertIsNone(result['yaw_delta_deg'])
        self.assertEqual((result['source_start_frame'], result['source_end_frame']), (16, 24))
        self.assertEqual((result['interval_start_frame'], result['interval_end_frame']), (19, 21))
        self.assertAlmostEqual(result['interval_start_time_s'], 19*.104)
        self.assertAlmostEqual(result['interval_end_time_s'], 21*.104)
        self.assertEqual(result['available_after_frame'], 24)
        warm = model.step(rates, 3, .104, signature)
        self.assertEqual(warm['reason'], 'warmup')
        self.assertIsNone(warm['interval_start_frame'])
        with self.assertRaises(ValueError):
            model.step(rates, 24, .1, signature)
        changed = json.loads(json.dumps(signature))
        changed['sampling_positions'][0][0][0] += 1
        with self.assertRaises(ValueError):
            model.step(rates, 24, .104, changed)
        rates[0, 0, 0] = -1
        with self.assertRaises(ValueError):
            model.step(rates, 24, .104, signature)


if __name__ == '__main__':
    unittest.main()
