"""Frozen local-equation parity, causal guard and explicit output semantics."""
import importlib.util
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_analytic_repair_v01.py'
SPEC = importlib.util.spec_from_file_location('analytic_repair', SOURCE)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
np = M.np


def moving_patch(u=.15, v=.07):
    from mstd.v1_tensor_probe import steering_matrix
    rng = np.random.default_rng(19)
    wave1 = np.array([1.**x*0.**y*(-u)**t for x, y, t in M.EXPONENTS])
    wave2 = np.array([0.**x*1.**y*(-v)**t for x, y, t in M.EXPONENTS])
    tensor = rng.uniform(.2, 1, (288, 1))*wave1+rng.uniform(.2, 1, (288, 1))*wave2
    return ((tensor@steering_matrix().T)**2).reshape(32, 9, 28)


class AnalyticRepairTests(unittest.TestCase):
    def test_local_velocity_and_old_feature_equations_match(self):
        from neural_yaw_temporal_information_probe_v01 import response_features
        patch = moving_patch()
        flow, mask, q, _, _ = M.local_measurement(patch, M.RateConstraints())
        feature, original = response_features(patch, M.RateConstraints())
        physical = feature[896:].reshape(32, 16)
        self.assertTrue(M.enough(mask))
        np.testing.assert_allclose(flow, np.tile([.15, .07], (32, 1)), atol=2e-6)
        np.testing.assert_array_equal(flow, physical[:, 6:8])
        np.testing.assert_array_equal(q['ratio'], physical[:, 8])
        self.assertAlmostEqual(M.weighted_solve(flow, mask.astype(float)), original, places=12)

    def test_quality_rule_is_reused_and_cannot_create_support(self):
        q = dict(ratio=np.array([.5, .1, .5]), residual=np.array([0., 0., .1]))
        np.testing.assert_allclose(M.quality_weights(q), [1, .2, 1/11])
        model = M.AnalyticRepair()
        result = model.step(np.zeros((32, 9, 28)), 24, .104, M.input_signature(model.config))
        for value in result['methods'].values():
            self.assertFalse(value['valid'])
            self.assertIsNone(value['yaw_rate_deg_s'])
            self.assertIsNone(value['trusted'])

    def test_timing_and_unqualified_trust_are_explicit(self):
        model = M.AnalyticRepair()
        r = model.step(moving_patch(), 24, .104, M.input_signature(model.config))
        self.assertEqual((r['interval_start_frame'], r['interval_end_frame']), (19, 21))
        self.assertEqual((r['source_start_frame'], r['source_end_frame']), (16, 24))
        self.assertTrue(r['methods']['base']['valid'])
        for value in r['methods'].values():
            if value['valid']:
                self.assertAlmostEqual(value['yaw_delta_deg'], value['yaw_rate_deg_s']*.208)
            self.assertIsNone(value['trusted'])

    def test_guard_is_causal_and_rejects_frame_gaps(self):
        a, b = M.AnalyticRepair(), M.AnalyticRepair()
        sig = M.input_signature(a.config)
        patch = moving_patch()
        for frame in range(20, 25):
            ra, rb = a.step(patch, frame, .104, sig), b.step(patch, frame, .104, sig)
            self.assertEqual(ra, rb)
        jump = a.step(patch*4, 25, .104, sig)
        self.assertFalse(jump['methods']['instant']['valid'])
        self.assertEqual(jump['methods']['instant']['reason'], 'response_transition')
        gap = b.step(patch, 27, .104, sig)
        self.assertEqual(gap['methods']['instant']['reason'], 'discontinuous_stream')

    def test_signature_and_invalid_rate_inputs_rejected(self):
        model = M.AnalyticRepair()
        patch = moving_patch()
        sig = M.input_signature(model.config)
        with self.assertRaises(ValueError):
            model.step(patch, 24, .05, sig)
        patch[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.step(patch, 24, .104, sig)

    def test_offline_tags_oracle_and_recovery_censoring(self):
        source = SOURCE.parents[1]/'audit_neural_yaw_analytic_repair_v01.py'
        spec = importlib.util.spec_from_file_location('repair_audit', source)
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        scene = dict(angles_deg=[0.]*96, rate_intervals=[0.]*95, layout='plane6', tx=.12, loss_frames=None)
        self.assertEqual(audit.source_class(scene, 24), 'visible_rich_steady')
        flow = audit.oracle_field(scene, 24)
        np.testing.assert_allclose(flow, np.tile([-audit.FX*.12*.104/6, 0.], (32, 1)), atol=1e-12)
        scene['rate_intervals'][20] = 1
        self.assertEqual(audit.source_class(scene, 24), 'visible_rich_transition')
        scene['loss_frames'] = [25, 30]
        self.assertEqual(audit.source_class(scene, 33), 'unobservable_target')
        self.assertEqual(audit.source_class(scene, 36), 'visible_mixed_history')
        scene['rate_intervals'] = [0.]*34+[1.]*61
        rows = [dict(frame=p, gt=0., methods={'base': dict(valid=True, yaw_rate_deg_s=0.)}) for p in range(24, 96)]
        recovered = audit.recovery(scene, rows, 'base')
        self.assertEqual(recovered['stop_exclusive'], 38)
        self.assertIsNone(recovered['accurate_delay_frames'])  # cannot use later event's accuracy


if __name__ == '__main__':
    unittest.main()
