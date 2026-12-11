"""Causal embedding, separated schedules and normalized-kernel checks."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_temporal_information_probe_v01.py'
SPEC=importlib.util.spec_from_file_location('temporal_probe',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)
np=MODULE.np


class TemporalInformationTests(unittest.TestCase):
    def test_history_never_uses_future_response(self):
        x=np.arange(76*3).reshape(76,3).astype(float);a=MODULE.designs(x)
        changed=x.copy();changed[11:]+=10000;b=MODULE.designs(changed)
        for key in a:np.testing.assert_array_equal(a[key][:7],b[key][:7])
        np.testing.assert_array_equal(a['history_concat5'][0],np.concatenate([x[4],x[3],x[2],x[1],x[0]]))

    def test_splits_have_disjoint_instances_and_nonidentical_schedules(self):
        specs=MODULE.make_specs();self.assertEqual(len(specs),30)
        seeds={split:{s['seed'] for s in specs if s['split']==split} for split in ['train','dev','test']}
        self.assertFalse(seeds['train']&seeds['dev']);self.assertFalse(seeds['train']&seeds['test']);self.assertFalse(seeds['dev']&seeds['test'])
        self.assertGreater(len({tuple(s['rate_intervals']) for s in specs}),20)
        for s in specs:self.assertLessEqual(max(abs(r) for r in s['rate_intervals']),2.)

    def test_repeating_current_features_does_not_add_kernel_information(self):
        z=np.random.default_rng(9).normal(size=(20,7));repeat=np.tile(z,(1,5))
        np.testing.assert_allclose(repeat@repeat.T/5,z@z.T,atol=1e-12)

    def test_features_are_finite_for_zero_response(self):
        feature,analytic=MODULE.response_features(np.zeros((32,9,28)),MODULE.RateConstraints())
        self.assertEqual(feature.shape,(1408,));self.assertTrue(np.isfinite(feature).all());self.assertIsNone(analytic)


if __name__=='__main__':unittest.main()
