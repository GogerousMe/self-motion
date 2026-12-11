"""Safeguards for weighting and finite-support filter localization."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py'
SPEC=importlib.util.spec_from_file_location('filter_audit',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)
np=MODULE.np


class FilterAuditTests(unittest.TestCase):
    def test_full_support_eliminates_truncated_moment_leakage(self):
        short=MODULE.temporal_kernel(2,9);full=MODULE.temporal_kernel(2,13)
        self.assertGreater(abs(short.sum()),1e-4)
        self.assertLess(abs(full.sum()),1e-7)
        self.assertGreater(abs(np.sum(MODULE.temporal_kernel(3,9)*np.arange(-4,5))),.01)
        self.assertLess(abs(np.sum(MODULE.temporal_kernel(3,13)*np.arange(-6,7))),1e-7)

    def test_equal_weights_reproduce_unweighted_huber(self):
        rng=np.random.default_rng(17);flow=rng.normal(0,.05,(32,2))
        expected=MODULE.solve(flow,robust=True)['yaw_rate_deg_s']
        self.assertAlmostEqual(MODULE.weighted_solve(flow,np.ones(32)),expected,places=10)

    def test_quality_is_bounded_without_rejecting_locations(self):
        q=dict(ratio=np.array([0.,.5,.25]),residual=np.array([0.,0.,.1]))
        w=MODULE.quality_weights(q)
        self.assertTrue(np.all(w>=.05));self.assertTrue(np.all(w<=1.))
        self.assertEqual(w[1],1.)


if __name__=='__main__':unittest.main()
