"""Kernel intervention parity and observable/unobservable input checks."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_observability_moment_check_v01.py'
SPEC=importlib.util.spec_from_file_location('moment_check',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)
np=MODULE.np


class MomentCheckTests(unittest.TestCase):
    def test_lower_moments_removed_without_leading_gain_change(self):
        reference=MODULE.moment_reference_kernels();t=np.arange(-4,5)
        for order in [2,3]:
            original=MODULE.temporal_kernel(order,9)
            for power in range(order):self.assertAlmostEqual(float(np.sum(reference[order]*t**power)),0,places=10)
            self.assertAlmostEqual(float(np.sum(reference[order]*t**order)),float(np.sum(original*t**order)),places=10)
        np.testing.assert_array_equal(reference[1],MODULE.temporal_kernel(1,9))

    def test_unchanged_offline_kernels_match_frozen_linear_stage(self):
        from neural_yaw_reliability_filter_audit_v01 import fixture
        model=MODULE.MotionEnergyV1(160,48,.104)
        for p in range(12):result=model.step(fixture('right_030',p)[0],p*.104,return_stages=True)
        _,linear=MODULE.reference_rates(model,{o:MODULE.temporal_kernel(o,9) for o in range(4)})
        np.testing.assert_allclose(linear,result['linear'],atol=2e-6,rtol=1e-5)

    def test_brightness_rejected_and_rich_motion_retained(self):
        from neural_yaw_reliability_filter_audit_v01 import fixture
        solver=MODULE.RateConstraints()
        for case,expected in [('linear_brightness',False),('right_030',True)]:
            model=MODULE.MotionEnergyV1(160,48,.104)
            for p in range(12):raw=model.step(fixture(case,p)[0],p*.104)
            result=MODULE.protection(raw,solver)
            self.assertEqual(result['valid'],expected)
            if not expected:self.assertIsNone(result['yaw_rate_deg_s'])


if __name__=='__main__':unittest.main()
