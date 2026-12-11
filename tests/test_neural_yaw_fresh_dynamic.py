"""Fixed time-label, recovery and gap-aware accumulation checks."""
import importlib.util
from pathlib import Path
import unittest

SOURCE=Path(__file__).resolve().parents[1]/'tools/prototypes/neural_yaw_fresh_dynamic_check_v01.py'
SPEC=importlib.util.spec_from_file_location('dynamic_check',SOURCE)
MODULE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MODULE)
np=MODULE.np


class FreshDynamicTests(unittest.TestCase):
    def test_labels_follow_declared_intervals_and_speed_limit(self):
        rates,angles=MODULE.trajectory(2.,3.)
        self.assertLessEqual(float(abs(rates).max()),2.)
        self.assertAlmostEqual(angles[20],3.)
        for endpoint,expected in [(25,2.),(37,0.),(49,-2.),(61,2.),(73,0.)]:
            self.assertAlmostEqual(MODULE.interval_gt(angles,endpoint),expected)
        self.assertAlmostEqual(MODULE.interval_gt(angles,24),1.)

    def test_recovery_does_not_drop_invalid_frames(self):
        rows=[dict(valid=i>=4,rate=0.,gt=0.) for i in range(12)]
        self.assertEqual(MODULE.recovery(rows,0),4)
        self.assertIsNone(MODULE.recovery([dict(valid=False,rate=None,gt=0.)]*12,0))

    def test_cumulative_error_does_not_bridge_gap(self):
        rows=[dict(frame=i,valid=i!=40,rate=.1 if i!=40 else None,gt=0.,rich_support=True,blank_support=False,zero_control=True) for i in range(96)]
        result=MODULE.score(rows)['nonoverlap']
        self.assertEqual(result['missing_blocks'],1)
        self.assertEqual(result['valid_segments'],2)
        self.assertAlmostEqual(result['max_valid_segment_prefix_error_deg'],27*.1*2*MODULE.DT)


if __name__=='__main__':unittest.main()
