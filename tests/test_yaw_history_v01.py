import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_history_v01 import History,features,np


class HistoryTests(unittest.TestCase):
    def test_window(self):
        np.testing.assert_array_equal(features(np.zeros((5,32,2))),np.zeros(9))
        for n in (4,6):
            with self.assertRaises(ValueError):
                features(np.zeros((n,32,2)))

    def test_mirror_and_distance(self):
        x = np.ones((3,9))
        probe = History(x,['stop']*3,[1.]*3)
        self.assertEqual(probe.predict(x[0]),('stop',.6))
        self.assertEqual(probe.predict(-x[0]),('stop',-.6))
        self.assertEqual(probe.predict(x[0]*3),('steady',0.))

    def test_no_majority(self):
        x = np.ones((3,9))
        probe = History(x,['start','stop','reverse'],[.3]*3)
        self.assertEqual(probe.predict(x[0]),('steady',0.))
