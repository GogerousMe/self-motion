import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_transition_v01 import specifications, PAIRS, DT, EVENT, N, np


class TimingTests(unittest.TestCase):
    def test_center_and_plateaus(self):
        specs = specifications()
        self.assertEqual(len({s['name'] for s in specs}),24)
        for s in specs:
            a = np.array(s['angles_deg'])
            self.assertEqual(len(a),N)
            self.assertEqual(a[EVENT],0)
            pre,post = PAIRS[s['mode']]
            np.testing.assert_allclose(np.diff(a[:EVENT+1])/DT,1.25*pre)
            np.testing.assert_allclose(np.diff(a[EVENT:])/DT,1.25*post)
            self.assertAlmostEqual((a[EVENT+1]-a[EVENT-1])/(2*DT),.625*(pre+post))

    def test_matched_seed(self):
        specs = specifications()
        for g in {s['group'] for s in specs}:
            self.assertEqual(len({s['seed'] for s in specs if s['group']==g}),1)
