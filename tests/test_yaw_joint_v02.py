import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_joint_v02 import specifications, CENTER, joint, np
from yaw_population_joint_v02 import U,V


class JointTests(unittest.TestCase):
    def test_pairing(self):
        specs = specifications()
        self.assertEqual(len({s['name'] for s in specs}),60)
        for group in {s['group'] for s in specs}:
            a = [s for s in specs if s['group']==group]
            self.assertEqual(len({(s['tx'],s['rate']) for s in a}),15)
            self.assertEqual(len({s['seed'] for s in a}),1)
            self.assertTrue(all(s['angles_deg'][CENTER]==0. for s in a))

    def test_components(self):
        for tx in (-.2,0,.2):
            for yaw in (-2,-.5,0,.5,2):
                flow = np.column_stack((U*yaw-tx,V*yaw))
                np.testing.assert_allclose(joint(flow,np.linspace(.05,1,32)),[yaw,tx],atol=1e-10)

    def test_invalid_support(self):
        with self.assertRaises(ValueError):
            joint(np.zeros((32,2)),np.zeros(32))
