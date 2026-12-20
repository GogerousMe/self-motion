import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_scales_v01 import specifications,reference,readout,np,estimate
from yaw_joint_direction_v01 import DESIGN


class DepthScaleTests(unittest.TestCase):
    def test_unit_and_mixed_depth(self):
        rng = np.random.default_rng(1024)
        q = rng.uniform(.05,1,32)
        f = rng.normal(size=(32,2))
        self.assertAlmostEqual(readout(f,q)[0],estimate(f,q,'open')[0])
        inv = np.where(np.arange(32)%2,.1,.25)
        a = DESIGN.copy()
        a[:,1:] *= np.tile(inv,2)[:,None]
        for yaw in (0.,-.35,.35):
            flow = (a@[yaw,.17,.61]).reshape(2,32).T
            for factor in (1,10):
                self.assertAlmostEqual(readout(flow,q,inv*factor)[0],yaw)

    def test_neural_scale_never_receives_depth(self):
        f,q = np.zeros((32,2)),np.ones(32)
        with self.assertRaises(ValueError):
            readout(f,q,q,True)
        with self.assertRaises(ValueError):
            readout(f,q,np.zeros(32))
        yaw,rho = readout(f,q,learn=True)
        np.testing.assert_array_equal(rho,q)
        self.assertEqual(yaw,0)

    def test_partition_and_forward_projection(self):
        specs = specifications()
        self.assertEqual(len({s['name'] for s in specs}),108)
        self.assertEqual(len({s['seed'] for s in specs}),9)
        for spec in specs:
            if spec['mode']!='forward_only':
                continue
            labels,flow,inv = reference(spec,28)
            self.assertEqual(set(labels),{'near','far','edge'})
            self.assertAlmostEqual(inv.mean(),1.)
            self.assertAlmostEqual(inv[labels=='near'].mean()/inv[labels=='far'].mean(),2.5)
            self.assertLess(abs(readout(flow,np.ones(32),inv)[0]),1e-5)
