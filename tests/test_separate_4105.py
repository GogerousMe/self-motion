import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from run_separate_4105 import METHODS,crossed,groups,np

class SeparationTest(unittest.TestCase):
    def setUp(self):
        self.pairs = {key:(np.array([[[float(i),1],[0,1]]]),np.array([[i+1.,2.]]))
                      for i,key in enumerate(METHODS)}

    def test_frozen_post_speed_mass(self):
        outputs = {(v,a):(f,w) for v,a,f,w in crossed(self.pairs,True)}
        self.assertEqual(len(outputs),9)
        for v in METHODS:
            for a in METHODS:
                f,w = outputs[v,a]
                np.testing.assert_array_equal(f,self.pairs[v][0])
                np.testing.assert_array_equal(w,outputs['energy',a][1])
                self.assertAlmostEqual(w.sum(),1.)
        self.assertFalse(np.array_equal(outputs['peer','peer'][1],outputs['peer','full'][1]))

    def test_common_support(self):
        self.pairs['energy'][1][0,0] = 0
        for v,a,f,w in crossed(self.pairs,False):
            self.assertEqual(w[0,0],0)
        self.pairs['full'][1][0,1] = 0
        with self.assertRaises(ValueError):
            list(crossed(self.pairs,True))

    def test_partition(self):
        g = groups()
        parts = [g[k] for k in ('before','accelerate','cruise','decelerate','after')]
        np.testing.assert_array_equal(sum(parts),g['start_stop'])
        self.assertEqual([int(x.sum()) for x in parts],[24,100,40,100,25])
