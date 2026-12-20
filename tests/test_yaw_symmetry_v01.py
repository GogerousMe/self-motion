import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_symmetry_v01 import specifications,X,Y,np,MIRROR,paired
from report_yaw_symmetry_v01 import sym_control, strict
from yaw_population_joint_v02 import U,V


class SymmetryTests(unittest.TestCase):
    def test_mirrored_weights(self):
        rng = np.random.default_rng(4)
        f = rng.normal(size=(32,2))
        w = rng.uniform(.05,1,32)
        # Final pair weights are equal in paired(), but their total depends on
        # how the original quality aligns with the local residuals.
        self.assertAlmostEqual(strict(f,w),strict(f,w[MIRROR]))
        self.assertAlmostEqual(strict(f,w),-strict(f[MIRROR]*[-1,1],w))
        self.assertAlmostEqual(paired(f,w),-paired(f[MIRROR]*[-1,1],w[MIRROR]))

    def test_true_asymmetry_preserved(self):
        field = np.column_stack((X,Y))*np.linspace(.1,.2,32)[:,None]
        w = np.ones(32)
        def read(f):
            return sym_control(dict(flow=f,truth=field,quality=w))
        changed = field.copy()
        changed[:,1] += X*Y
        self.assertAlmostEqual(read(changed),read(field))

    def test_ideal_motion(self):
        f = np.column_stack((U-.15+.08*X,V+.08*Y))
        self.assertAlmostEqual(paired(f,np.linspace(.1,1,32)),1.)
        with self.assertRaises(ValueError):
            paired(f,np.zeros(32))

    def test_manifest(self):
        specs = specifications()
        self.assertEqual(len({s['name'] for s in specs}),88)
        for s in specs:
            self.assertAlmostEqual(np.hypot(s['tx'],s['tz']),s['speed'])
