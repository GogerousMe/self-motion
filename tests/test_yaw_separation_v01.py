import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_yaw_separation_v01 import np, separate
from yaw_separation_v01 import X,Y,C


class SeparationTests(unittest.TestCase):
    def test_known_components(self):
        rho = np.linspace(.5,1.5,32)
        depth = np.repeat(rho[:,None],9,axis=1)
        k = np.tan(np.deg2rad(20))
        for rate,shift in ((1.,0.),(-1.5,.2),(0.,-.2)):
            field = np.column_stack((shift*rho*(1-k*X)-rate*C*(1+X*X),
                                     -shift*rho*k*Y-rate*C*X*Y))
            args = (field,np.ones(32),np.linspace(.2,1,32),depth)
            free = separate(*args,False)
            locked = separate(*args,True)
            np.testing.assert_allclose(free[:2],[rate,shift],atol=1e-7)
            self.assertEqual(locked[1:],(0.,0.))
            if not shift:
                self.assertAlmostEqual(locked[0],rate)
