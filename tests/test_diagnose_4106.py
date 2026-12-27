import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from diagnose_4106 import np,delays,hybrid,integrate,decode
from prototypes.mstd_radial_4102 import YAW
from collect_continuous_v01 import plan

class DiagnosticTest(unittest.TestCase):
    def test_stability(self):
        self.assertEqual(delays(np.array([.3,.1,.31,0,0,0,0,0]),0),(26,78,6))
        self.assertEqual(delays(np.array([-.3,0,0,0,0]),-1),(0,'miss',1))

    def test_local_history(self):
        rows = np.array([(12,j) for j in range(16,225)])
        raw = np.tile(np.exp(-(YAW+1)**2),(len(rows),1))
        alt = raw[:,::-1]
        y = hybrid(raw,alt,rows)
        mask = (rows[:,1]>=101)&(rows[:,1]<141)
        expected = decode(integrate(np.where(mask[:,None],alt,raw),rows))
        np.testing.assert_allclose(y[mask],expected[mask])

    def test_protocol(self):
        p = plan()
        self.assertEqual((p['frames'],p['outputs'],p['dt_ms']),(2685,2269,26))
        for case in p['cases']:
            for j,row in enumerate(case['poses']):
                self.assertEqual(row['time_ms'],26*j)
                self.assertTrue(0<=row['distance_m']<=85.8)
