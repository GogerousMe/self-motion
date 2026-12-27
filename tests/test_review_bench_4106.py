import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from review_bench_4106 import np,score,ROWS,CASE_INDEX

class ReviewTest(unittest.TestCase):
    def test_thresholds_gaps_and_sign(self):
        n = len(ROWS)
        g = np.zeros(n)
        w = np.zeros(n)
        valid = np.ones(n,bool)
        g[0:3] = -1
        w[:6] = [.3,-.3,-.29,.3,-.3,.5]
        valid[4] = False
        m = np.arange(n)<6
        row = score(180,'fixture','native','all',m,(w,w,valid),g,g)
        self.assertEqual((row['valid'],row['turn_n'],row['hits'],row['opposite']),(5,3,1,1))
        self.assertEqual((row['alarms'],row['longest_ms']),(2,26))

    def test_runs_do_not_cross_sequence(self):
        w = np.ones(len(ROWS))
        g = np.zeros_like(w)
        m = CASE_INDEX<2
        r = score(180,'fixture','native','all',m,(w,w,m),g,g)
        self.assertEqual(r['longest_ms'],161*26)
        self.assertEqual(r['alarms'],322)
