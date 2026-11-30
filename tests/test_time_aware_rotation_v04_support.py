"""Guard against stale long trends and sign asymmetry under noisy missing data."""
import json,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from prototypes.time_aware_rotation_v04 import estimate_at
CFG=json.loads((ROOT/'configs/prototypes/time_aware_rotation_v04.json').read_text())

class TrendSupportTests(unittest.TestCase):
    def test_long_trend_does_not_extend_into_clean_plateau(self):
        rows=[dict(frame=i,valid=i>=4,yaw_rate_deg_s=(i-2)*.2 if i<25 else 5.,jackknife_span_deg=.04,method='essential') for i in range(50)]
        result=estimate_at(rows,32,28,CFG)
        self.assertEqual(result['state'],'steady');self.assertEqual(result['yaw_rate_deg_s'],5.)

    def test_noisy_missing_mirrors_and_bounded_sources(self):
        for seed in range(8):
            rng=np.random.default_rng(91000+seed)
            rows=[dict(frame=i,valid=i>=4 and rng.random()>.15,yaw_rate_deg_s=np.sin(i*.2)+rng.normal(0,.12),jackknife_span_deg=.04,method='essential') for i in range(60)]
            reflected=[dict(r,yaw_rate_deg_s=-r['yaw_rate_deg_s']) for r in rows]
            for p in range(20,50):
                a=estimate_at(rows,p,p-4,CFG);b=estimate_at(reflected,p,p-4,CFG)
                self.assertEqual(a['state'],b['state']);self.assertEqual(a['valid'],b['valid'])
                if a['valid']:
                    self.assertAlmostEqual(a['yaw_rate_deg_s'],-b['yaw_rate_deg_s'],places=10)
                    self.assertLessEqual(max(a['source_frames']+a['trend_source_frames']),p-1)
                    self.assertLessEqual(len(a['source_frames']),5);self.assertLessEqual(len(a['trend_source_frames']),9)

if __name__=='__main__':unittest.main()
