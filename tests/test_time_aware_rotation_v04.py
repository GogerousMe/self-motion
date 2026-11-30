import json
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from prototypes.time_aware_rotation_v04 import estimate_at, symmetric_rotation_pixels
CFG=json.loads((ROOT/'configs/prototypes/time_aware_rotation_v04.json').read_text())

class ThreeStateTests(unittest.TestCase):
    def rows(self,slope=0):
        return [dict(frame=i,valid=i>=4,yaw_rate_deg_s=.4+slope*(i-2)*.104,jackknife_span_deg=.04,method='essential') for i in range(50)]
    def test_complete_steady_keeps_median(self):
        r=estimate_at(self.rows(),30,26,CFG)
        self.assertEqual(r['state'],'steady');self.assertEqual(r['yaw_rate_deg_s'],.4)
    def test_trusted_linear_aligns_median(self):
        r=estimate_at(self.rows(3),30,26,CFG)
        self.assertEqual(r['state'],'changing');self.assertAlmostEqual(r['yaw_rate_deg_s'],.4+3*26*.104)
        self.assertEqual(r['target_pixel_window_frames'],[25.,27.])
    def test_missing_uses_long_trend_and_recent_level(self):
        rows=self.rows(.8/(9*.104))
        rows[28]['valid']=False;rows[29]['valid']=False
        r=estimate_at(rows,30,26,CFG)
        self.assertTrue(r['valid']);self.assertEqual(r['state'],'changing');self.assertAlmostEqual(r['yaw_rate_deg_s'],.4+.8/(9*.104)*26*.104)
    def test_long_gap_no_extrapolation(self):
        rows=self.rows(3)
        for r in rows[24:]:r['valid']=False
        self.assertFalse(estimate_at(rows,30,26,CFG)['valid'])
    def test_no_future_and_mirror(self):
        rows=self.rows(3);a=estimate_at(rows,30,26,CFG)
        for r in rows[30:]:r['yaw_rate_deg_s']=9999
        self.assertEqual(a,estimate_at(rows,30,26,CFG))
        mirror=estimate_at([dict(r,yaw_rate_deg_s=-r['yaw_rate_deg_s']) for r in self.rows(3)],30,26,CFG)
        self.assertAlmostEqual(mirror['yaw_rate_deg_s'],-a['yaw_rate_deg_s'])
    def test_interval_projection_kept(self):
        from prototypes.time_aware_rotation_v02 import symmetric_rotation_pixels as old
        import numpy as np
        r=estimate_at(self.rows(3),30,26,CFG);k=dict(fx_px=45,fy_px=45,cx_px=39.5,cy_px=23.5)
        np.testing.assert_array_equal(symmetric_rotation_pixels(80,48,k,r,104),old(80,48,k,r,104))

if __name__=='__main__':unittest.main()
