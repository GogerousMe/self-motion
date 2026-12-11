import unittest
from mstd.relative_yaw import intervals,nonoverlapping,compose_segments

class YawInterfaceTests(unittest.TestCase):
    def rows(self,n=12):return [dict(frame=i,valid=i>=4,yaw_delta_deg=.416,yaw_rate_deg_s=1.,duration_s=.416) for i in range(n)]
    def test_endpoints_sign_and_no_truth_passthrough(self):
        raw=self.rows();raw[4]['GT_heading']=99
        r=intervals(raw,window_frames=4,frame_ms=104)[4]
        self.assertEqual((r['start_frame'],r['end_frame']),(0,4));self.assertEqual(r['yaw_delta_deg'],.416);self.assertNotIn('GT_heading',r);self.assertIsNone(r['processing_latency_s'])
    def test_blocks_do_not_sum_overlaps_and_keep_tail(self):
        allrows=intervals(self.rows(),window_frames=4,frame_ms=104);b=nonoverlapping(allrows,window_frames=4)
        self.assertEqual([(r['start_frame'],r['end_frame']) for r in b['blocks']],[(0,4),(4,8)])
        self.assertEqual(compose_segments(b['blocks'])[0]['yaw_delta_deg'],.832)
        self.assertEqual(b['unestimated_tail']['end_frame'],11)
    def test_invalid_is_not_zero_and_breaks_composition(self):
        raw=self.rows(17);raw[8]['valid']=False
        b=nonoverlapping(intervals(raw,window_frames=4,frame_ms=104),window_frames=4)
        self.assertIsNone(b['blocks'][1]['yaw_delta_deg']);s=compose_segments(b['blocks'])
        self.assertEqual([(r['start_frame'],r['end_frame']) for r in s],[(0,4),(8,16)])
    def test_bad_timing_frame_order_and_nonfinite(self):
        raw=self.rows();raw[4]['duration_s']=.1
        with self.assertRaises(ValueError):intervals(raw,window_frames=4,frame_ms=104)
        raw=self.rows();raw[5]['frame']=6
        with self.assertRaises(ValueError):intervals(raw,window_frames=4,frame_ms=104)
        raw=self.rows();raw[4]['yaw_delta_deg']=float('nan')
        with self.assertRaises(ValueError):intervals(raw,window_frames=4,frame_ms=104)
    def test_sliding_rows_cannot_be_composed_directly(self):
        rows=intervals(self.rows(),window_frames=4,frame_ms=104)
        with self.assertRaises(ValueError):compose_segments(rows[4:])

if __name__=='__main__':unittest.main()
