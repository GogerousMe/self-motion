"""Pin second-road protocol before acquisition; no AirSim connection."""
import json
from pathlib import Path
import unittest
from collect_airsim_heading import route_id

ROOT=Path(__file__).resolve().parents[1]

class Speed30RouteProtocolTests(unittest.TestCase):
    def load_route(self,token):
        return json.loads((ROOT/f'configs/airsim/airsimnh_road{token}_heading_v01.json').read_text(encoding='utf-8-sig'))

    def test_same_speed_protocol_with_separate_road_identity(self):
        a=self.load_route('090_s30kmh');b=self.load_route('180_s30kmh')
        allowed={'route_id','candidate_label','road_yaw_deg','notes'}
        self.assertEqual({k:v for k,v in a.items() if k not in allowed},{k:v for k,v in b.items() if k not in allowed})
        self.assertEqual(route_id(b),'airsimnh_road180_s30kmh')
        self.assertEqual(b['candidate_label'],'direction_180')
        self.assertEqual(b['road_yaw_deg'],180.)
        self.assertAlmostEqual((b['frames']-1)*b['frame_ms']/1000*b['speed_mps'],85.8)

    def test_original_anchor_and_camera_protocol_preserved(self):
        original=self.load_route('180');new=self.load_route('180_s30kmh')
        for key in ['source_survey','source_child','source_summary_sha256','settings','settings_sha256','candidate_label','road_yaw_deg','height_m','frame_ms','frames','warmup_frames','heading_degrees','static_control_heading_degrees','settle_s','surface_height_tolerance_m']:
            self.assertEqual(original[key],new[key],key)
        self.assertEqual(new['probe_samples'],31)

if __name__=='__main__':unittest.main()
