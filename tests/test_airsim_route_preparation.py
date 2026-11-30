import unittest
from prepare_airsim_heading_stimuli import route_name
class RoutePreparationTests(unittest.TestCase):
    def test_original_helper_and_two_explicit_routes(self):
        self.assertEqual(route_name({}),'airsimnh_road180')
        self.assertEqual(route_name(dict(road_yaw_deg=180)),'airsimnh_road180')
        self.assertEqual(route_name(dict(route_id='airsimnh_road090',road_yaw_deg=90)),'airsimnh_road090')
    def test_wrong_identity_and_yaw_rejected(self):
        for r in [dict(route_id='airsimnh_road090',road_yaw_deg=180),dict(route_id='../x',road_yaw_deg=90),dict(route_id='airsimnh_road090')]:
            with self.assertRaises(ValueError):route_name(r)
    def test_speed_variant(self):
        self.assertEqual(route_name(dict(route_id='airsimnh_road090_s30kmh',road_yaw_deg=90,speed_mps=30/3.6)),'airsimnh_road090_s30kmh')
        for speed in [3,30]:
            with self.assertRaises(ValueError):route_name(dict(route_id='airsimnh_road090_s30kmh',road_yaw_deg=90,speed_mps=speed))
    def test_second_road_speed_variant(self):
        self.assertEqual(route_name(dict(route_id='airsimnh_road180_s30kmh',road_yaw_deg=180,speed_mps=30/3.6)),'airsimnh_road180_s30kmh')
        for r in [dict(route_id='airsimnh_road180_s30kmh',road_yaw_deg=90,speed_mps=30/3.6),dict(route_id='airsimnh_road180_s30kmh',road_yaw_deg=180,speed_mps=3),dict(route_id='airsimnh_road180_s30kmh',road_yaw_deg=180)]:
            with self.assertRaises(ValueError):route_name(r)
if __name__=='__main__':unittest.main()
