import unittest
from collect_airsim_heading import route_id
class RouteIdentityTests(unittest.TestCase):
    def test_original_name_and_new_identity(self):
        self.assertEqual(route_id({}),'airsimnh_road180')
        self.assertEqual(route_id(dict(route_id='airsimnh_road090')),'airsimnh_road090')
    def test_rejects_escape_or_ambiguous_names(self):
        for value in ['../road','road/name','Road090','',None]:
            with self.assertRaises(ValueError):route_id(dict(route_id=value))
if __name__=='__main__':unittest.main()
