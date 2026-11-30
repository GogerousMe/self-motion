import unittest
import numpy as np
from mstd.localization import motion_reference, direction_samples, direction_summary, rate_activity, sample_field, projected_activity


class LocalizationTests(unittest.TestCase):
    def test_reference_uses_previous_point_displacement_at_current_location(self):
        truth = [dict(sparse_flow_to_next_frame=[dict(id=2,u_px=8,v_px=8,du_px=1,dv_px=0)]),
                 dict(sparse_flow_to_next_frame=[dict(id=2,u_px=9,v_px=8,du_px=4,dv_px=3)])]
        positions, flow, moving = motion_reference(dict(kind='cloud'), truth, 1, 20, 20)
        np.testing.assert_array_equal(positions, [[9, 8]])
        np.testing.assert_array_equal(flow, [[1, 0]])
        self.assertTrue(moving.all())

    def test_bad_point_correspondence_is_rejected(self):
        truth = [dict(sparse_flow_to_next_frame=[dict(id=2,u_px=8,v_px=8,du_px=1,dv_px=0)]),
                 dict(sparse_flow_to_next_frame=[dict(id=2,u_px=10,v_px=8,du_px=4,dv_px=3)])]
        with self.assertRaises(ValueError):
            motion_reference(dict(kind='cloud'), truth, 1, 20, 20)

    def test_static_has_false_motion_score_and_undefined_direction(self):
        rates = np.zeros((8,20,20));rates[0] = 20
        positions, flow, moving = motion_reference(dict(kind='static'),
            [dict(displacement_to_current_px=[0,0])], 0, 20, 20)
        score = direction_summary([direction_samples(rate_activity(rates), np.arange(8)*np.pi/4,
                                                      positions, flow, moving)])
        self.assertIsNone(score['direction_mae_deg'])
        self.assertEqual(score['static_false_motion_fraction'], 1)

    def test_silence_reduces_coverage(self):
        activity = np.zeros((8,20,20))
        result = direction_summary([direction_samples(activity, np.arange(8)*np.pi/4,
                    np.array([[8,8]]), np.array([[1,0]]), np.array([True]))])
        self.assertEqual(result['direction_coverage'], 0)
        self.assertIsNone(result['direction_mae_deg'])

    def test_bilinear_pixel_center_sampling(self):
        values = np.arange(9).reshape(3,3)
        np.testing.assert_allclose(sample_field(values, [[.5,.5],[2,2]]), [2,8])

    def test_subthreshold_motion_is_excluded_from_static_false_positive(self):
        activity = np.zeros((8,20,20));activity[0] = .9
        sample = direction_samples(activity,np.arange(8)*np.pi/4,np.array([[8,8]]),
                                   np.array([[.01,0]]),np.array([False]))
        summary = direction_summary([sample])
        self.assertEqual(summary['static_samples'],0)
        self.assertIsNone(summary['static_false_motion_fraction'])

    def test_scale_pair_uses_common_pixel_center_grid_and_angular_motion_cutoff(self):
        low = motion_reference(dict(kind='translation',phase=2),
              [dict(displacement_to_current_px=[.08,0])],0,160,48)
        high = motion_reference(dict(kind='translation',phase=2),
              [dict(displacement_to_current_px=[.16,0])],0,320,96)
        np.testing.assert_allclose(high[0],(low[0]+.5)*2-.5)
        np.testing.assert_allclose(high[1],low[1]*2)
        np.testing.assert_array_equal(high[2],low[2])

    def test_continuous_projection_matches_existing_zero_radius_adapter(self):
        from pathlib import Path
        from mstd.projection import load_projection
        from mstd.tensor_pipeline import DirectionMT
        from mstd.v1 import ArrayOps
        projection = load_projection(Path(__file__).resolve().parents[1]/'configs/v1_projection.json')
        rates = np.random.default_rng(4).uniform(0,100,(3,28,20,20)).astype('f4')
        _,actual = projected_activity(rates,projection)
        expected = DirectionMT(ArrayOps('numpy','cpu'),projection,20,20,0).step(rates)['activity']
        np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
