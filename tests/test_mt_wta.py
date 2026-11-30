import importlib.util
from pathlib import Path
import unittest
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mt_wta', ROOT / 'src/mstd/mt_wta.py')
module = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = module
spec.loader.exec_module(module)
ANGLES = np.arange(8) * np.pi / 4

class WTAReadoutTests(unittest.TestCase):

    def test_local_winners_can_differ_across_positions_and_preserve_input(self):
        activity = np.zeros((8, 1, 2), np.float32)
        activity[0, 0, 0] = 0.8
        activity[2, 0, 1] = 0.7
        original = activity.copy()
        readout = module.local_wta_readouts(activity, ANGLES)
        np.testing.assert_array_equal(readout['winner_index'], [[0, 2]])
        self.assertTrue(readout['gated_valid'].all())
        np.testing.assert_array_equal(activity, original)

    def test_silence_ties_and_balanced_opponents_are_rejected(self):
        for case in ('silence', 'tie', 'opponents'):
            activity = np.zeros((8, 1, 1), np.float32)
            if case != 'silence':
                activity[0] = 0.4
                activity[2 if case == 'tie' else 4] = 0.4
            readout = module.local_wta_readouts(activity, ANGLES)
            self.assertFalse(readout['winner_valid'].any())
            self.assertFalse(readout['gated_valid'].any())

    def test_hard_wta_quantization_can_improve_or_worsen_for_same_activity(self):
        activity = np.zeros((8, 1, 1), np.float32)
        activity[0] = 0.4
        activity[1] = 0.36
        result = module.local_wta_readouts(activity, ANGLES)
        population = result['population_vectors']
        winner = result['winner_vectors']
        for angle, hard_better in ((0, True), (22.5, False)):
            target = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])[None, None]
            a = float(module.angular_difference_deg(population, target)[0, 0])
            b = float(module.angular_difference_deg(winner, target)[0, 0])
            self.assertEqual(b < a, hard_better)

    def test_confidence_gates_use_original_peak_share_and_margin(self):
        activity = np.full((8, 1, 1), 0.1, np.float32)
        activity[0] = 0.12
        readout = module.local_wta_readouts(activity, ANGLES, module.MTWTAConfig(min_evidence=0, min_coherence=0))
        self.assertTrue(readout['winner_valid'].all())
        self.assertFalse(readout['gated_valid'].any())
        self.assertLess(float(readout['peak_fraction'][0, 0]), 0.25)

    def test_invalid_inputs_and_settings(self):
        for value in (-0.1, True, np.nan, 2):
            with self.assertRaises(ValueError):
                module.MTWTAConfig(min_peak_fraction=value)
        for activity in (np.zeros((7, 2, 2)), np.full((8, 2, 2), -1), np.full((8, 2, 2), np.nan)):
            with self.assertRaises(ValueError):
                module.local_wta_readouts(activity, ANGLES)
if __name__ == '__main__':
    unittest.main()
