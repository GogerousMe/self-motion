"""Unit and determinism tests for Phase B5 conductance-based Izhikevich spiking MSTd."""
import unittest
import numpy as np

from mstd.bio.spiking_mstd import SpikingMSTdConfig, SpikingPopulationLayer


class PhaseB5SpikingTest(unittest.TestCase):
    def _synth_drives(self, n_frames: int = 25, n_cells: int = 121, peak_val: float = 1.0):
        grid = np.linspace(-6.0, 6.0, n_cells)
        drives = np.ones((n_frames, n_cells), dtype=np.float64)
        drives += 0.8 * np.exp(-0.5 * ((grid[None, :] - peak_val) / 0.45) ** 2)
        rows = np.column_stack([np.zeros(n_frames, dtype=np.int64), np.arange(n_frames, dtype=np.int64)])
        return grid, drives, rows

    def test_spiking_seed_determinism_and_biological_firing_regime(self):
        """Identical seed yields bit-identical traces; firing stays in a realistic cortical Hz range."""
        grid, drives, rows = self._synth_drives(20, 121, peak_val=1.0)
        cfg = SpikingMSTdConfig(seed=42)
        net1 = SpikingPopulationLayer((121,), cfg)
        net2 = SpikingPopulationLayer((121,), cfg)
        t1, tel1 = net1.run_sequence(drives, rows)
        t2, tel2 = net2.run_sequence(drives, rows)
        np.testing.assert_array_equal(t1, t2)
        self.assertEqual(tel1['total_exc_spikes'], tel2['total_exc_spikes'])
        # Biological cortical firing rates: nonzero and non-saturated (< 300 Hz peak)
        self.assertGreater(tel1['total_exc_spikes'], 50.0)
        self.assertGreater(tel1['total_inh_spikes'], 10.0)
        self.assertGreater(tel1['mean_peak_exc_hz'], 15.0)
        self.assertLess(tel1['mean_peak_exc_hz'], 350.0)
        est = net1.decode_1d_peak(t1, grid)
        self.assertLess(abs(float(est[-1]) - 1.0), 0.25)

    def test_spiking_tracks_turn_switch_and_multiheading_2d(self):
        """2D (H x Y) spiking MSTd switches smoothly from +1 deg/s to 0 deg/s."""
        y_grid = np.linspace(-6.0, 6.0, 121)
        h_grid = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])
        T = 32
        drives = np.ones((T, len(h_grid), len(y_grid)), dtype=np.float64)
        drives[:16] += 0.9 * np.exp(-0.5 * ((y_grid[None, :] - 1.0) / 0.45) ** 2 - 0.5 * (h_grid[:, None] / 3.0) ** 2)
        drives[16:] += 0.9 * np.exp(-0.5 * ((y_grid[None, :] - 0.0) / 0.45) ** 2 - 0.5 * (h_grid[:, None] / 3.0) ** 2)
        rows = np.column_stack([np.zeros(T, dtype=np.int64), np.arange(T, dtype=np.int64)])

        cfg = SpikingMSTdConfig(seed=101, heading_prior_sigma_deg=4.0)
        net = SpikingPopulationLayer((len(h_grid), len(y_grid)), cfg, heading_grid=h_grid)
        traces, tel = net.run_sequence(drives, rows)
        self.assertTrue(np.isfinite(traces).all() and (traces >= 0).all())
        self.assertGreater(tel['total_exc_spikes'], 100.0)
        yaw = net.decode_1d_peak(traces, y_grid)
        self.assertGreater(float(yaw[15]), 0.6)
        self.assertLess(abs(float(yaw[-1])), 0.25)

    def test_cortical_minicolumn_reduces_poisson_variance(self):
        """A minicolumn of 10 parallel Izhikevich neurons per bin sharply reduces Poisson shot noise."""
        grid, drives, rows = self._synth_drives(24, 121, peak_val=1.5)
        net1 = SpikingPopulationLayer((121,), SpikingMSTdConfig(seed=42, minicolumn_size=1))
        net10 = SpikingPopulationLayer((121,), SpikingMSTdConfig(seed=42, minicolumn_size=10))
        t1, _ = net1.run_sequence(drives, rows)
        t10, tel10 = net10.run_sequence(drives, rows)
        err1 = float(np.abs(net1.decode_1d_peak(t1, grid)[10:] - 1.5).mean())
        err10 = float(np.abs(net10.decode_1d_peak(t10, grid)[10:] - 1.5).mean())
        self.assertLess(err10, err1)
        self.assertLess(err10, 0.12)
        self.assertGreater(tel10['mean_peak_exc_hz'], 15.0)


if __name__ == '__main__':
    unittest.main()
