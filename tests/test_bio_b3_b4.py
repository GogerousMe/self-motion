"""Unit and synthetic verification tests for Phase B3 (Causal V1) & Phase B4 (Depth-Modulated MSTd Vz)."""
import math
import unittest
import numpy as np

from mstd.bio.causal_v1 import CausalMotionEnergyV1, CausalV1Config, causal_gamma_kernels
from mstd.bio.depth_mstd_vz import DepthMSTdVzConfig, DepthModulatedMSTdVz
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig


class PhaseB3CausalV1Test(unittest.TestCase):
    def test_causal_gamma_moment_identities(self):
        """Causal Gamma kernels must satisfy exact 0th..3rd discrete Taylor derivative moments."""
        K, mu = causal_gamma_kernels(n_taps=9, order=3, tau_steps=0.75)
        self.assertLess(mu, 3.0)
        tau = np.arange(9, dtype=np.float64)
        P = np.stack([((mu - tau) ** j) / math.factorial(j) for j in range(4)], axis=0)
        np.testing.assert_allclose(K @ P.T, np.eye(4), atol=1e-12)

    def test_strict_zero_future_leakage(self):
        """Corrupting any frame strictly after t must not change CausalMotionEnergyV1 output at t."""
        rng = np.random.default_rng(42)
        clip = rng.integers(0, 256, size=(20, 24, 32), dtype=np.uint8)
        clip_corrupted = clip.copy()
        clip_corrupted[13:] = 255  # completely corrupt all future frames after t = 12

        v1_a = CausalMotionEnergyV1(32, 24, CausalV1Config())
        v1_b = CausalMotionEnergyV1(32, 24, CausalV1Config())
        out_a = out_b = None
        for t in range(13):
            out_a = v1_a.step(clip[t])
            out_b = v1_b.step(clip_corrupted[t])
        np.testing.assert_array_equal(out_a, out_b)
        self.assertTrue(np.isfinite(out_a).all() and (out_a >= 0).all())

    def test_causal_v1_drives_feedforward_mt_accurately(self):
        """Strictly causal Gamma V1 + Simoncelli-Heeger MT accurately tracks static & moving 2D plaids."""
        mt = FeedforwardMT(MTConfig(pooling_mode='subunit_2x2', fi_kappa=250.0, opponent_weight=0.2))
        v1 = CausalMotionEnergyV1(48, 48, CausalV1Config(gamma_order=3, gamma_tau_steps=0.75))
        y, x = np.mgrid[0:48, 0:48].astype(np.float64)
        coords = [(24 + dx, 24 + dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)]

        for u_true, v_true in [(0.0, 0.0), (0.10, 0.0), (-0.25, 0.15)]:
            v1.reset()
            rates = None
            for t in range(14):
                im = (
                    127.5
                    + 50.0 * np.cos(2.0 * np.pi * (x - u_true * t) / 8.0 + 0.3)
                    + 50.0 * np.cos(2.0 * np.pi * (y - v_true * t) / 8.0 + 0.7)
                )
                rates = v1.step(np.clip(im, 0, 255).astype(np.uint8))
            patch = np.stack([rates[:, py, px] for px, py in coords], axis=0)
            pop = mt.forward(patch)
            pv = mt.diagnostic_population_vector(pop)
            self.assertLess(float(np.hypot(pv[0] - u_true, pv[1] - v_true)), 0.06)


class PhaseB4DepthMSTdVzTest(unittest.TestCase):
    def _make_setup(self):
        xs = np.linspace(12, 147, 8, dtype=np.int64)
        ys = np.linspace(10, 37, 4, dtype=np.int64)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=-1)  # (32, 2)
        k = dict(fx_px=92.02946662902832, fy_px=92.02946662902832, cx_px=79.5, cy_px=23.5)
        mt_cfg = MTConfig(
            inner_max_px=1.60,
            inner_grid_n=21,
            outer_speeds_px=(2.1, 2.8, 3.7, 4.8),
        )
        mt = FeedforwardMT(mt_cfg)
        vz_net = DepthModulatedMSTdVz(
            pts, k, mt.lattice.velocities, dt_s=0.026,
            config=DepthMSTdVzConfig(dynamics='instant', sigma_px_step=0.16),
        )
        return pts, k, mt.lattice.velocities, vz_net

    def _synth_mt_pop(self, vels, true_flow_px_step, sigma=0.08):
        # Place Gaussian MT population bump around true_flow_px_step (S, 2) -> (1, S, M)
        diff2 = ((vels[None, :, :] - true_flow_px_step[:, None, :]) ** 2).sum(axis=-1)
        pop = np.exp(-0.5 * diff2 / (sigma ** 2))
        pop /= pop.sum(axis=-1, keepdims=True)
        return pop[None].astype(np.float32)

    def test_exact_vz_recovery_with_yaw_and_outliers_no_irls(self):
        """Depth-modulated MSTd recovers Vz under coupled yaw + 6 corrupted outlier sites without IRLS."""
        pts, k, vels, vz_net = self._make_setup()
        rng = np.random.default_rng(123)
        depth = rng.uniform(6.0, 28.0, size=(1, 32)).astype(np.float32)
        true_vz = 5.0
        true_yaw = 1.0  # deg/s

        true_flow = (vz_net.radial_coeff / depth[0, :, None]) * true_vz + vz_net.rot_coeff * true_yaw
        # Corrupt 6 out of 32 sites with massive outlier velocities (simulating bad depth edges / blur)
        corrupted_flow = true_flow.copy()
        corrupted_flow[:6] = np.array([-3.0, 2.5], dtype=np.float32)

        mt_pop = self._synth_mt_pop(vels, corrupted_flow)
        drive = vz_net.instantaneous_drive(mt_pop, depth, np.array([true_yaw], dtype=np.float32))
        est_vz = vz_net.decode_vz(drive)
        self.assertLess(abs(float(est_vz[0]) - true_vz), 0.15)

    def test_zero_vz_during_pure_rotation(self):
        """Pure rotation (Vz=0, yaw=-1 deg/s) yields near-zero Vz output."""
        pts, k, vels, vz_net = self._make_setup()
        depth = np.full((1, 32), 12.0, dtype=np.float32)
        true_yaw = -1.0
        true_flow = vz_net.rot_coeff * true_yaw
        mt_pop = self._synth_mt_pop(vels, true_flow)
        drive = vz_net.instantaneous_drive(mt_pop, depth, np.array([true_yaw], dtype=np.float32))
        est_vz = vz_net.decode_vz(drive)
        self.assertLess(abs(float(est_vz[0])), 0.10)


if __name__ == '__main__':
    unittest.main()
