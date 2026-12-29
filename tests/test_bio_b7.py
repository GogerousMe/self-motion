"""Unit tests for Phase B7 pure brain-inspired Vz mechanisms:
1. Continuous 3D Hermite-Gaussian V1 simple-cell kernels (Young 1987; Simoncelli & Heeger 1998)
   with exact Fourier derivative transfer ratios (zero discrete sin(omega) warp).
2. Simoncelli-Heeger unit-normal velocity-plane normalization (eliminates implicit (u^2+v^2) drag).
3. Ventral/lower-visual-field synaptic magnification in DepthModulatedMSTdVz (Previc 1990).
4. Discrepancy-gated conductance dynamics ('adaptive') tracking rapid ramps without leaky lag.
"""
from __future__ import annotations

import unittest
import numpy as np

from mstd.bio.depth_mstd_vz import DepthMSTdVzConfig, DepthModulatedMSTdVz
from mstd.bio.retinotopic_v1 import exact_hermite_kernels, extract_hermite_v1_sites, retinotopic_grid
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig


def _synthetic_plaid_clip(T: int, H: int, W: int, vx: float, vy: float) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    frames = np.empty((T, H, W), dtype=np.uint8)
    for t in range(T):
        x = xx - vx * t
        y = yy - vy * t
        img = (
            0.5
            + 0.16 * np.sin(2.0 * np.pi * x / 9.0)
            + 0.16 * np.sin(2.0 * np.pi * y / 8.5)
            + 0.10 * np.sin(2.0 * np.pi * (x + y) / 12.0)
        )
        frames[t] = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    return frames


class PhaseB7Test(unittest.TestCase):
    def test_hermite_kernels_exact_fourier_derivative_ratios(self) -> None:
        ks = exact_hermite_kernels(sigma=1.50, radius=6)
        x = np.arange(-6, 7, dtype=np.float64)
        for w in (0.4, 0.8, 1.2):
            e = np.exp(1j * w * x)
            f0 = np.abs((ks[0] * e).sum())
            f1 = np.abs((ks[1] * e).sum()) / (w * f0)
            f2 = np.abs((ks[2] * e).sum()) / ((w ** 2) * f0)
            f3 = np.abs((ks[3] * e).sum()) / ((w ** 3) * f0)
            self.assertAlmostEqual(float(f1), 1.0, delta=0.005)
            self.assertAlmostEqual(float(f2), 1.0, delta=0.005)
            self.assertAlmostEqual(float(f3), 1.0, delta=0.005)

    def test_hermite_v1_plus_unit_normal_mt_unbiased_speed_recovery(self) -> None:
        mt = FeedforwardMT(MTConfig(
            inner_max_px=1.60, inner_grid_n=33, outer_speeds_px=(2.0, 2.5, 3.2), outer_dirs=24,
            pooling_mode='subunit_2x2', fi_kappa=95.0, norm_power=2.0, subunit_sigma=10.0,
            opponent_weight=0.25, slow_prior=0.0, unit_normal_plane=True, lateral_sharpen_power=2.0,
        ))
        pts = np.array([[80, 24]], dtype=np.int64)
        for vx in (0.40, 0.90, 1.40):
            clip = _synthetic_plaid_clip(25, 48, 160, vx=vx, vy=0.0)
            rates = extract_hermite_v1_sites(clip, pts, np.array([12]), step=1, sigma=1.50, radius=6)
            pop = mt.forward(rates)
            v_est = float(mt.diagnostic_population_vector(pop)[0, 0, 0])
            self.assertLess(abs(v_est / vx - 1.0), 0.03)

    def test_ventral_magnification_suppresses_upper_sky_depth_outliers(self) -> None:
        pts = retinotopic_grid(8, 16, x_bounds=(12, 147), y_bounds=(14, 41))
        intr = dict(fx_px=92.0, fy_px=92.0, cx_px=79.5, cy_px=23.5)
        mt = FeedforwardMT(MTConfig(inner_max_px=1.4, inner_grid_n=17, outer_speeds_px=(2.0, 2.8), outer_dirs=16))
        net_unif = DepthModulatedMSTdVz(pts, intr, mt.lattice.velocities, dt_s=0.026,
            config=DepthMSTdVzConfig(dynamics='instant', ventral_base_weight=1.0))
        net_vent = DepthModulatedMSTdVz(pts, intr, mt.lattice.velocities, dt_s=0.026,
            config=DepthMSTdVzConfig(dynamics='instant', ventral_base_weight=0.15))

        rng = np.random.default_rng(11)
        vz_true = 7.0
        z_true = rng.uniform(8.0, 20.0, size=(1, len(pts)))
        # True optical flow generated from true depth; corrupt Metric3D depth ONLY in upper visual field (y < 22)
        pred_true = (net_unif.radial_coeff[None, :, :] / z_true[:, :, None]) * vz_true
        z_corrupt = z_true.copy()
        z_corrupt[:, pts[:, 1] < 22] *= 0.65  # 35% monocular sky/canopy depth underestimation!

        vels = mt.lattice.velocities[None, None, :, :]
        d2 = ((vels - pred_true[:, :, None, :]) ** 2).sum(axis=-1)
        pop = np.exp(-0.5 * d2 / (0.07 ** 2)).astype(np.float32)

        v_unif = float(net_unif.decode_vz(net_unif.instantaneous_drive(pop, z_corrupt, np.array([0.0])))[0])
        v_vent = float(net_vent.decode_vz(net_vent.instantaneous_drive(pop, z_corrupt, np.array([0.0])))[0])
        self.assertLess(abs(v_vent - vz_true), abs(v_unif - vz_true))

    def test_adaptive_conductance_tracks_ramp_with_lower_lag_than_leaky(self) -> None:
        pts = retinotopic_grid(4, 8)
        intr = dict(fx_px=92.0, fy_px=92.0, cx_px=79.5, cy_px=23.5)
        dummy_v = np.zeros((10, 2), dtype=np.float32)
        net_leaky = DepthModulatedMSTdVz(pts, intr, dummy_v,
            config=DepthMSTdVzConfig(dynamics='leaky', tau_ms=90.0))
        net_adapt = DepthModulatedMSTdVz(pts, intr, dummy_v,
            config=DepthMSTdVzConfig(dynamics='adaptive', tau_fast_ms=12.0, tau_slow_ms=90.0, adaptive_power=3.0))

        # Synthetic 40-frame rapid ramp from 0 m/s to 8 m/s
        T = 40
        vz_gt = np.linspace(0.0, 8.0, T)
        grid = net_leaky.vz_grid
        drv = np.exp(-0.5 * ((grid[None, :] - vz_gt[:, None]) / 0.25) ** 2)
        v_leaky = net_leaky.decode_vz(net_leaky.integrate_sequence(drv))
        v_adapt = net_adapt.decode_vz(net_adapt.integrate_sequence(drv))
        self.assertLess(float(np.abs(v_adapt - vz_gt).mean()), float(np.abs(v_leaky - vz_gt).mean()))


if __name__ == '__main__':
    unittest.main()
