"""Unit tests for Phase B6 biological mechanisms:
1. Dense retinotopic cortical tiling (retinotopic_grid + vectorized extract_dense_v1_sites).
2. Within-MT recurrent lateral sharpening (mass-preserving winner-take-most competition).
3. Dense-grid depth-modulated MSTd Vz accuracy without IRLS.
"""
from __future__ import annotations

import unittest
import numpy as np

from mstd.bio.depth_mstd_vz import DepthMSTdVzConfig, DepthModulatedMSTdVz
from mstd.bio.retinotopic_v1 import extract_dense_v1_sites, retinotopic_grid
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig
from mstd.v1 import MotionEnergyV1


def _synthetic_plaid_clip(T: int, H: int, W: int, vx: float, vy: float) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    frames = np.empty((T, H, W), dtype=np.uint8)
    for t in range(T):
        x = xx - vx * t
        y = yy - vy * t
        img = (
            0.5
            + 0.22 * np.sin(2.0 * np.pi * x / 8.0)
            + 0.22 * np.sin(2.0 * np.pi * y / 7.5)
        )
        frames[t] = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    return frames


class PhaseB6Test(unittest.TestCase):
    def test_retinotopic_grid_geometry_and_bounds(self) -> None:
        pts = retinotopic_grid(8, 16, x_bounds=(12, 147), y_bounds=(10, 37))
        self.assertEqual(pts.shape, (128, 2))
        self.assertEqual(pts.dtype, np.int64)
        self.assertGreaterEqual(int(pts[:, 0].min()), 12)
        self.assertLessEqual(int(pts[:, 0].max()), 147)
        self.assertGreaterEqual(int(pts[:, 1].min()), 10)
        self.assertLessEqual(int(pts[:, 1].max()), 37)
        self.assertEqual(len(np.unique(pts, axis=0)), 128)

    def test_extract_dense_v1_matches_streaming_v1(self) -> None:
        clip = _synthetic_plaid_clip(13, 48, 160, vx=0.4, vy=-0.2)
        pts = retinotopic_grid(4, 8, x_bounds=(16, 144), y_bounds=(12, 36))
        centers = np.array([5, 6, 7], dtype=np.int64)

        dense = extract_dense_v1_sites(clip, pts, centers, step=1, half_scale=False)
        self.assertEqual(dense.shape, (3, 32, 9, 28))
        self.assertTrue(np.isfinite(dense).all())
        self.assertGreaterEqual(float(dense.min()), 0.0)

        # Verify against reference MotionEnergyV1 streaming step() on full-res frames.
        v1 = MotionEnergyV1(160, 48)
        grid_off = np.array([(dx, dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)], dtype=np.int64)
        xy = pts[:, None, :] + grid_off[None, :, :]
        ref_by_center = {}
        for t in range(len(clip)):
            rates = v1.step(clip[t], t * 0.05)
            c = t - 4
            if c in set(centers.tolist()):
                # rates shape: (3, 28, H, W), scale 0 is base scale
                r0 = rates[0][:, xy[..., 1], xy[..., 0]]  # (28, S, 9)
                ref_by_center[c] = np.moveaxis(r0, 0, -1)
        ref = np.stack([ref_by_center[int(c)] for c in centers], axis=0)
        corr = float(np.corrcoef(dense.ravel(), ref.ravel())[0, 1])
        self.assertGreater(corr, 0.999)

        # Half-scale mode must also run cleanly on arbitrary parity dense grids.
        clip_long = _synthetic_plaid_clip(40, 48, 160, vx=0.25, vy=0.0)
        pts_128 = retinotopic_grid(8, 16, x_bounds=(12, 147), y_bounds=(10, 37))
        dense_half = extract_dense_v1_sites(clip_long, pts_128, np.array([18, 20]), step=4, half_scale=True)
        self.assertEqual(dense_half.shape, (2, 128, 9, 28))
        self.assertTrue(np.isfinite(dense_half).all())
        self.assertGreaterEqual(float(dense_half.min()), 0.0)
        self.assertGreater(float(dense_half.max()), 0.0)

    def test_lateral_sharpening_preserves_mass_and_peak(self) -> None:
        clip = _synthetic_plaid_clip(13, 48, 160, vx=0.30, vy=0.0)
        pts = retinotopic_grid(4, 8, x_bounds=(20, 140), y_bounds=(14, 34))
        rates = extract_dense_v1_sites(clip, pts, np.array([6]), step=1, half_scale=False)

        mt_p1 = FeedforwardMT(MTConfig(lateral_sharpen_power=1.0))
        mt_p3 = FeedforwardMT(MTConfig(lateral_sharpen_power=3.0))

        pop1 = mt_p1.forward(rates)
        pop3 = mt_p3.forward(rates)

        # Total firing mass (confidence) per retinotopic column is conserved.
        np.testing.assert_allclose(pop3.sum(axis=-1), pop1.sum(axis=-1), rtol=1e-5, atol=1e-6)
        # Peak selectivity (max / mean) strictly increases on active columns.
        ratio1 = pop1.max(axis=-1) / np.maximum(pop1.mean(axis=-1), 1e-12)
        ratio3 = pop3.max(axis=-1) / np.maximum(pop3.mean(axis=-1), 1e-12)
        self.assertTrue((ratio3 > ratio1).all())
        # Peak preferred velocity index is preserved.
        np.testing.assert_array_equal(pop3.argmax(axis=-1), pop1.argmax(axis=-1))
        # Blank stimulus stays exact zero.
        blank = mt_p3.forward(np.zeros_like(rates))
        self.assertEqual(float(blank.max()), 0.0)

    def test_dense_128_column_depth_mstd_vz_robust_to_outliers(self) -> None:
        pts = retinotopic_grid(8, 16, x_bounds=(12, 147), y_bounds=(10, 37))
        intr = dict(fx_px=135.0, fy_px=135.0, cx_px=80.0, cy_px=24.0)
        mt = FeedforwardMT(MTConfig(inner_max_px=1.2, inner_grid_n=17, outer_speeds_px=(1.8, 2.6), outer_dirs=16))
        net = DepthModulatedMSTdVz(pts, intr, mt.lattice.velocities, dt_s=0.026,
                                   config=DepthMSTdVzConfig(dynamics='instant', sigma_px_step=0.11))

        rng = np.random.default_rng(7)
        vz_true = 6.0
        yaw_true = 1.2
        depth = rng.uniform(5.0, 22.0, size=(1, len(pts)))
        # Exact ground-truth flow at each column
        pred = (net.radial_coeff[None, :, :] / depth[:, :, None]) * vz_true + yaw_true * net.rot_coeff[None, :, :]
        # Build Gaussian MT bumps around true flow, corrupting 24/128 columns with random outlier motion
        vels = mt.lattice.velocities[None, None, :, :]
        d2 = ((vels - pred[:, :, None, :]) ** 2).sum(axis=-1)
        pop = np.exp(-0.5 * d2 / (0.06 ** 2)).astype(np.float32)
        pop[:, :24, :] = np.exp(-0.5 * ((vels[:, :24] - np.array([1.8, -1.2])) ** 2).sum(axis=-1) / (0.06 ** 2))

        drv = net.instantaneous_drive(pop, depth, np.array([yaw_true]))
        vz_est = float(net.decode_vz(drv)[0])
        self.assertLess(abs(vz_est - vz_true), 0.15)

    def test_2d_heading_anisotropic_bilateral_mstd_vz_absorbs_sideslip(self) -> None:
        pts = retinotopic_grid(8, 16, x_bounds=(12, 147), y_bounds=(10, 37))
        intr = dict(fx_px=92.0, fy_px=92.0, cx_px=79.5, cy_px=23.5)
        mt = FeedforwardMT(MTConfig(inner_max_px=1.4, inner_grid_n=17, outer_speeds_px=(2.0, 2.8), outer_dirs=16))
        net_2d = DepthModulatedMSTdVz(
            pts, intr, mt.lattice.velocities, dt_s=0.026,
            config=DepthMSTdVzConfig(
                dynamics='instant', heading_angles_deg=(-4.0, -2.0, 0.0, 2.0, 4.0),
                sigma_px_step=0.18, sigma_v_px_step=0.08, bilateral_balance=True,
            ),
        )
        rng = np.random.default_rng(19)
        vz_true = 8.0
        yaw_true = -1.0
        # True vehicle has +2 deg sideslip (heading index 3 = +2.0 deg) AND asymmetric left/right contrast!
        depth = rng.uniform(7.0, 25.0, size=(1, len(pts)))
        pred = (net_2d.radial_coeff_h[3][None, :, :] / depth[:, :, None]) * vz_true + yaw_true * net_2d.rot_coeff[None, :, :]
        vels = mt.lattice.velocities[None, None, :, :]
        d2 = ((vels - pred[:, :, None, :]) ** 2).sum(axis=-1)
        pop = np.exp(-0.5 * d2 / (0.07 ** 2)).astype(np.float32)
        # Make left hemifield 5x brighter than right hemifield
        pop[:, pts[:, 0] < 80, :] *= 5.0
        drv = net_2d.instantaneous_drive(pop, depth, np.array([yaw_true]))
        self.assertEqual(drv.shape, (1, 5, 111))
        vz_est = float(net_2d.decode_vz(drv)[0])
        self.assertLess(abs(vz_est - vz_true), 0.15)


if __name__ == '__main__':
    unittest.main()
