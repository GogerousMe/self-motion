"""Unit and synthetic tests for Phase B2:
- Adelson-Bergen V1 quadrature coincidence (no atan2 / no LK)
- 2x2 overlapping MT subunits + dual V1 synaptic convergence
- Calibrated MSTd Shunting competitive dynamics & multi-heading (T, R, TR) readout
"""
import unittest
import numpy as np

from mstd.v1 import MotionEnergyV1
from mstd.bio.v1_to_mt import FeedforwardMT, MTConfig
from mstd.bio.v1_quadrature import QuadratureV1, QuadratureV1Config
from mstd.bio.mt_to_mstd import MSTdConfig, MSTdPopulation


def _plaid_clip(u: float, v: float, *, frames: int = 25, h: int = 48, w: int = 160, wavelength: float = 8.0):
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    clip = np.empty((frames, h, w), dtype=np.uint8)
    for t in range(frames):
        im = (
            127.5
            + 50.0 * np.cos(2.0 * np.pi * (x - u * t) / wavelength + 0.3)
            + 50.0 * np.cos(2.0 * np.pi * (y - v * t) / wavelength + 0.7)
        )
        clip[t] = np.clip(im, 0, 255).astype(np.uint8)
    return clip


class PhaseB2Test(unittest.TestCase):
    def test_quadrature_coincidence_peaks_at_true_subpixel_velocity(self):
        """Adelson-Bergen D*cos(k.v) + C*sin(k.v) peaks at true subpixel velocity without atan2."""
        qv1 = QuadratureV1(QuadratureV1Config())
        mt = FeedforwardMT(MTConfig(pooling_mode='subunit_2x2', quadrature_gain=0.15))
        w_cos, w_sin = qv1.build_mt_synapses(mt.lattice.velocities)

        # Move at u = +0.10 px/frame (so over step=1, native shift = +0.10 px)
        clip = _plaid_clip(0.10, -0.05, frames=18, h=48, w=160, wavelength=6.0)
        pts = np.array([[80, 24]], dtype=np.int64)
        D, C, A = qv1.extract_clip_coincidence(clip, pts, np.array([9]), step=1, half_scale=False)
        self.assertEqual(D.shape, (1, 1, 9, 8))
        # Evaluate coincidence error across the 441-neuron lattice
        q_err = mt._quad_error(D[0, 0, 4], C[0, 0, 4], A[0, 0, 4], (w_cos, w_sin))
        best_v = mt.lattice.velocities[int(np.argmin(q_err))]
        self.assertLess(float(np.hypot(best_v[0] - 0.10, best_v[1] - (-0.05))), 0.06)

    def test_dual_v1_convergence_in_2x2_mt_subunits(self):
        """Energy + Quadrature V1 pathways converge smoothly in MT without hard switching."""
        qv1 = QuadratureV1(QuadratureV1Config())
        mt = FeedforwardMT(MTConfig(pooling_mode='subunit_2x2', fi_kappa=250.0, quadrature_gain=0.15))
        syn = qv1.build_mt_synapses(mt.lattice.velocities)

        clip = _plaid_clip(0.20, 0.0, frames=18, h=48, w=160, wavelength=8.0)
        v1 = MotionEnergyV1(160, 48, frame_interval_s=0.05)
        rates = None
        for t in range(14):
            rates = v1.step(clip[t], t * 0.05)
        pts = np.array([[80, 24]], dtype=np.int64)
        coords = [(80 + dx, 24 + dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)]
        patch = np.stack([rates[0, :, py, px] for px, py in coords], axis=0)[None, None]  # (1, 1, 9, 28)
        D, C, A = qv1.extract_clip_coincidence(clip, pts, np.array([9]), step=1, half_scale=False)
        pop = mt.forward(patch, quadrature=(D, C, A), quad_synapses=syn)
        self.assertEqual(pop.shape, (1, 1, mt.lattice.num_neurons))
        self.assertTrue(np.isfinite(pop).all() and (pop >= 0).all())
        pv = mt.diagnostic_population_vector(pop[0, 0])
        self.assertLess(float(np.hypot(pv[0] - 0.20, pv[1])), 0.06)

    def test_shunting_competition_and_adaptation_switch(self):
        """Calibrated Shunting ODE tracks yaw and switches cleanly without NaNs or collapse."""
        k = dict(fx_px=92.0, fy_px=92.0, cx_px=79.5, cy_px=23.5)
        pts = np.array([[30, 12], [130, 12], [30, 36], [130, 36]], dtype=np.float64)
        lat_vels = FeedforwardMT(MTConfig()).lattice.velocities
        cfg = MSTdConfig(
            dynamics='shunting',
            heading_angles_deg=(-4.0, -2.0, 0.0, 2.0, 4.0),
            heading_prior_sigma_deg=5.0,
            adaptation_gain=0.6,
        )
        mstd = MSTdPopulation(pts, k, lat_vels, config=cfg)
        # Construct synthetic MSTd drive: 15 frames peaking at yaw=+1 deg/s, heading=0, then 15 frames at yaw=0
        T = 30
        yaw_g = mstd.yaw_grid
        h_g = mstd.heading_grid
        drive = np.ones((T, len(h_g), len(yaw_g)), dtype=np.float64)
        drive[:15] += 0.8 * np.exp(-0.5 * ((yaw_g[None, :] - 1.0) / 0.4) ** 2 - 0.5 * (h_g[:, None] / 3.0) ** 2)
        drive[15:] += 0.8 * np.exp(-0.5 * ((yaw_g[None, :] - 0.0) / 0.4) ** 2 - 0.5 * (h_g[:, None] / 3.0) ** 2)
        rows = np.column_stack([np.zeros(T, dtype=np.int64), np.arange(T, dtype=np.int64)])
        act = mstd.integrate_sequence(drive, rows)
        self.assertTrue(np.isfinite(act).all() and (act >= 0).all() and (act <= 1.0).all())
        yaw, heading = mstd.decode_yaw(act)
        self.assertGreater(float(yaw[14]), 0.8)
        self.assertLess(abs(float(yaw[29])), 0.15)
        self.assertLess(abs(float(heading[29])), 2.1)

    def test_causal_quadrature_mode_uses_only_past_frames(self):
        """Causal quadrature extraction must be invariant to modifying future frames."""
        qv1 = QuadratureV1(QuadratureV1Config())
        clip = _plaid_clip(0.15, 0.0, frames=20, h=48, w=160)
        clip_mod = clip.copy()
        clip_mod[15:] = 0  # corrupt future frames after center index 14
        pts = np.array([[80, 24]], dtype=np.int64)
        d1, c1, a1 = qv1.extract_clip_coincidence(clip, pts, np.array([14]), step=1, half_scale=False, causal=True)
        d2, c2, a2 = qv1.extract_clip_coincidence(clip_mod, pts, np.array([14]), step=1, half_scale=False, causal=True)
        np.testing.assert_array_equal(d1, d2)
        np.testing.assert_array_equal(c1, c2)
        np.testing.assert_array_equal(a1, a2)


if __name__ == '__main__':
    unittest.main()
