"""Unit and synthetic stimulus verification for Phase B1 feedforward V1 -> MT -> MSTd."""
import unittest
import numpy as np

from mstd.v1 import MotionEnergyV1
from mstd.bio.v1_to_mt import MTConfig, VelocityLattice, FeedforwardMT, build_steerable_v1_to_mt_weights
from mstd.bio.mt_to_mstd import MSTdConfig, MSTdPopulation


def _run_v1_plaid(u: float, v: float, *, frames: int = 15, size: int = 48, wavelength: float = 8.0) -> np.ndarray:
    """Generate a 2D moving plaid and return the 3x3 V1 patch around the center (9, 28)."""
    v1 = MotionEnergyV1(size, size, frame_interval_s=0.05)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    rates = None
    for t in range(frames):
        im = (
            127.5
            + 50.0 * np.cos(2.0 * np.pi * (x - u * t) / wavelength + 0.3)
            + 50.0 * np.cos(2.0 * np.pi * (y - v * t) / wavelength + 0.7)
        )
        rates = v1.step(np.clip(im, 0, 255).astype(np.uint8), t * 0.05)
    c = size // 2
    # 3x3 patch with step 2 (matches road090 subfield geometry)
    coords = [(c + dx, c + dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)]
    patch = np.stack([rates[0, :, py, px] for px, py in coords], axis=0)  # (9, 28)
    return patch


def _run_v1_grating_1d(u: float, *, frames: int = 15, size: int = 48, wavelength: float = 8.0) -> np.ndarray:
    """Generate a pure 1D vertical grating (aperture-ambiguous along y)."""
    v1 = MotionEnergyV1(size, size, frame_interval_s=0.05)
    _, x = np.mgrid[0:size, 0:size].astype(np.float64)
    rates = None
    for t in range(frames):
        im = 127.5 + 80.0 * np.cos(2.0 * np.pi * (x - u * t) / wavelength + 0.3)
        rates = v1.step(np.clip(im, 0, 255).astype(np.uint8), t * 0.05)
    c = size // 2
    coords = [(c + dx, c + dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)]
    return np.stack([rates[0, :, py, px] for px, py in coords], axis=0)


class BioV1ToMTTest(unittest.TestCase):
    def test_lattice_symmetry_and_zero(self):
        cfg = MTConfig()
        lat = VelocityLattice(cfg)
        np.testing.assert_allclose(lat.velocities[lat.zero_index], [0.0, 0.0])
        np.testing.assert_allclose(lat.velocities[lat.opponent_index], -lat.velocities, atol=1e-12)
        self.assertEqual(lat.opponent_index[lat.zero_index], lat.zero_index)

    def test_steerable_weights_exact_on_plane(self):
        """A pure spatiotemporal frequency on the velocity plane yields zero out-of-plane energy."""
        from mstd.v1 import ORIENTATIONS
        dirs = np.asarray(ORIENTATIONS, dtype=np.float64).T  # (28, 3)
        vels = np.array([[0.0, 0.0], [0.4, -0.2], [-0.8, 0.5]])
        w_tot, w_err = build_steerable_v1_to_mt_weights(vels)
        for idx, (u, v) in enumerate(vels):
            # Pick arbitrary spatial wavevector (wx, wy); wt = -(u*wx + v*wy) lies on velocity plane.
            w_vec = np.array([0.7, -0.4, -(u * 0.7 + v * (-0.4))])
            r_v1 = (dirs @ w_vec) ** 6
            self.assertAlmostEqual(float(w_tot @ r_v1), float(np.dot(w_vec, w_vec) ** 3), places=8)
            self.assertAlmostEqual(float(w_err[idx] @ r_v1), 0.0, places=8)
            # An off-plane velocity must have strictly positive out-of-plane energy.
            other = (idx + 1) % len(vels)
            self.assertGreater(float(w_err[other] @ r_v1), 1e-4)

    def test_plaid_velocity_selectivity_and_subpixel(self):
        """Feedforward MT accurately resolves static, subpixel, and mid-speed 2D plaids."""
        mt = FeedforwardMT(MTConfig(pooling_mode='subunit', fi_kappa=250.0))
        cases = [(0.0, 0.0), (0.05, 0.0), (-0.15, 0.0), (0.30, -0.15), (0.0, 0.35)]
        for u_true, v_true in cases:
            patch = _run_v1_plaid(u_true, v_true)
            pop = mt.forward(patch)  # (M,)
            self.assertTrue(np.isfinite(pop).all())
            self.assertTrue((pop >= 0).all())
            pv = mt.diagnostic_population_vector(pop)
            err = float(np.hypot(pv[0] - u_true, pv[1] - v_true))
            self.assertLess(err, 0.08, f'Plaid ({u_true}, {v_true}) got PV ({pv[0]:.3f}, {pv[1]:.3f})')

    def test_aperture_1d_grating_lower_peak_than_2d_plaid(self):
        """Under Heeger squared divisive norm, 1D aperture grating has broader/lower peak than 2D plaid."""
        mt = FeedforwardMT(MTConfig(pooling_mode='subunit', fi_kappa=250.0, norm_power=2.0))
        pop_2d = mt.forward(_run_v1_plaid(0.25, 0.0))
        pop_1d = mt.forward(_run_v1_grating_1d(0.25))
        # Both should preserve the true horizontal motion u=0.25.
        pv_1d = mt.diagnostic_population_vector(pop_1d)
        self.assertLess(abs(pv_1d[0] - 0.25), 0.08)
        # 2D corner/plaid should have strictly higher peak firing rate & total mass than 1D aperture edge.
        self.assertGreater(float(pop_2d.max()), float(pop_1d.max()))
        self.assertGreater(float(pop_2d.sum()), float(pop_1d.sum()))

    def test_blank_stimulus_silenced(self):
        """Zero/blank V1 input produces exact zero MT output (no division noise)."""
        mt = FeedforwardMT(MTConfig(pooling_mode='subunit'))
        pop = mt.forward(np.zeros((2, 9, 28), dtype=np.float32))
        np.testing.assert_array_equal(pop, 0.0)

    def test_transparent_motion_bimodal_subunit_pooling(self):
        """A depth edge mixing static + fast subfields stays bimodal under subunit pooling."""
        mt = FeedforwardMT(MTConfig(pooling_mode='subunit', fi_kappa=250.0))
        patch_static = _run_v1_plaid(0.0, 0.0)
        patch_fast = _run_v1_plaid(1.0, 0.0)
        # Mix 5 static subfields + 4 fast subfields (simulated depth edge inside 3x3 RF).
        mixed = np.concatenate([patch_static[:5], patch_fast[5:]], axis=0)
        pop = mt.forward(mixed)
        zero_act = float(pop[mt.lattice.zero_index])
        # Find neuron closest to phantom midpoint (0.4, 0.0)
        mid_idx = int(np.argmin(np.linalg.norm(mt.lattice.velocities - np.array([0.4, 0.0]), axis=-1)))
        mid_act = float(pop[mid_idx])
        self.assertGreater(zero_act, mid_act * 2.0, 'Subunit pooling must not blend depth edge into phantom midpoint')

    def test_end_to_end_mt_to_mstd_pure_yaw_sign(self):
        """End-to-end MT population -> MSTd correctly separates left vs right yaw without (u,v) decoding."""
        mt = FeedforwardMT(MTConfig(pooling_mode='subunit', fi_kappa=250.0))
        k = dict(fx_px=92.0, fy_px=92.0, cx_px=79.5, cy_px=23.5)
        pts = np.array([[30, 12], [130, 12], [30, 36], [130, 36]], dtype=np.float64)
        mstd = MSTdPopulation(pts, k, mt.lattice.velocities, config=MSTdConfig(dynamics='leaky'))

        # Right yaw (+1 deg/s) produces negative horizontal image motion u ~ -0.083 native px/step.
        patch_right_yaw = _run_v1_plaid(-0.085, 0.0)
        patch_left_yaw = _run_v1_plaid(+0.085, 0.0)
        pop_r = np.broadcast_to(mt.forward(patch_right_yaw), (4, mt.lattice.num_neurons))[None]
        pop_l = np.broadcast_to(mt.forward(patch_left_yaw), (4, mt.lattice.num_neurons))[None]

        yaw_r, _ = mstd.decode_yaw(mstd.instantaneous_drive(pop_r))
        yaw_l, _ = mstd.decode_yaw(mstd.instantaneous_drive(pop_l))
        self.assertGreater(float(yaw_r[0]), 0.5)
        self.assertLess(float(yaw_l[0]), -0.5)


if __name__ == '__main__':
    unittest.main()
