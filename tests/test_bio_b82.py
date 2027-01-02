"""Unit and integration tests for Phase B8.2 Unified All-Spiking Cortex (V1 -> MT -> MSTd)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / 'src'), str(ROOT / 'tools' / 'bio'), str(ROOT / 'tests')):
    if p not in sys.path:
        sys.path.insert(0, p)

from mstd.bio import (  # noqa: E402
    SpikingCortexB82Config,
    UnifiedSpikingCortexB82,
    retinotopic_grid,
)
import eval_kitti09  # noqa: E402
from test_bio_kitti09 import _build_synthetic_kitti_bundle, _make_procedural_texture, _sample_tex  # noqa: E402


class TestBioB82AllSpiking(unittest.TestCase):
    def test_strict_causality_zero_future_leakage(self) -> None:
        """Corrupting ANY frame strictly after t must produce exact zero change at t in All-Spiking V1->MT."""
        tex = _make_procedural_texture(7, sz=256)
        H, W = 48, 160
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing='ij')
        clip = np.stack(
            [np.clip(np.round(_sample_tex(tex, xx - 2.0 * t, yy)), 0, 255).astype(np.uint8) for t in range(8)],
            axis=0,
        )
        clip_corrupt = clip.copy()
        clip_corrupt[5:] = 255  # violently corrupt all future frames > 4!

        pts = retinotopic_grid(4, 6, x_bounds=(18, 142), y_bounds=(10, 37))
        cortex_a = UnifiedSpikingCortexB82(SpikingCortexB82Config(seed=42))
        cortex_b = UnifiedSpikingCortexB82(SpikingCortexB82Config(seed=42))

        p0_a, p1_a, tel_a = cortex_a.forward_v1_mt_sequence(clip, pts, np.array([2, 3, 4]), delay=1)
        p0_b, p1_b, tel_b = cortex_b.forward_v1_mt_sequence(clip_corrupt, pts, np.array([2, 3, 4]), delay=1)

        np.testing.assert_array_equal(p0_a, p0_b)
        np.testing.assert_array_equal(p1_a, p1_b)
        self.assertGreater(tel_a['total_v1_spikes'], 0.0)
        self.assertGreater(tel_a['total_mt_spikes'], 0.0)

    def test_exact_heeger_suppresses_1d_aperture_relative_to_2d_texture(self) -> None:
        """Exact Heeger (1992) (sum x*dA)^2 normalization strongly suppresses 1D straight edges vs 2D texture."""
        H, W = 48, 160
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing='ij')
        # Pure 1D horizontal stripe (identical under horizontal shift -> pure 1D aperture ambiguity!)
        stripe = np.clip(np.round(128.0 + 70.0 * np.sin(2.0 * np.pi * yy / 6.0)), 0, 255).astype(np.uint8)
        clip_1d = np.stack([stripe, stripe], axis=0)

        # Rich 2D broadband texture (unambiguous 2D motion cues)
        tex = _make_procedural_texture(99, sz=256)
        im_2d = np.clip(np.round(_sample_tex(tex, xx, yy)), 0, 255).astype(np.uint8)
        clip_2d = np.stack([im_2d, im_2d], axis=0)

        pts = retinotopic_grid(4, 6, x_bounds=(24, 136), y_bounds=(12, 36))
        cortex = UnifiedSpikingCortexB82(SpikingCortexB82Config(spiking_v1=False, spiking_mt=False))
        p0_1d, _, _ = cortex.forward_v1_mt_sequence(clip_1d, pts, np.array([1]), delay=1)
        p0_2d, _, _ = cortex.forward_v1_mt_sequence(clip_2d, pts, np.array([1]), delay=1)

        # 2D texture peak firing rate must strongly exceed 1D aperture edge peak!
        peak_2d = float(p0_2d.max(axis=-1).mean())
        peak_1d = float(p0_1d.max(axis=-1).mean())
        self.assertGreater(peak_2d, 3.0 * peak_1d, f'Expected strong 1D aperture suppression: 2D={peak_2d:.5f}, 1D={peak_1d:.5f}')

    def test_delay_frames_adapts_physiologically_across_framerates(self) -> None:
        """One physiological delay (~104 ms) maps cleanly to 4 frames @ 38.5 Hz and 1 frame @ 10 Hz."""
        cortex = UnifiedSpikingCortexB82(SpikingCortexB82Config(target_delay_ms=104.0))
        self.assertEqual(cortex.delay_frames(0.026), 4)
        self.assertEqual(cortex.delay_frames(0.104), 1)

    def test_end_to_end_kitti_spiking_b82_full_snn(self) -> None:
        """End-to-end All-Spiking B8.2 (V1+MT+MSTd spikes) runs accurately through eval_kitti09."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rgb_zip, poses_path, depth_dir = _build_synthetic_kitti_bundle(
                tmp_dir, seq_id='09', n_frames=7, vz_m_s=11.0, omega_deg_s=8.0, dt_s=0.104
            )
            out_dir = tmp_dir / 'out_b82'
            res = eval_kitti09.run_kitti_bio_evaluation(
                rgb_zip=rgb_zip,
                poses_path=poses_path,
                depth_dir=depth_dir,
                out_dir=out_dir,
                mode='full',
                frontend='spiking_b82',
                dynamics='instant',
                verify_depth_hash=True,
                verify_rgb_hash=True,
            )
            sm = res['summary']
            self.assertEqual(sm['n'], 5)
            self.assertEqual(sm['valid'], 5)
            spk = sm['spiking']
            self.assertTrue(spk['all_spiking_full_snn'])
            self.assertGreater(spk['total_v1_spikes'], 0.0)
            self.assertGreater(spk['total_mt_spikes'], 0.0)
            self.assertGreater(spk['v1_mean_hz'], 5.0)
            self.assertGreater(spk['yaw_mean_exc_hz'], 0.5)
            self.assertGreater(spk['vz_mean_exc_hz'], 0.5)
            self.assertLess(sm['vz_mae'], 1.2, f"All-Spiking B8.2 Vz MAE too high: {sm['vz_mae']:.3f}")
            self.assertLess(sm['omega_mae'], 1.2, f"All-Spiking B8.2 Yaw MAE too high: {sm['omega_mae']:.3f}")

    def test_high_speed_highway_20ms_disjoint_magnocellular_bank(self) -> None:
        """20 m/s highway motion (KITTI-01 regime) is accurately recovered by disjoint Bank 0 + Bank 1."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rgb_zip, poses_path, depth_dir = _build_synthetic_kitti_bundle(
                tmp_dir, seq_id='01', n_frames=5, vz_m_s=20.0, omega_deg_s=0.0, dt_s=0.10
            )
            out_dir = tmp_dir / 'out_b82_hw'
            res = eval_kitti09.run_kitti_bio_evaluation(
                rgb_zip=rgb_zip,
                poses_path=poses_path,
                depth_dir=depth_dir,
                out_dir=out_dir,
                mode='full',
                frontend='spiking_b82',
                dynamics='instant',
                verify_depth_hash=True,
                verify_rgb_hash=True,
            )
            sm = res['summary']
            self.assertLess(sm['vz_mae'], 2.5, f"20 m/s highway Vz MAE too high: {sm['vz_mae']:.3f}")
            self.assertLess(sm['omega_mae'], 1.5, f"20 m/s highway Yaw MAE too high: {sm['omega_mae']:.3f}")


if __name__ == '__main__':
    unittest.main()
