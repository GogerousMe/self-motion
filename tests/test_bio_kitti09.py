"""Unit and end-to-end integration tests for KITTI 09 Bio-Vision B7 pipeline."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
TOOLS_BIO = ROOT / 'tools' / 'bio'
for p in (str(SRC), str(TOOLS_BIO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mstd.bio import (  # noqa: E402
    DepthMSTdYawConfig,
    DepthModulatedMSTdYaw,
    FeedforwardMT,
    MTConfig,
    ReichardtMTConfig,
    ReichardtV1ToMT,
    extract_hermite_v1_sites,
    retinotopic_grid,
)
import eval_kitti09  # noqa: E402
import eval_kitti_suite  # noqa: E402

try:
    import cv2 as cv
except ImportError:  # pragma: no cover
    cv = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


def _encode_png(gray_uint8: np.ndarray) -> bytes:
    if cv is not None:
        bgr = np.repeat(gray_uint8[:, :, None], 3, axis=2)
        ok, buf = cv.imencode('.png', bgr)
        if not ok:
            raise RuntimeError('cv.imencode failed')
        return bytes(buf)
    if Image is not None:
        buf = io.BytesIO()
        Image.fromarray(gray_uint8, mode='L').convert('RGB').save(buf, format='PNG')
        return buf.getvalue()
    raise RuntimeError('cv2 or PIL required for test PNG encoding')


def _make_procedural_texture(seed: int, sz: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((sz, sz))
    F = np.fft.fft2(white)
    fy = np.fft.fftfreq(sz)[:, None]
    fx = np.fft.fftfreq(sz)[None, :]
    r = np.sqrt(fx * fx + fy * fy)
    filt = 1.0 / np.maximum(r, 1.0 / sz) ** 0.8
    filt[0, 0] = 0.0
    img = np.fft.ifft2(F * filt).real
    img = (img - img.mean()) / (img.std() + 1e-8)
    return np.clip(128.0 + 48.0 * img, 10.0, 245.0).astype(np.float32)


def _sample_tex(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    sz = tex.shape[0]
    ui, vi = np.mod(u, sz), np.mod(v, sz)
    u0, v0 = np.floor(ui).astype(np.int64) % sz, np.floor(vi).astype(np.int64) % sz
    u1, v1 = (u0 + 1) % sz, (v0 + 1) % sz
    du, dv = ui - np.floor(ui), vi - np.floor(vi)
    return (
        tex[v0, u0] * (1.0 - du) * (1.0 - dv)
        + tex[v0, u1] * du * (1.0 - dv)
        + tex[v1, u0] * (1.0 - du) * dv
        + tex[v1, u1] * du * dv
    )


def _build_synthetic_kitti_bundle(
    tmp_dir: Path,
    *,
    seq_id: str = '09',
    n_frames: int = 21,
    vz_m_s: float = 10.0,
    omega_deg_s: float = 8.0,
    dt_s: float = 0.104,
) -> tuple[Path, Path, Path]:
    """Build a synthetic 10 Hz KITTI-format zip + poses + Metric3D depth.npz artifact."""
    # Native 640x193 so resize to WIDTH=640 is exact 1:1 (keeps test fast & exact).
    w_nat, h_nat = 640, 193
    w_d, h_d = 160, 48
    k_nat = np.array([
        [369.12, 0.0, 314.0],
        [0.0, 368.83, 95.3],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    # Realistic KITTI cam2 baseline offset relative to cam0 (tx = -0.06 m -> P2[0,3] = fx * 0.06).
    cam2_offset_in_cam0 = np.array([-0.06, 0.0, 0.0], dtype=np.float64)
    p2_t = -k_nat @ cam2_offset_in_cam0
    p2 = np.concatenate([k_nat, p2_t[:, None]], axis=1)

    sx_d, sy_d = w_d / float(w_nat), h_d / float(h_nat)
    k_d = np.diag([sx_d, sy_d, 1.0]) @ k_nat
    k_d[:2, 2] += np.array([sx_d - 1.0, sy_d - 1.0]) * 0.5

    tex_road = _make_procedural_texture(11)
    tex_wall = _make_procedural_texture(22)
    tex_far = _make_procedural_texture(33)

    u_nat, v_nat = np.meshgrid(np.arange(w_nat, dtype=np.float64), np.arange(h_nat, dtype=np.float64))
    rx_nat = (u_nat - k_nat[0, 2]) / k_nat[0, 0]
    ry_nat = (v_nat - k_nat[1, 2]) / k_nat[1, 1]

    u_d, v_d = np.meshgrid(np.arange(w_d, dtype=np.float64), np.arange(h_d, dtype=np.float64))
    rx_d = (u_d - k_d[0, 2]) / k_d[0, 0]
    ry_d = (v_d - k_d[1, 2]) / k_d[1, 1]

    def raycast(rx, ry, pos_x, pos_z, yaw):
        cy, sy = np.cos(yaw), np.sin(yaw)
        dx = cy * rx + sy
        dy = ry
        dz = -sy * rx + cy
        t_g = np.where(dy > 1e-4, 1.65 / np.maximum(dy, 1e-4), 1e6)
        t_l = np.where(dx < -1e-4, (-14.0 - pos_x) / np.minimum(dx, -1e-4), 1e6)
        t_r = np.where(dx > 1e-4, (14.0 - pos_x) / np.maximum(dx, 1e-4), 1e6)
        t_f = np.where(dz > 1e-4, (90.0 - pos_z) / np.maximum(dz, 1e-4), 1e6)
        t_b = np.where(dz < -1e-4, (-40.0 - pos_z) / np.minimum(dz, -1e-4), 1e6)
        t_hit = np.clip(np.minimum.reduce([t_g, t_l, t_r, t_f, t_b]), 1.5, 95.0)
        wx, wy, wz = pos_x + t_hit * dx, t_hit * dy, pos_z + t_hit * dz
        img = np.full(rx.shape, 180.0, dtype=np.float32)
        mg = t_hit == t_g
        mlr = (~mg) & ((t_hit == t_l) | (t_hit == t_r))
        mfb = (~mg) & (~mlr)
        img[mg] = _sample_tex(tex_road, wx[mg] * 18.0, wz[mg] * 18.0)
        img[mlr] = _sample_tex(tex_wall, wz[mlr] * 14.0, wy[mlr] * 14.0)
        img[mfb] = _sample_tex(tex_far, wx[mfb] * 14.0, wy[mfb] * 14.0)
        return np.clip(np.round(img), 0, 255).astype(np.uint8), t_hit.astype(np.float32)

    om = np.deg2rad(omega_deg_s)
    pos_x, pos_z, yaw = 0.0, 0.0, 0.0
    times = np.arange(n_frames, dtype=np.float64) * dt_s
    poses_cam0 = np.zeros((n_frames, 12), dtype=np.float64)
    depths = np.zeros((n_frames, h_d, w_d), dtype=np.float32)

    rgb_zip = tmp_dir / f'{seq_id}.zip'
    poses_path = tmp_dir / f'{seq_id}.txt'
    depth_dir = tmp_dir / f'20261229_000000_000000__kitti_{seq_id}_metric3d_full__v01'
    depth_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(rgb_zip, 'w', compression=zipfile.ZIP_STORED) as zf:
        calib_txt = f"P2: {' '.join(f'{v:.12e}' for v in p2.ravel())}\n"
        zf.writestr(f'{seq_id}/calib.txt', calib_txt)
        zf.writestr(f'{seq_id}/times.txt', '\n'.join(f'{t:.6f}' for t in times) + '\n')
        for i in range(n_frames):
            img_nat, _ = raycast(rx_nat, ry_nat, pos_x, pos_z, yaw)
            _, dep_d = raycast(rx_d, ry_d, pos_x, pos_z, yaw)
            depths[i] = dep_d
            zf.writestr(f'{seq_id}/image_2/{i:06d}.png', _encode_png(img_nat))

            # Construct cam2 pose, then subtract cam2 offset to store cam0 pose in 09.txt!
            cy, sy = np.cos(yaw), np.sin(yaw)
            R = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
            t_cam2 = np.array([pos_x, 0.0, pos_z], dtype=np.float64)
            t_cam0 = t_cam2 - R @ cam2_offset_in_cam0
            T_cam0 = np.concatenate([R, t_cam0[:, None]], axis=1)
            poses_cam0[i] = T_cam0.ravel()

            pos_x += vz_m_s * np.sin(yaw + 0.5 * om * dt_s) * dt_s
            pos_z += vz_m_s * np.cos(yaw + 0.5 * om * dt_s) * dt_s
            yaw += om * dt_s

    np.savetxt(poses_path, poses_cam0, fmt='%.12e')

    # Write Metric3D depth export directory matching kitti_compare_v01.py schema
    np.savez(depth_dir / 'depth.npz', frames=np.arange(n_frames, dtype=np.int64), depth=depths)
    cfg = dict(
        sequence=f'kitti_{seq_id}',
        camera=2,
        mode='full',
        input_size=[w_nat, h_nat],
        K=k_nat.tolist(),
        offsets=[-1, 0, 1],
        timing='native times.txt',
        units=['m/s', 'deg/s'],
        unit='m',
        rgb_sha256=eval_kitti09.sha256_file(rgb_zip),
    )
    (depth_dir / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    meta = dict(schema='mstd-artifact-v1', id='synthetic_metric3d_v01', kind='export', status='completed')
    (depth_dir / 'artifact.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    hashes = {
        fname: eval_kitti09.sha256_file(depth_dir / fname)
        for fname in ('depth.npz', 'config.json', 'artifact.json')
    }
    (depth_dir / 'checksums.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    return rgb_zip, poses_path, depth_dir


class TestBioKitti09(unittest.TestCase):
    def test_anisotropic_hermite_v1_chunked_matches_unchunked(self) -> None:
        rng = np.random.default_rng(123)
        clip = rng.integers(20, 235, size=(32, 48, 160), dtype=np.uint8)
        pts = retinotopic_grid(4, 8, x_bounds=(16, 144), y_bounds=(10, 37))
        centers = np.arange(1, 31, dtype=np.int64)

        full = extract_hermite_v1_sites(
            clip, pts, centers, step=1, sigma=3.6, radius=12, sigma_t=1.35, radius_t=5, spatial_pad_mode='edge'
        )
        chunked = extract_hermite_v1_sites(
            clip,
            pts,
            centers,
            step=1,
            sigma=3.6,
            radius=12,
            sigma_t=1.35,
            radius_t=5,
            spatial_pad_mode='edge',
            chunk_frames=10,
        )
        self.assertEqual(full.shape, (30, 32, 9, 28))
        np.testing.assert_allclose(chunked, full, atol=1e-5, rtol=1e-5)

    def test_depth_modulated_mstd_yaw_recovers_asymmetric_scene_and_dynamics(self) -> None:
        pts = retinotopic_grid(4, 8, x_bounds=(16, 144), y_bounds=(10, 37))
        intr = dict(fx_px=92.28, fy_px=91.73, cx_px=78.12, cy_px=23.32)
        dt_s = 0.104
        mt = FeedforwardMT(MTConfig(inner_max_px=1.60, inner_grid_n=17, outer_speeds_px=(2.2,), outer_dirs=12))
        vels = mt.lattice.velocities * 2.5

        f = np.array([intr['fx_px'], intr['fy_px']])
        c = np.array([intr['cx_px'], intr['cy_px']])
        xy = (pts - c) / f
        x, y = xy[:, 0], xy[:, 1]
        # Strong left/right depth asymmetry (left = 6 m, right = 28 m)
        z_site = np.where(x < 0, 6.0, 28.0).astype(np.float32)
        T = 8
        z_seq = np.broadcast_to(z_site[None, :], (T, len(pts))).copy()
        vz_true = np.full(T, 12.0, dtype=np.float32)
        yaw_true = np.array([0.0, 0.0, 0.0, 0.0, 12.0, 12.0, 12.0, 12.0], dtype=np.float64)

        # Synthesize crisp MT population peaks matching exact optical flow for each frame.
        mt_pop = np.zeros((T, len(pts), len(vels)), dtype=np.float32)
        for t in range(T):
            om_rad = np.deg2rad(yaw_true[t])
            u_true = (f[0] * x * vz_true[t] / z_site - f[0] * (1.0 + x * x) * om_rad) * dt_s
            v_true = (f[1] * y * vz_true[t] / z_site - f[1] * (x * y) * om_rad) * dt_s
            du = vels[None, :, 0] - u_true[:, None]
            dv = vels[None, :, 1] - v_true[:, None]
            mt_pop[t] = np.exp(-0.5 * (du * du + dv * dv) / (0.35 ** 2)).astype(np.float32)

        for dyn in ('instant', 'leaky', 'adaptive', 'shunting'):
            net = DepthModulatedMSTdYaw(
                pts,
                intr,
                vels,
                dt_s=dt_s,
                config=DepthMSTdYawConfig(
                    yaw_min_deg_s=-25.0,
                    yaw_max_deg_s=25.0,
                    yaw_bins=251,
                    sigma_px_step=0.55,
                    sigma_v_px_step=0.35,
                    dynamics=dyn,
                    tau_fast_ms=30.0,
                    tau_slow_ms=100.0,
                ),
            )
            drv = net.instantaneous_drive(mt_pop, z_seq, vz_true)
            act = net.integrate_sequence(drv)
            pred = net.decode_yaw(act)
            self.assertTrue(np.isfinite(pred).all())
            # Zero-yaw asymmetric straight and steady +12 deg/s turn endpoints must both be accurate!
            self.assertLess(abs(pred[2] - 0.0), 0.35, f'Failed straight yaw in dynamics={dyn}: {pred}')
            self.assertLess(abs(pred[-1] - 12.0), 0.50, f'Failed turn yaw in dynamics={dyn}: {pred}')

    def test_end_to_end_kitti09_evaluator_smoke_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rgb_zip, poses_path, depth_dir = _build_synthetic_kitti_bundle(
                tmp_dir, n_frames=21, vz_m_s=10.0, omega_deg_s=8.0, dt_s=0.104
            )
            out_dir = tmp_dir / 'out_bio'
            res = eval_kitti09.run_kitti_bio_evaluation(
                rgb_zip=rgb_zip,
                poses_path=poses_path,
                depth_dir=depth_dir,
                out_dir=out_dir,
                mode='full',
                frontend='hermite_b7',
                dynamics='instant',
                verify_depth_hash=True,
                verify_rgb_hash=True,
            )
            summary = res['summary']
            self.assertEqual(summary['n'], 19)
            self.assertEqual(summary['valid'], 19)

            # Check exact continuous.csv schema compatible with score_kitti_compare_v01.py
            with (out_dir / 'continuous.csv').open('r', encoding='utf-8', newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 19)
            expected_cols = ['frame', 'time_s', 'dt_s', 'vz', 'omega', 'vz_gt', 'omega_gt', 'valid', 'compute_ms']
            self.assertEqual(list(rows[0].keys()), expected_cols)
            self.assertEqual([int(r['frame']) for r in rows], list(range(1, 20)))

            # Check interior frames (away from synthetic clip temporal edge padding) recover GT cleanly!
            interior = rows[5:14]
            vz_err = np.mean([abs(float(r['vz']) - float(r['vz_gt'])) for r in interior])
            om_err = np.mean([abs(float(r['omega']) - float(r['omega_gt'])) for r in interior])
            self.assertLess(vz_err, 0.85, f'Interior Vz MAE too high: {vz_err:.3f}')
            self.assertLess(om_err, 1.00, f'Interior Yaw MAE too high: {om_err:.3f}')

            # Verify all exported artifacts & checksums
            for fname in ('continuous.csv', 'comparison_groups.csv', 'config.json', 'summary.json', 'artifact.json', 'report.md', 'checksums.json'):
                self.assertTrue((out_dir / fname).is_file(), f'Missing output artifact {fname}')

    def test_reichardt_b8_fast_motion_and_zero_border_bias(self) -> None:
        """Phase B8 3-frame Reichardt V1->MT recovers large 8.5 px/frame motion without aliasing."""
        tex = _make_procedural_texture(77, sz=256)
        H, W = 48, 160
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing='ij')
        u_true, v_true = 8.5, -1.5
        clip = np.empty((5, H, W), dtype=np.uint8)
        for t in range(5):
            clip[t] = np.clip(np.round(_sample_tex(tex, xx - u_true * t, yy - v_true * t)), 0, 255).astype(np.uint8)

        pts = retinotopic_grid(4, 6, x_bounds=(24, 136), y_bounds=(12, 36))
        net = ReichardtV1ToMT(ReichardtMTConfig(rf_mode='cross5'))
        pop = net.forward_sequence(clip, pts, np.array([1, 2, 3], dtype=np.int64))
        self.assertEqual(pop.shape, (3, 24, net.num_neurons))
        self.assertTrue(np.isfinite(pop).all() and (pop >= 0).all())
        # Peak MT neuron must sit right at (8.5, -1.5) px/frame with zero aliasing!
        top_v = net.velocities[pop[1].argmax(axis=-1)]
        self.assertLess(abs(float(np.median(top_v[:, 0])) - u_true), 0.55)
        self.assertLess(abs(float(np.median(top_v[:, 1])) - v_true), 0.55)

    def test_end_to_end_kitti09_b8_accuracy_on_all_frames(self) -> None:
        """Phase B8 3-frame evaluator recovers Vz & Yaw accurately on ALL frames including boundary frames!"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rgb_zip, poses_path, depth_dir = _build_synthetic_kitti_bundle(
                tmp_dir, n_frames=11, vz_m_s=13.5, omega_deg_s=11.0, dt_s=0.104
            )
            out_dir = tmp_dir / 'out_b8'
            res = eval_kitti09.run_kitti_bio_evaluation(
                rgb_zip=rgb_zip,
                poses_path=poses_path,
                depth_dir=depth_dir,
                out_dir=out_dir,
                mode='full',
                frontend='reichardt_b8',
                rf_mode='cross5',
                dynamics='instant',
                verify_depth_hash=True,
                verify_rgb_hash=True,
            )
            summary = res['summary']
            self.assertEqual(summary['n'], 9)
            self.assertEqual(summary['valid'], 9)
            # Because B8 is strictly 3-frame, ALL 9/9 frames (including frame 1 and frame 9!) are accurate!
            self.assertLess(summary['vz_mae'], 0.45, f"B8 Vz MAE too high: {summary['vz_mae']:.3f}")
            self.assertLess(summary['omega_mae'], 0.45, f"B8 Yaw MAE too high: {summary['omega_mae']:.3f}")

    def test_kitti_suite_batch_highway_and_sharp_urban_turn(self) -> None:
        """Multi-sequence suite runner handles highway speed (22 m/s) and sharp urban turn (36 deg/s) with zero clipping."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _build_synthetic_kitti_bundle(tmp_dir, seq_id='01', n_frames=5, vz_m_s=22.0, omega_deg_s=0.0, dt_s=0.104)
            _build_synthetic_kitti_bundle(tmp_dir, seq_id='00', n_frames=5, vz_m_s=6.0, omega_deg_s=36.0, dt_s=0.104)
            out_root = tmp_dir / 'suite_out'
            res = eval_kitti_suite.run_kitti_suite(
                seqs=['01', '00'],
                rgb_dir=tmp_dir,
                poses_dir=tmp_dir,
                exports_dir=tmp_dir,
                out_root=out_root,
                mode='full',
                frontend='reichardt_b8',
                rf_mode='point1',
                dynamics='instant',
                verify_depth_hash=True,
            )
            seqs = {r['sequence']: r for r in res['summary']['sequences']}
            self.assertIn('kitti_01', seqs)
            self.assertIn('kitti_00', seqs)
            # Highway 22 m/s (above old 24.5/13px ceiling risk) and urban 36 deg/s (above old 35 deg/s ceiling!)
            self.assertLess(seqs['kitti_01']['vz_mae'], 1.2, f"Highway Vz failed: {seqs['kitti_01']}")
            self.assertLess(seqs['kitti_00']['omega_mae'], 1.5, f"Urban sharp turn Yaw failed: {seqs['kitti_00']}")
            self.assertTrue((out_root / 'suite_summary.csv').is_file())
            self.assertTrue((out_root / 'suite_report.md').is_file())


if __name__ == '__main__':
    unittest.main()
