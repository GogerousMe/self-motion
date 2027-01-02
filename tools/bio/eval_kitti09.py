"""Pure brain-inspired V1 -> MT -> MSTd evaluator on KITTI Odometry 09 (Phase B7).

Server-ready evaluator matching ``tools/kitti_compare_v01.py`` and
``tools/score_kitti_compare_v01.py`` protocol 100%:
  - Same camera-2 (P2) rectified left RGB stream from ``09.zip`` and exact
    cam0 -> cam2 pose translation.
  - Same Metric3D ``depth.npz`` (160x48, meters) identity & checksum verification.
  - Same 3-frame centered ground-truth rates (Vz forward m/s, Yaw right-turn deg/s)
    for all 1,589 valid centers (frame 1..1589).
  - Pure biological V1 -> MT -> MSTd feedforward/recurrent cascade:
      * Anisotropic continuous 3D Hermite-Gaussian V1 (magnocellular spatial scale
        matched to 10 Hz highway/urban optical flow, zero temporal aliasing).
      * Simoncelli-Heeger unit-normal degree-6 FeedforwardMT velocity population
        with 2x2 subunit pooling, direction opponency, divisive normalization, and
        within-MT lateral sharpening (128 dense retinotopic columns).
      * Pass 1: Pure visual rotational MSTd -> Depth-modulated expansion MSTd (Vz).
      * Pass 2: Reciprocal depth-modulated rotational MSTd (Kim, Angelaki &
        DeAngelis 2015) <-> Depth-modulated expansion MSTd (Vz), disambiguating
        left/right roadside depth asymmetry without matrix inversion or IRLS.
      * Optional co-driven conductance-based Izhikevich E/I spiking MSTd
        minicolumn verification (``--with-spiking``).
  - Writes ``continuous.csv`` (exact ``score_kitti_compare_v01.py`` schema),
    ``comparison_groups.csv`` (all 7 speed/yaw subgroups), ``summary.json``,
    ``config.json``, ``artifact.json``, ``checksums.json``, and ``report.md``.

Example server usage (from the bio-vision worktree root):
  PYTHONPATH=src python tools/bio/eval_kitti09.py --mode smoke
  PYTHONPATH=src python tools/bio/eval_kitti09.py --mode full
  PYTHONPATH=src python tools/bio/eval_kitti09.py --mode full --with-spiking
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Sequence, Tuple
import zipfile

import numpy as np

try:
    import cv2 as cv
except ImportError:  # pragma: no cover - fallback when OpenCV is unavailable
    cv = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mstd.bio import (  # noqa: E402
    DepthMSTdVzConfig,
    DepthMSTdYawConfig,
    DepthModulatedMSTdVz,
    DepthModulatedMSTdYaw,
    FeedforwardMT,
    MSTdConfig,
    MSTdPopulation,
    MTConfig,
    ReichardtMTConfig,
    ReichardtV1ToMT,
    SpikingCortexB82Config,
    SpikingMSTdConfig,
    SpikingPopulationLayer,
    UnifiedSpikingCortexB82,
    extract_hermite_v1_sites,
    retinotopic_grid,
)

WIDTH = 640
DEFAULT_RGB_ZIP = Path('/data/workspace/WYQ/datasets/KITTI/rgb/09.zip')
DEFAULT_POSES = Path('/data/workspace/WYQ/datasets/KITTI/KITTI_POSE/dataset/poses/09.txt')
DEFAULT_DEPTH_DIR = Path('/data/workspace/WYQ/mstd/code/exports/20261228_193933_152529__kitti_09_metric3d_full__v01')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def make_stamp() -> str:
    return datetime.now().strftime('%Y%m%d_%H%M%S_%f')


def _decode_gray_resized(png_bytes: bytes, mid_size_wh: Tuple[int, int], out_size_wh: Tuple[int, int]) -> np.ndarray:
    """Decode PNG bytes to grayscale resized via 640xH_mid -> (W_d, H_d) matching kitti_compare_v01."""
    if cv is not None:
        buf = np.frombuffer(png_bytes, np.uint8)
        bgr = cv.imdecode(buf, cv.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('Failed to decode PNG frame with OpenCV')
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
        mid = cv.resize(gray, mid_size_wh, interpolation=cv.INTER_AREA)
        return cv.resize(mid, out_size_wh, interpolation=cv.INTER_AREA)
    if Image is not None:
        with Image.open(io.BytesIO(png_bytes)) as im:
            g = im.convert('L')
            mid = g.resize(mid_size_wh, Image.Resampling.BOX)
            out = mid.resize(out_size_wh, Image.Resampling.BOX)
            return np.asarray(out, dtype=np.uint8)
    raise RuntimeError('Either OpenCV (cv2) or Pillow (PIL) is required to decode KITTI PNGs')


def _decode_native_hw(png_bytes: bytes) -> Tuple[int, int]:
    if cv is not None:
        buf = np.frombuffer(png_bytes, np.uint8)
        bgr = cv.imdecode(buf, cv.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('Failed to decode first PNG frame')
        return int(bgr.shape[0]), int(bgr.shape[1])
    if Image is not None:
        with Image.open(io.BytesIO(png_bytes)) as im:
            w, h = im.size
            return int(h), int(w)
    raise RuntimeError('Either OpenCV (cv2) or Pillow (PIL) is required')


class KittiSequence:
    """Exact replica of ``kitti_compare_v01.Sequence`` for camera-2 KITTI odometry."""

    def __init__(self, archive_path: Path, poses_path: Path, camera: int = 2) -> None:
        self.archive_path = Path(archive_path)
        self.poses_path = Path(poses_path)
        self.archive = zipfile.ZipFile(self.archive_path)
        directories = {n.rsplit('/', 1)[0] for n in self.archive.namelist() if n.endswith('/calib.txt')}
        if len(directories) != 1:
            raise ValueError(f'Expected one sequence directory containing calib.txt, got {directories}')
        folder = directories.pop()
        self.camera = int(camera)
        pattern = re.escape(f'{folder}/image_{self.camera}/') + r'\d{6}\.png'
        self.frames = sorted(n for n in self.archive.namelist() if re.fullmatch(pattern, n))
        if [Path(n).stem for n in self.frames] != [f'{i:06d}' for i in range(len(self.frames))]:
            raise ValueError('Frame index sequence in zip is non-contiguous or invalid')
        self.times = np.loadtxt(io.BytesIO(self.archive.read(f'{folder}/times.txt')), dtype=np.float64)
        raw = np.loadtxt(self.poses_path, dtype=np.float64)
        if (
            len(self.frames) < 3
            or self.times.shape != (len(self.frames),)
            or raw.shape != (len(self.frames), 12)
            or not np.isfinite(raw).all()
            or not np.isfinite(self.times).all()
            or not np.all(np.diff(self.times) > 0)
        ):
            raise ValueError('RGB frame count, times.txt, and pose count/values mismatch')
        calib = dict(
            line.split(':', 1)
            for line in self.archive.read(f'{folder}/calib.txt').decode().splitlines()
            if ':' in line
        )
        projection = np.fromstring(calib[f'P{self.camera}'], sep=' ', dtype=np.float64).reshape(3, 4)
        self.k_native = projection[:, :3]
        self.poses = raw.reshape(-1, 3, 4)
        # Translate camera-0 poses to rectified camera-2 center using P2[:, 3].
        center = -np.linalg.solve(self.k_native, projection[:, 3])
        self.poses[:, :, 3] += self.poses[:, :, :3] @ center

        self.native = _decode_native_hw(self.archive.read(self.frames[0]))
        h, w = self.native
        self.size = (WIDTH, int(round(h * WIDTH / w)))
        sx, sy = self.size[0] / w, self.size[1] / h
        self.k = np.diag([sx, sy, 1.0]) @ self.k_native
        self.k[:2, 2] += np.array([sx - 1.0, sy - 1.0]) * 0.5
        self.name = 'kitti_' + self.archive_path.stem

    def close(self) -> None:
        self.archive.close()

    def load_gray_clip(self, frame_indices: Sequence[int], out_size_wh: Tuple[int, int]) -> np.ndarray:
        """Decode and resize requested frames into uint8 array of shape (len(frame_indices), H_d, W_d)."""
        out_w, out_h = int(out_size_wh[0]), int(out_size_wh[1])
        clip = np.empty((len(frame_indices), out_h, out_w), dtype=np.uint8)
        for idx, frame_id in enumerate(frame_indices):
            clip[idx] = _decode_gray_resized(self.archive.read(self.frames[int(frame_id)]), self.size, (out_w, out_h))
        return clip


def gt_rates(poses_triplet: np.ndarray, dt_2frame: float) -> Tuple[float, float]:
    """Exact 3-frame centered KITTI rates matching ``kitti_compare_v01.rates``."""
    first, center, last = poses_triplet
    world_delta = last[:3, 3] - first[:3, 3]
    rotation = first[:3, :3].T @ last[:3, :3]
    vz_gt = float((center[:3, :3].T @ world_delta)[2] / dt_2frame)
    omega_gt = float(np.degrees(np.arctan2(rotation[0, 2], rotation[2, 2])) / dt_2frame)
    return vz_gt, omega_gt


def load_metric3d_depth(
    depth_dir: Path,
    seq: KittiSequence,
    *,
    verify_checksums: bool = True,
    verify_rgb_hash: bool = False,
) -> Tuple[Dict[int, np.ndarray], Tuple[int, int], str | None]:
    """Load and verify Metric3D depth.npz exported by ``kitti_compare_v01.py``."""
    folder = Path(depth_dir)
    npz_path = folder / 'depth.npz'
    if not npz_path.is_file():
        raise FileNotFoundError(f'Missing depth.npz in {folder}')

    parent_id = None
    if verify_checksums:
        meta = json.loads((folder / 'artifact.json').read_text(encoding='utf-8'))
        hashes = json.loads((folder / 'checksums.json').read_text(encoding='utf-8'))
        for fname in ('depth.npz', 'config.json', 'artifact.json'):
            if sha256_file(folder / fname) != hashes[fname]:
                raise ValueError(f'Depth artifact checksum mismatch: {fname}')
        dc = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        if meta.get('status') != 'completed':
            raise ValueError(f'Depth artifact not completed: {meta.get("status")}')
        if int(dc['camera']) != seq.camera or dc.get('unit') != 'm':
            raise ValueError('Depth camera or unit mismatch')
        if not np.allclose(np.asarray(dc['K'], dtype=np.float64), seq.k, atol=1e-6, rtol=1e-6):
            raise ValueError('Depth intrinsics K mismatch with KITTI sequence')
        if verify_rgb_hash and dc.get('rgb_sha256') and dc['rgb_sha256'] != sha256_file(seq.archive_path):
            raise ValueError('Depth rgb_sha256 mismatch with 09.zip')
        parent_id = meta.get('id')
    elif (folder / 'artifact.json').is_file():
        parent_id = json.loads((folder / 'artifact.json').read_text(encoding='utf-8')).get('id')

    with np.load(npz_path, allow_pickle=False) as data:
        frames = data['frames'].tolist()
        depth_arr = np.asarray(data['depth'], dtype=np.float32)
    if depth_arr.ndim != 3 or len(frames) != len(depth_arr):
        raise ValueError(f'Unexpected depth.npz shape: {depth_arr.shape}')
    if not np.isfinite(depth_arr).all() or (depth_arr <= 0).any():
        raise ValueError('Non-finite or non-positive values in depth.npz')
    h_d, w_d = int(depth_arr.shape[1]), int(depth_arr.shape[2])
    depth_map = {int(f): depth_arr[i] for i, f in enumerate(frames)}
    return depth_map, (w_d, h_d), parent_id


def scaled_intrinsics(k_640: np.ndarray, size_640_wh: Tuple[int, int], out_size_wh: Tuple[int, int]) -> dict:
    """Exact pixel-center intrinsics scaling from 640xH_mid to (W_d, H_d)."""
    sx = out_size_wh[0] / float(size_640_wh[0])
    sy = out_size_wh[1] / float(size_640_wh[1])
    k_d = np.diag([sx, sy, 1.0]) @ k_640
    k_d[:2, 2] += np.array([sx - 1.0, sy - 1.0]) * 0.5
    return dict(
        fx_px=float(k_d[0, 0]),
        fy_px=float(k_d[1, 1]),
        cx_px=float(k_d[0, 2]),
        cy_px=float(k_d[1, 2]),
    )


def score_predictions(
    vz_pred: np.ndarray,
    omega_pred: np.ndarray,
    vz_gt: np.ndarray,
    omega_gt: np.ndarray,
    compute_ms: np.ndarray,
    model_name: str = 'bio_b7',
) -> List[dict]:
    """Compute exact 7-group metrics matching ``tools/score_kitti_compare_v01.py``."""
    vz_p = np.asarray(vz_pred, dtype=np.float64)
    om_p = np.asarray(omega_pred, dtype=np.float64)
    vz_g = np.asarray(vz_gt, dtype=np.float64)
    om_g = np.asarray(omega_gt, dtype=np.float64)
    ms = np.asarray(compute_ms, dtype=np.float64)
    valid = np.isfinite(vz_p) & np.isfinite(om_p)
    abs_yaw = np.abs(om_g)
    groups = [
        ('all', np.ones(len(vz_g), dtype=bool)),
        ('abs_yaw_under_1', abs_yaw < 1.0),
        ('abs_yaw_1_to_5', (abs_yaw >= 1.0) & (abs_yaw < 5.0)),
        ('abs_yaw_at_least_5', abs_yaw >= 5.0),
        ('speed_under_5', vz_g < 5.0),
        ('speed_5_to_10', (vz_g >= 5.0) & (vz_g < 10.0)),
        ('speed_at_least_10', vz_g >= 10.0),
    ]
    rows: List[dict] = []
    for gname, mask in groups:
        n_total = int(mask.sum())
        m = mask & valid
        n_valid = int(m.sum())
        if n_valid > 0:
            dvz = vz_p[m] - vz_g[m]
            dom = om_p[m] - om_g[m]
            row = dict(
                model=model_name,
                scope='available',
                group=gname,
                frames=n_total,
                valid=n_valid,
                vz_mae=float(np.mean(np.abs(dvz))),
                vz_p95=float(np.percentile(np.abs(dvz), 95)),
                vz_bias=float(np.mean(dvz)),
                omega_mae=float(np.mean(np.abs(dom))),
                omega_p95=float(np.percentile(np.abs(dom), 95)),
                omega_bias=float(np.mean(dom)),
                compute_ms_p50=float(np.median(ms[m])),
            )
        else:
            row = dict(
                model=model_name,
                scope='available',
                group=gname,
                frames=n_total,
                valid=0,
                vz_mae=float('nan'),
                vz_p95=float('nan'),
                vz_bias=float('nan'),
                omega_mae=float('nan'),
                omega_p95=float('nan'),
                omega_bias=float('nan'),
                compute_ms_p50=float('nan'),
            )
        rows.append(row)
    return rows


def find_baseline_comparison_csv(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_file() else None
    search_roots = [ROOT, ROOT.parent / 'code']
    candidates: List[Path] = []
    for base in search_roots:
        kdir = base / 'outputs' / 'comparisons' / 'kitti'
        if kdir.is_dir():
            candidates.extend(kdir.glob('*kitti_09__model_comparison*/comparison.csv'))
    candidates = sorted(set(candidates))
    return candidates[-1] if candidates else None


def load_baseline_all_rows(csv_path: Path | None) -> List[dict]:
    if csv_path is None or not csv_path.is_file():
        return []
    out: List[dict] = []
    with csv_path.open('r', encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r.get('scope') == 'common' and r.get('group') == 'all':
                out.append(dict(
                    model=r['model'],
                    valid=int(r['valid']),
                    frames=int(r['frames']),
                    vz_mae=float(r['vz_mae']),
                    vz_p95=float(r['vz_p95']),
                    vz_bias=float(r['vz_bias']),
                    omega_mae=float(r['omega_mae']),
                    omega_p95=float(r['omega_p95']),
                    omega_bias=float(r['omega_bias']),
                    compute_ms_p50=float(r['compute_ms_p50']),
                ))
    return out


def load_mstd4107_baseline_row() -> dict | None:
    """Detect optional mainline mstd4107 KITTI 09 export in sibling exports/ for side-by-side table."""
    for base in (ROOT, ROOT.parent / 'code'):
        edir = base / 'exports'
        if not edir.is_dir():
            continue
        cands = sorted(edir.glob('*kitti_09_mstd4107*full*/continuous.csv'))
        if not cands:
            continue
        with cands[-1].open('r', encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        vz = np.array([float(r['vz']) for r in rows])
        om = np.array([float(r['omega']) for r in rows])
        vzg = np.array([float(r['vz_gt']) for r in rows])
        omg = np.array([float(r['omega_gt']) for r in rows])
        ms = np.array([float(r['compute_ms']) for r in rows])
        ok = np.isfinite(vz) & np.isfinite(om)
        if not ok.any():
            continue
        dv = vz[ok] - vzg[ok]
        do = om[ok] - omg[ok]
        return dict(
            model='mstd4107_native (main)',
            valid=int(ok.sum()),
            frames=len(rows),
            vz_mae=float(np.mean(np.abs(dv))),
            vz_p95=float(np.percentile(np.abs(dv), 95)),
            vz_bias=float(np.mean(dv)),
            omega_mae=float(np.mean(np.abs(do))),
            omega_p95=float(np.percentile(np.abs(do), 95)),
            omega_bias=float(np.mean(do)),
            compute_ms_p50=float(np.median(ms[ok])),
        )
    return None


def run_kitti_bio_evaluation(
    *,
    rgb_zip: Path,
    poses_path: Path,
    depth_dir: Path,
    out_dir: Path | None = None,
    mode: str = 'full',
    smoke_frames: int = 61,
    frontend: str = 'reichardt_b8',
    rf_mode: str = 'cross5',
    mstd_top_k: int = 16,
    outer_u_max_px: float = 16.0,
    vz_max_m_s: float = 32.5,
    yaw_max_deg_s: float = 45.0,
    sigma_s: float = 3.6,
    radius_s: int | None = None,
    sigma_t: float = 1.35,
    radius_t: int | None = None,
    dynamics: str = 'adaptive',
    with_spiking: bool = False,
    spiking_seeds: Tuple[int, ...] = (11, 22, 33),
    verify_depth_hash: bool = True,
    verify_rgb_hash: bool = False,
    chunk_frames: int = 256,
    baseline_csv: Path | None = None,
) -> dict:
    """Execute end-to-end pure brain-inspired V1 -> MT -> MSTd evaluation on KITTI 09."""
    if mode not in ('smoke', 'full'):
        raise ValueError(f'Unsupported mode: {mode}')
    if frontend not in ('spiking_b82', 'reichardt_b8', 'hermite_b7'):
        raise ValueError(f'Unsupported frontend: {frontend}')
    if dynamics not in ('instant', 'leaky', 'adaptive', 'shunting'):
        raise ValueError(f'Unsupported dynamics: {dynamics}')

    is_b82 = frontend == 'spiking_b82'
    is_b8 = frontend == 'reichardt_b8'
    model_tag = 'bio_b82' if is_b82 else ('bio_b8' if is_b8 else 'bio_b7')
    rs = int(round(3.5 * sigma_s)) if radius_s is None else int(radius_s)
    rt = 1 if (is_b8 or is_b82) else (int(round(3.7 * sigma_t)) if radius_t is None else int(radius_t))

    seq = KittiSequence(rgb_zip, poses_path, camera=2)
    try:
        depth_map, (w_d, h_d), depth_parent_id = load_metric3d_depth(
            depth_dir,
            seq,
            verify_checksums=verify_depth_hash,
            verify_rgb_hash=verify_rgb_hash,
        )
        all_centers = list(range(1, len(seq.frames) - 1))
        if mode == 'smoke':
            n_c = min(int(smoke_frames), len(all_centers))
            centers = all_centers[:n_c]
            load_end = min(len(seq.frames), centers[-1] + rt + 2)
            load_indices = list(range(0, load_end))
        else:
            centers = all_centers
            load_indices = list(range(len(seq.frames)))

        missing_depth = set(centers) - depth_map.keys()
        if missing_depth:
            raise ValueError(f'Depth artifact missing {len(missing_depth)} required center frames')

        intr = scaled_intrinsics(seq.k, seq.size, (w_d, h_d))
        dt_med = float(np.median(np.diff(seq.times)))
        vel_scale = 1.0 if is_b8 else float(sigma_s / sigma_t)

        # 128 dense retinotopic columns uniformly tiling the interior visual field.
        # Compact B8 Gabor RFs safely extend lower into y=38..41 (highest Vz radial leverage).
        x_lo = max(10, int(round(0.0875 * w_d)))
        x_hi = min(w_d - 11, int(round(0.90625 * w_d)))
        if is_b8 or is_b82:
            y_lo = max(5, int(round(0.167 * h_d)))
            y_hi = min(h_d - 5, int(round(0.854 * h_d)))
        else:
            y_lo = max(6, int(round(0.208 * h_d)))
            y_hi = min(h_d - 7, int(round(0.771 * h_d)))
        pts = retinotopic_grid(8, 16, x_bounds=(x_lo, x_hi), y_bounds=(y_lo, y_hi))

        print(
            f'[KITTI {model_tag.upper()}] seq={seq.name} frontend={frontend} mode={mode} '
            f'centers={len(centers)}/{len(all_centers)} canvas={w_d}x{h_d} dt_med={dt_med:.4f}s '
            + (
                f'all_spiking={with_spiking or is_b82}'
                if is_b82
                else (f'rf_mode={rf_mode}' if is_b8 else f'sigma_s={sigma_s} sigma_t={sigma_t} (scale={vel_scale:.2f})')
            ),
            flush=True,
        )

        # 1. Decode & resize RGB sequence to grayscale (W_d, H_d)
        t_dec0 = time.perf_counter()
        gray_clip = seq.load_gray_clip(load_indices, (w_d, h_d))
        t_decode_s = time.perf_counter() - t_dec0
        print(f'  Decoded {len(load_indices)} frames in {t_decode_s:.2f}s', flush=True)

        # Ground truth & per-frame dt normalization
        centers_arr = np.asarray(centers, dtype=np.int64)
        vz_gt = np.empty(len(centers), dtype=np.float64)
        omega_gt = np.empty(len(centers), dtype=np.float64)
        dt_2f = np.empty(len(centers), dtype=np.float64)
        time_s = np.empty(len(centers), dtype=np.float64)
        for idx, j in enumerate(centers):
            dt_two = float(seq.times[j + 1] - seq.times[j - 1])
            vz_g, om_g = gt_rates(seq.poses[j - 1 : j + 2], dt_two)
            vz_gt[idx] = vz_g
            omega_gt[idx] = om_g
            dt_2f[idx] = dt_two
            time_s[idx] = float(seq.times[j])
        dt_ratio = dt_med / (0.5 * dt_2f)

        z_pts = np.empty((len(centers), len(pts)), dtype=np.float32)
        for idx, j in enumerate(centers):
            z_pts[idx] = depth_map[j][pts[:, 1], pts[:, 0]]

        # Branch for Unified All-Spiking B8.2 (strictly causal, exact Heeger, ON/OFF LIF V1 -> LIF MT -> Izhikevich MSTd)
        if is_b82:
            t_init0 = time.perf_counter()
            b82_cfg = SpikingCortexB82Config(
                spiking_v1=True,
                spiking_mt=True,
                spiking_mstd=True,
                mstd_top_k=int(mstd_top_k),
                seed=42,
            )
            cortex = UnifiedSpikingCortexB82(b82_cfg)
            delay_f = cortex.delay_frames(dt_med)
            t_init_s = time.perf_counter() - t_init0

            # Strictly causal midpoint depth 0.5 * (Z(t - delay) + Z(t))
            z_mid = np.empty_like(z_pts)
            for idx, j in enumerate(centers):
                j_prev = max(0, j - delay_f)
                if j_prev in depth_map:
                    z_mid[idx] = 0.5 * (depth_map[j_prev][pts[:, 1], pts[:, 0]] + z_pts[idx])
                else:
                    z_mid[idx] = z_pts[idx]

            t_pipe0 = time.perf_counter()
            t_v1mt0 = time.perf_counter()
            pop0, pop1, v1mt_tel = cortex.forward_v1_mt_sequence(gray_clip, pts, centers_arr, delay=delay_f)
            t_v1_s = 0.0
            t_mt_s = time.perf_counter() - t_v1mt0

            t_mstd_0 = time.perf_counter()
            mstd_res = cortex.run_mstd(
                pop0,
                pop1,
                z_mid,
                pts,
                intr,
                delay_dt_s=dt_med * delay_f,
                frame_dt_s=dt_med,
                vz_max_m_s=float(vz_max_m_s),
                yaw_max_deg_s=float(yaw_max_deg_s),
                dynamics=dynamics,
            )
            t_mstd_s = time.perf_counter() - t_mstd_0
            t_pipe_s = time.perf_counter() - t_pipe0
            ms_per_frame = 1000.0 * t_pipe_s / max(len(centers), 1)
            compute_ms = np.full(len(centers), ms_per_frame, dtype=np.float64)

            # Exact causal per-frame dt ratio using strictly past interval (t_j - t_{j-delay})
            dt_causal = np.array([seq.times[j] - seq.times[max(0, j - delay_f)] for j in centers], dtype=np.float64)
            dt_ratio_b82 = (dt_med * delay_f) / np.maximum(dt_causal, 1e-6)

            omega_primary = mstd_res['omega_spiking'] * dt_ratio_b82
            vz_primary = mstd_res['vz_spiking'] * dt_ratio_b82
            omega_rate_ref = mstd_res['omega_rate'] * dt_ratio_b82
            vz_rate_ref = mstd_res['vz_rate'] * dt_ratio_b82

            mtel = mstd_res['mstd_telemetry']
            print(
                f'  B8.2 All-Spiking done in {t_pipe_s:.2f}s ({ms_per_frame:.2f} ms/frame): '
                f'V1+MT={t_mt_s:.2f}s, MSTd={t_mstd_s:.2f}s | '
                f'Hz(V1={v1mt_tel["v1_mean_hz"]:.1f}, MT={v1mt_tel["mt_mean_hz"]:.2f}/{v1mt_tel["mt_peak_hz"]:.0f}, '
                f'MSTd_Yaw={mtel["yaw"]["mean_exc_hz"]:.1f}, MSTd_Vz={mtel["vz"]["mean_exc_hz"]:.1f})',
                flush=True,
            )
            variants: Dict[str, dict] = {
                'all_spiking_v1_mt_mstd': score_predictions(vz_primary, omega_primary, vz_gt, omega_gt, compute_ms, 'bio_b82_all_spk')[0],
                'spiking_v1_mt_rate_mstd': score_predictions(vz_rate_ref, omega_rate_ref, vz_gt, omega_gt, compute_ms, 'bio_b82_rate_mstd')[0],
            }
            spiking_summary = dict(
                all_spiking_full_snn=True,
                seeds=[42],
                v1_mean_hz=v1mt_tel['v1_mean_hz'],
                v1_peak_hz=v1mt_tel['v1_peak_hz'],
                mt_mean_hz=v1mt_tel['mt_mean_hz'],
                mt_peak_hz=v1mt_tel['mt_peak_hz'],
                total_v1_spikes=v1mt_tel['total_v1_spikes'],
                total_mt_spikes=v1mt_tel['total_mt_spikes'],
                yaw_col10_mae_mean=float(np.mean(np.abs(omega_primary - omega_gt))),
                yaw_col10_mae_std=0.0,
                yaw_mean_exc_hz=float(mtel['yaw']['mean_exc_hz']),
                vz_col20_mae_mean=float(np.mean(np.abs(vz_primary - vz_gt))),
                vz_col20_mae_std=0.0,
                vz_mean_exc_hz=float(mtel['vz']['mean_exc_hz']),
            )
            vz_max = float(vz_max_m_s)
            yaw_max = float(yaw_max_deg_s)
        else:
            # Pre-wire fixed biological V1 -> MT -> MSTd synaptic weights ONCE (outside per-frame compute_ms).
            t_init0 = time.perf_counter()
            if is_b8:
                b8_net = ReichardtV1ToMT(ReichardtMTConfig(rf_mode=rf_mode, outer_u_max_px=float(outer_u_max_px)))
                vels_px_frame = b8_net.velocities.astype(np.float64)
                sig_u_mstd = 0.45
                sig_v_mstd = 0.30
            else:
                mt_cfg = MTConfig(
                    inner_max_px=1.60,
                    inner_grid_n=33,
                    outer_speeds_px=(2.0, 2.6, 3.4),
                    outer_dirs=20,
                    pooling_mode='subunit_2x2',
                    fi_kappa=200.0,
                    slow_prior=0.0,
                    opponent_weight=0.3,
                    lateral_sharpen_power=2.0,
                    unit_normal_plane=True,
                )
                mt = FeedforwardMT(mt_cfg)
                vels_px_frame = mt.lattice.velocities * vel_scale
                sig_u_mstd = 0.22 * vel_scale
                sig_v_mstd = 0.14 * vel_scale

            # Preserve exact 0.1 m/s Vz bin spacing and 0.2 deg/s (0.5 deg/s Pass-1) Yaw bin spacing.
            vz_max = float(vz_max_m_s)
            vz_bins = int(round((vz_max - (-0.5)) / 0.1)) + 1
            yaw_max = float(yaw_max_deg_s)
            yaw_bins_p1 = int(round((2.0 * yaw_max) / 0.5)) + 1
            yaw_bins_p2 = int(round((2.0 * yaw_max) / 0.2)) + 1

            mstd_yaw_vis = MSTdPopulation(
                pts,
                intr,
                vels_px_frame,
                native_to_restored_px_s=1.0 / dt_med,
                config=MSTdConfig(
                    yaw_min_deg_s=-yaw_max,
                    yaw_max_deg_s=yaw_max,
                    yaw_bins=yaw_bins_p1,
                    heading_angles_deg=(0.0,),
                    sigma_px_s=sig_u_mstd / dt_med,
                    slow_half_speed_px=100.0,
                    dt_ms=1000.0 * dt_med,
                    tau_ms=1000.0 * dt_med,
                    dynamics='leaky',
                ),
            )

            def make_vz_net(dyn: str) -> DepthModulatedMSTdVz:
                return DepthModulatedMSTdVz(
                    pts,
                    intr,
                    vels_px_frame,
                    dt_s=dt_med,
                    config=DepthMSTdVzConfig(
                        vz_min_m_s=-0.5,
                        vz_max_m_s=vz_max,
                        vz_bins=vz_bins,
                        heading_angles_deg=(0.0,),
                        sigma_px_step=sig_u_mstd,
                        sigma_v_px_step=sig_v_mstd,
                        leverage_c50=0.05,
                        dt_ms=1000.0 * dt_med,
                        tau_ms=1000.0 * dt_med,
                        dynamics=dyn,
                        tau_fast_ms=35.0,
                        tau_slow_ms=115.0,
                        adaptive_power=2.5,
                    ),
                )

            def make_yaw_net(dyn: str) -> DepthModulatedMSTdYaw:
                return DepthModulatedMSTdYaw(
                    pts,
                    intr,
                    vels_px_frame,
                    dt_s=dt_med,
                    config=DepthMSTdYawConfig(
                        yaw_min_deg_s=-yaw_max,
                        yaw_max_deg_s=yaw_max,
                        yaw_bins=yaw_bins_p2,
                        heading_angles_deg=(0.0,),
                        sigma_px_step=sig_u_mstd,
                        sigma_v_px_step=sig_v_mstd,
                        far_depth_c50_m=0.0,
                        dt_ms=1000.0 * dt_med,
                        tau_ms=1000.0 * dt_med,
                        dynamics=dyn,
                        tau_fast_ms=35.0,
                        tau_slow_ms=115.0,
                        adaptive_power=2.5,
                    ),
                )

            mstd_vz = make_vz_net(dynamics)
            mstd_yaw_rec = make_yaw_net(dynamics)
            t_init_s = time.perf_counter() - t_init0

            # 2. Pure biological V1 -> MT -> MSTd inference cascade (timed for per-frame compute_ms)
            t_pipe0 = time.perf_counter()
            if is_b8:
                t_v1mt0 = time.perf_counter()
                mt_pop = b8_net.forward_sequence(gray_clip, pts, centers_arr)
                t_v1_s = 0.0
                t_mt_s = time.perf_counter() - t_v1mt0
            else:
                t_v1_0 = time.perf_counter()
                v1_sites = extract_hermite_v1_sites(
                    gray_clip,
                    pts,
                    centers_arr,
                    step=1,
                    sigma=sigma_s,
                    radius=rs,
                    sigma_t=sigma_t,
                    radius_t=rt,
                    spatial_pad_mode='edge',
                    chunk_frames=chunk_frames,
                )
                t_v1_s = time.perf_counter() - t_v1_0
                t_mt_0 = time.perf_counter()
                mt_pop = mt.forward(v1_sites, chunk_size=256)
                t_mt_s = time.perf_counter() - t_mt_0

            # Stage 3A (Pass 1): Pure visual feedforward Yaw MSTd -> Depth-modulated Vz MSTd
            t_mstd_0 = time.perf_counter()
            drive_yaw_p1 = mstd_yaw_vis.instantaneous_drive(mt_pop)
            omega_p1_inst, _ = mstd_yaw_vis.decode_yaw(drive_yaw_p1)
            drive_vz_p1 = mstd_vz.instantaneous_drive(mt_pop, z_pts, omega_p1_inst, top_k=mstd_top_k)
            vz_p1_inst = mstd_vz.decode_vz(drive_vz_p1)

            # Stage 3B (Pass 2): Reciprocal depth-modulated MSTd (Vz -> Yaw -> Vz)
            drive_yaw_p2 = mstd_yaw_rec.instantaneous_drive(mt_pop, z_pts, vz_p1_inst, top_k=mstd_top_k)
            omega_p2_inst = mstd_yaw_rec.decode_yaw(drive_yaw_p2)
            drive_vz_p2 = mstd_vz.instantaneous_drive(mt_pop, z_pts, omega_p2_inst, top_k=mstd_top_k)

            # Primary selected dynamics readout (Pass 2 recurrent MSTd)
            act_yaw_primary = mstd_yaw_rec.integrate_sequence(drive_yaw_p2)
            act_vz_primary = mstd_vz.integrate_sequence(drive_vz_p2)
            omega_primary = mstd_yaw_rec.decode_yaw(act_yaw_primary) * dt_ratio
            vz_primary = mstd_vz.decode_vz(act_vz_primary) * dt_ratio
            t_mstd_s = time.perf_counter() - t_mstd_0
            t_pipe_s = time.perf_counter() - t_pipe0
            ms_per_frame = 1000.0 * t_pipe_s / max(len(centers), 1)
            compute_ms = np.full(len(centers), ms_per_frame, dtype=np.float64)

            print(
                f'  Pipeline done in {t_pipe_s:.2f}s ({ms_per_frame:.2f} ms/frame, init={t_init_s:.2f}s): '
                f'V1+MT={t_v1_s + t_mt_s:.2f}s, MSTd={t_mstd_s:.2f}s',
                flush=True,
            )

            # Built-in dynamics & Pass-1 vs Pass-2 ablation (zero extra V1/MT cost!)
            variants = {}
            variants['pass1_visual_yaw_instant'] = score_predictions(
                vz_p1_inst * dt_ratio, omega_p1_inst * dt_ratio, vz_gt, omega_gt, compute_ms, f'{model_tag}_p1_inst'
            )[0]
            for dyn_name in ('instant', 'adaptive', 'leaky', 'shunting'):
                y_net = make_yaw_net(dyn_name)
                v_net = make_vz_net(dyn_name)
                om_d = y_net.decode_yaw(y_net.integrate_sequence(drive_yaw_p2)) * dt_ratio
                vz_d = v_net.decode_vz(v_net.integrate_sequence(drive_vz_p2)) * dt_ratio
                variants[f'pass2_recurrent_{dyn_name}'] = score_predictions(
                    vz_d, om_d, vz_gt, omega_gt, compute_ms, f'{model_tag}_p2_{dyn_name}'
                )[0]

            # Optional Stage 4: Co-driven Izhikevich E/I Spiking MSTd Minicolumn verification
            spiking_summary = None
            if with_spiking:
                print(f'  Running Izhikevich E/I Spiking MSTd ({len(spiking_seeds)} seeds)...', flush=True)
                spk_yaw_maes, spk_vz_maes, spk_y_hz, spk_v_hz = [], [], [], []
                for sd in spiking_seeds:
                    sy_layer = SpikingPopulationLayer(
                        drive_yaw_p2.shape[1:],
                        SpikingMSTdConfig(
                            frame_ms=52,
                            dt_ms=1.0,
                            substeps=4,
                            seed=int(sd),
                            baseline_inhibition=0.82,
                            trace_tau_ms=45.0,
                            readout_smooth_sigma_bins=1.5,
                            minicolumn_size=10,
                        ),
                    )
                    tr_y, tel_y = sy_layer.run_sequence(drive_yaw_p2)
                    om_spk = sy_layer.decode_1d_peak(tr_y, mstd_yaw_rec.yaw_grid) * dt_ratio

                    sv_layer = SpikingPopulationLayer(
                        drive_vz_p2.shape[1:],
                        SpikingMSTdConfig(
                            frame_ms=52,
                            dt_ms=1.0,
                            substeps=4,
                            seed=int(sd) + 100,
                            baseline_inhibition=0.80,
                            trace_tau_ms=45.0,
                            readout_smooth_sigma_bins=1.5,
                            minicolumn_size=20,
                        ),
                    )
                    tr_v, tel_v = sv_layer.run_sequence(drive_vz_p2)
                    vz_spk = sv_layer.decode_1d_peak(tr_v, mstd_vz.vz_grid) * dt_ratio

                    spk_yaw_maes.append(float(np.mean(np.abs(om_spk - omega_gt))))
                    spk_vz_maes.append(float(np.mean(np.abs(vz_spk - vz_gt))))
                    spk_y_hz.append(float(tel_y['mean_exc_hz']))
                    spk_v_hz.append(float(tel_v['mean_exc_hz']))

                spiking_summary = dict(
                    seeds=list(spiking_seeds),
                    yaw_col10_mae_mean=float(np.mean(spk_yaw_maes)),
                    yaw_col10_mae_std=float(np.std(spk_yaw_maes)),
                    yaw_mean_exc_hz=float(np.mean(spk_y_hz)),
                    vz_col20_mae_mean=float(np.mean(spk_vz_maes)),
                    vz_col20_mae_std=float(np.std(spk_vz_maes)),
                    vz_mean_exc_hz=float(np.mean(spk_v_hz)),
                )
                print(
                    f'  Spiking MSTd: Vz={spiking_summary["vz_col20_mae_mean"]:.3f}±{spiking_summary["vz_col20_mae_std"]:.3f} m/s '
                    f'({spiking_summary["vz_mean_exc_hz"]:.1f} Hz), '
                    f'Yaw={spiking_summary["yaw_col10_mae_mean"]:.3f}±{spiking_summary["yaw_col10_mae_std"]:.3f} deg/s '
                    f'({spiking_summary["yaw_mean_exc_hz"]:.1f} Hz)',
                    flush=True,
                )

        # Primary 7-group metrics
        group_rows = score_predictions(vz_primary, omega_primary, vz_gt, omega_gt, compute_ms, model_tag)
        all_row = group_rows[0]

        # Prepare output directory
        if out_dir is None:
            out_dir = ROOT / 'outputs' / 'bio_kitti09' / f'{make_stamp()}__{seq.name}_{model_tag}_{mode}__v01'
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Write continuous.csv (100% compatible with tools/score_kitti_compare_v01.py!)
        cont_rows = [
            dict(
                frame=int(centers[i]),
                time_s=float(time_s[i]),
                dt_s=float(dt_2f[i]),
                vz=float(vz_primary[i]),
                omega=float(omega_primary[i]),
                vz_gt=float(vz_gt[i]),
                omega_gt=float(omega_gt[i]),
                valid=bool(np.isfinite(vz_primary[i]) and np.isfinite(omega_primary[i])),
                compute_ms=float(compute_ms[i]),
            )
            for i in range(len(centers))
        ]
        with (out_dir / 'continuous.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(cont_rows[0].keys()))
            w.writeheader()
            w.writerows(cont_rows)

        # 2. Write comparison_groups.csv
        with (out_dir / 'comparison_groups.csv').open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
            w.writeheader()
            w.writerows(group_rows)

        # 3. Write config.json & summary.json
        cfg_payload = dict(
            sequence=seq.name,
            camera=seq.camera,
            mode=mode,
            model=model_tag,
            frontend=frontend,
            rf_mode=rf_mode if is_b8 else 'subunit_2x2',
            mstd_top_k=int(mstd_top_k),
            outer_u_max_px=float(outer_u_max_px),
            vz_max_m_s=float(vz_max),
            yaw_max_deg_s=float(yaw_max),
            input_size=list(seq.size),
            canvas_wh=[w_d, h_d],
            K=seq.k.tolist(),
            K_canvas=intr,
            dt_med_s=dt_med,
            sigma_s=sigma_s,
            radius_s=rs,
            sigma_t=sigma_t,
            radius_t=rt,
            velocity_scale=vel_scale,
            dynamics=dynamics,
            num_columns=int(len(pts)),
            with_spiking=bool(with_spiking),
            depth_dir=str(depth_dir),
            depth_parent_id=depth_parent_id,
            units=['m/s', 'deg/s'],
        )
        (out_dir / 'config.json').write_text(json.dumps(cfg_payload, indent=2), encoding='utf-8')

        summary = dict(
            n=len(centers),
            valid=int(all_row['valid']),
            vz_mae=all_row['vz_mae'],
            vz_p95=all_row['vz_p95'],
            vz_bias=all_row['vz_bias'],
            omega_mae=all_row['omega_mae'],
            omega_p95=all_row['omega_p95'],
            omega_bias=all_row['omega_bias'],
            compute_ms_p50=all_row['compute_ms_p50'],
            timing_s=dict(
                decode=t_decode_s,
                init_wiring=t_init_s,
                v1=t_v1_s,
                mt=t_mt_s,
                mstd=t_mstd_s,
                pipeline_total=t_pipe_s,
            ),
            variants=variants,
            groups=group_rows,
            spiking=spiking_summary,
        )
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

        # 4. Write report.md (including optional side-by-side comparison against external + mainline baselines)
        base_csv = find_baseline_comparison_csv(baseline_csv) if seq.name == 'kitti_09' or baseline_csv is not None else None
        base_rows = load_baseline_all_rows(base_csv)
        mstd4107_row = load_mstd4107_baseline_row() if seq.name == 'kitti_09' else None
        if mstd4107_row is not None:
            base_rows.append(mstd4107_row)
        version_label = 'Bio-Vision B8.2 (All-Spiking)' if is_b82 else ('Bio-Vision B8' if is_b8 else 'Bio-Vision B7')
        lines = [
            f'# {seq.name.upper()} 纯类脑模型（{version_label}）测试报告 ({mode})',
            '',
            f'- 评估中心数：`{all_row["valid"]}/{all_row["frames"]}` (`frontend={frontend}`, `mode={mode}`, `dynamics={dynamics}`)',
            f'- 物理参数：`canvas={w_d}x{h_d}`, `dt_med={dt_med:.4f} s`, `128` 视网膜拓扑柱, '
            + (f'`rf_mode={rf_mode}`, `mstd_top_k={mstd_top_k}`' if is_b8 else f'`sigma_s={sigma_s}`, `sigma_t={sigma_t}`'),
            f'- CPU 耗时：`{ms_per_frame:.2f} ms/frame` (总神经前向 `{t_pipe_s:.2f} s`: V1+MT `{t_v1_s + t_mt_s:.2f}s` + MSTd `{t_mstd_s:.2f}s`)',
            '',
            '## 1. 分组误差明细（与 `score_kitti_compare_v01.py` 同口径）',
            '',
            '| 分组 | 覆盖 | Vz MAE (m/s) | Vz P95 (m/s) | Vz 偏差 | Yaw MAE (°/s) | Yaw P95 (°/s) | Yaw 偏差 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        for gr in group_rows:
            if gr['valid'] == 0:
                lines.append(f"| {gr['group']} | 0/{gr['frames']} | - | - | - | - | - | - |")
            else:
                lines.append(
                    f"| {gr['group']} | {gr['valid']}/{gr['frames']} | {gr['vz_mae']:.3f} | {gr['vz_p95']:.3f} | "
                    f"{gr['vz_bias']:+.3f} | {gr['omega_mae']:.3f} | {gr['omega_p95']:.3f} | {gr['omega_bias']:+.3f} |"
                )

        lines += [
            '',
            '## 2. 内部结构与动力学消融（同一次 V1->MT 响应）',
            '',
            '| 变体 | Vz MAE (m/s) | Vz P95 | Vz 偏差 | Yaw MAE (°/s) | Yaw P95 | Yaw 偏差 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        for vname, vr in variants.items():
            lines.append(
                f"| {vname} | {vr['vz_mae']:.3f} | {vr['vz_p95']:.3f} | {vr['vz_bias']:+.3f} | "
                f"{vr['omega_mae']:.3f} | {vr['omega_p95']:.3f} | {vr['omega_bias']:+.3f} |"
            )

        if spiking_summary is not None:
            lines += [
                '',
                '## 3. Izhikevich E/I 脉冲神经元微柱验证 (3 seeds)',
                '',
                f"- Vz (col20): `{spiking_summary['vz_col20_mae_mean']:.3f} ± {spiking_summary['vz_col20_mae_std']:.3f} m/s` (mean firing `{spiking_summary['vz_mean_exc_hz']:.1f} Hz`)",
                f"- Yaw (col10): `{spiking_summary['yaw_col10_mae_mean']:.3f} ± {spiking_summary['yaw_col10_mae_std']:.3f} °/s` (mean firing `{spiking_summary['yaw_mean_exc_hz']:.1f} Hz`)",
            ]

        if base_rows and mode == 'full':
            combined = list(base_rows) + [dict(
                model=f'**{version_label} (Ours, CPU)**',
                valid=all_row['valid'],
                frames=all_row['frames'],
                vz_mae=all_row['vz_mae'],
                vz_p95=all_row['vz_p95'],
                vz_bias=all_row['vz_bias'],
                omega_mae=all_row['omega_mae'],
                omega_p95=all_row['omega_p95'],
                omega_bias=all_row['omega_bias'],
                compute_ms_p50=all_row['compute_ms_p50'],
            )]
            combined.sort(key=lambda r: r['vz_mae'])
            lines += [
                '',
                '## 4. 与 KITTI 09 外部基线及主线并列对比',
                '',
                '| 方法 | 覆盖 | Vz MAE (m/s) | Vz P95 | Vz 偏差 | Yaw MAE (°/s) | Yaw P95 | 计算 P50 (ms) |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            ]
            for r in combined:
                lines.append(
                    f"| {r['model']} | {r['valid']}/{r['frames']} | {r['vz_mae']:.3f} | {r['vz_p95']:.3f} | "
                    f"{r['vz_bias']:+.3f} | {r['omega_mae']:.3f} | {r['omega_p95']:.3f} | {r['compute_ms_p50']:.2f} |"
                )

        (out_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

        # 5. Write artifact.json & checksums.json
        artifact_meta = dict(
            schema='mstd-artifact-v1',
            id=out_dir.name,
            kind='export',
            status='completed',
            parent_run_ids=[depth_parent_id] if depth_parent_id else [],
            stimulus_ids=[],
            input_paths=[str(rgb_zip), str(poses_path), str(depth_dir)],
            notes=f'KITTI 09 pure brain-inspired V1->MT->MSTd evaluation ({version_label})',
        )
        (out_dir / 'artifact.json').write_text(json.dumps(artifact_meta, indent=2), encoding='utf-8')
        checksums = {
            fname: sha256_file(out_dir / fname)
            for fname in ('continuous.csv', 'comparison_groups.csv', 'config.json', 'summary.json', 'artifact.json', 'report.md')
        }
        (out_dir / 'checksums.json').write_text(json.dumps(checksums, indent=2), encoding='utf-8')

        print(
            f'\n[RESULT] {version_label} ({mode}, {dynamics}): '
            f'Vz MAE={all_row["vz_mae"]:.3f} m/s (P95={all_row["vz_p95"]:.3f}, bias={all_row["vz_bias"]:+.3f}) | '
            f'Yaw MAE={all_row["omega_mae"]:.3f} deg/s (P95={all_row["omega_p95"]:.3f}, bias={all_row["omega_bias"]:+.3f}) | '
            f'{ms_per_frame:.2f} ms/frame (CPU)',
            flush=True,
        )
        print(f'[SAVED] {out_dir}', flush=True)
        return dict(out_dir=str(out_dir), summary=summary)
    finally:
        seq.close()


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Evaluate Bio-Vision B8/B7 on KITTI Odometry 09.')
    p.add_argument('--rgb-zip', type=Path, default=DEFAULT_RGB_ZIP, help='Path to KITTI 09.zip')
    p.add_argument('--poses', type=Path, default=DEFAULT_POSES, help='Path to KITTI 09.txt ground-truth poses')
    p.add_argument('--depth-dir', type=Path, default=DEFAULT_DEPTH_DIR, help='Path to Metric3D depth export directory')
    p.add_argument('--out-dir', type=Path, default=None, help='Optional explicit output directory')
    p.add_argument('--mode', choices=('smoke', 'full'), default='full', help='smoke (first 61 centers) or full (all 1,589)')
    p.add_argument('--smoke-frames', type=int, default=61, help='Number of centers in smoke mode')
    p.add_argument('--frontend', choices=('spiking_b82', 'reichardt_b8', 'hermite_b7'), default='spiking_b82', help='V1->MT frontend pathway (spiking_b82 = unified strictly causal exact-Heeger all-spiking)')
    p.add_argument('--rf-mode', choices=('cross5', 'point1', 'box9'), default='cross5', help='Spatial RF footprint for reichardt_b8')
    p.add_argument('--mstd-top-k', type=int, default=16, help='Top-K active MT neurons per site in depth-modulated MSTd')
    p.add_argument('--outer-u-max', type=float, default=16.0, help='[reichardt_b8] Outer horizontal MT speed range (px/frame)')
    p.add_argument('--vz-max', type=float, default=32.5, help='Maximum MSTd Vz preference (m/s, covers highway seq 01)')
    p.add_argument('--yaw-max', type=float, default=45.0, help='Maximum |Yaw| MSTd preference (deg/s, covers urban 90-deg turns)')
    p.add_argument('--sigma-s', type=float, default=3.6, help='[hermite_b7] Spatial Hermite-Gaussian V1 sigma on 160x48')
    p.add_argument('--radius-s', type=int, default=None, help='[hermite_b7] Spatial kernel radius')
    p.add_argument('--sigma-t', type=float, default=1.35, help='[hermite_b7] Temporal Hermite-Gaussian V1 sigma (frames)')
    p.add_argument('--radius-t', type=int, default=None, help='[hermite_b7] Temporal kernel radius')
    p.add_argument('--dynamics', choices=('instant', 'leaky', 'adaptive', 'shunting'), default='adaptive')
    p.add_argument('--with-spiking', action='store_true', help='Also run Izhikevich E/I spiking MSTd (3 seeds)')
    p.add_argument('--no-verify-depth-hash', action='store_true', help='Skip Metric3D checksum/K verification')
    p.add_argument('--verify-rgb-hash', action='store_true', help='Also verify 09.zip sha256 against depth config.json')
    p.add_argument('--chunk-frames', type=int, default=256, help='[hermite_b7] Temporal chunk size')
    p.add_argument('--baseline-csv', type=Path, default=None, help='Optional KITTI 09 comparison.csv for side-by-side table')
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_cli().parse_args(argv)
    run_kitti_bio_evaluation(
        rgb_zip=args.rgb_zip,
        poses_path=args.poses,
        depth_dir=args.depth_dir,
        out_dir=args.out_dir,
        mode=args.mode,
        smoke_frames=args.smoke_frames,
        frontend=args.frontend,
        rf_mode=args.rf_mode,
        mstd_top_k=args.mstd_top_k,
        outer_u_max_px=args.outer_u_max,
        vz_max_m_s=args.vz_max,
        yaw_max_deg_s=args.yaw_max,
        sigma_s=args.sigma_s,
        radius_s=args.radius_s,
        sigma_t=args.sigma_t,
        radius_t=args.radius_t,
        dynamics=args.dynamics,
        with_spiking=args.with_spiking,
        verify_depth_hash=not args.no_verify_depth_hash,
        verify_rgb_hash=args.verify_rgb_hash,
        chunk_frames=args.chunk_frames,
        baseline_csv=args.baseline_csv,
    )


if __name__ == '__main__':
    main()
