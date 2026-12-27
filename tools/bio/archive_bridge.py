"""Read-only bridge to archived AirSim road090 inputs and 4.10.5 baselines.

Resolves data paths cleanly both in the local git worktree
(D:/A_Gorger/program/MSTD/code_bio_vision -> sibling code/) and on the Linux
server (/data/workspace/WYQ/mstd/code), or via MSTD_ARCHIVE_ROOT.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

WORKTREE_ROOT = Path(__file__).resolve().parents[2]

CASES: Tuple[str, ...] = (
    'static',
    'straight_5',
    'straight_10',
    'straight_20',
    'straight_30',
    'turn_0_left',
    'turn_0_right',
    'turn_10_left',
    'turn_10_right',
    'turn_30_left',
    'turn_30_right',
    'start_stop',
    'switch',
)
LENGTHS: Tuple[int, ...] = (193,) * 11 + (321, 241)
ROWS = [(i, j) for i, n in enumerate(LENGTHS) for j in range(16, n - 16)]

# Road090 camera intrinsics on the 160x48 restored grid (640x192 native / 4).
ROAD090_FX_160 = 92.02946662902832
ROAD090_K_160 = dict(
    fx_px=ROAD090_FX_160,
    fy_px=ROAD090_FX_160,
    cx_px=79.5,
    cy_px=23.5,
)

RESULTS_REL = Path('exports/20261223_174555_116936__road090_continuous__v01/results.zip')
RESULTS_RUN = '20261223_174143_843719__continuous_160x48_f002685__py_rate_cpu__r01'
RESULTS_SHA256 = 'd0ab0c2301afa1f9d80f4b719062b307226c0524c71e73c4517366285c6a9763'

SAMPLES_REL = Path(
    'outputs/comparisons/airsim/20261226_164356_418446__road090__localize4101__v01/samples.npz'
)
BASELINE_4105_REL = Path(
    'outputs/comparisons/airsim/20261226_210554_605694__road090__separate4105__v01/readouts.npz'
)
METRIC3D_REL = Path(
    'exports/20261223_190137_905395__stage48_metric3d_full__v01/full.npz'
)

# Archived road180 (same 13-segment, 2269-center protocol, 368.118/4 = 92.0295 fx_px).
ROAD180_RESULTS_REL = Path('exports/20261227_200949_034763__road180_continuous__v01/results.zip')
ROAD180_RESULTS_RUN = '20261227_200544_267565__road180_continuous_160x48_f002685__py_rate_cpu__r01'
ROAD180_METRIC3D_REL = Path(
    'exports/20261227_201651_998039__road180_stage4106_metric3d_full__v01/full.npz'
)
ROAD180_TRACES_REL = Path(
    'outputs/comparisons/airsim/20261227_204838_101256__road090_road180__transfer4106__v01/traces.npz'
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_archive_root(explicit: str | Path | None = None) -> Path:
    """Locate the read-only directory holding archived AirSim road090 bundles."""
    candidates = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_root = os.environ.get('MSTD_ARCHIVE_ROOT')
    if env_root:
        candidates.append(Path(env_root))
    candidates.extend([WORKTREE_ROOT, WORKTREE_ROOT.parent / 'code'])
    for root in candidates:
        if (root / RESULTS_REL).is_file() and (root / SAMPLES_REL).is_file():
            return root.resolve()
    searched = ', '.join(str(c) for c in candidates)
    raise FileNotFoundError(
        f'Could not locate road090 archives ({RESULTS_REL}). Searched: {searched}. '
        'Set MSTD_ARCHIVE_ROOT to the directory containing exports/ and outputs/.'
    )


def _verify_checksum(path: Path, expected: str | None = None) -> str:
    actual = sha256_file(path)
    if expected is not None and actual != expected:
        raise ValueError(f'SHA256 mismatch for {path}: got {actual}, expected {expected}')
    checks_path = path.parent / 'checksums.json'
    if checks_path.is_file():
        checks = json.loads(checks_path.read_text(encoding='utf-8-sig'))
        if path.name in checks and checks[path.name] != actual:
            raise ValueError(f'checksums.json mismatch for {path}')
    return actual


def load_road090_bundle(
    archive_root: str | Path | None = None,
    *,
    load_short_rates: bool = False,
    verify_hashes: bool = True,
) -> Dict[str, object]:
    """Load verified road090 raw V1 rates, geometry, ground truth, and 4.10.5 baseline."""
    root = resolve_archive_root(archive_root)
    results_path = root / RESULTS_REL
    samples_path = root / SAMPLES_REL
    baseline_path = root / BASELINE_4105_REL

    hashes: Dict[str, str] = {}
    if verify_hashes:
        hashes[RESULTS_REL.as_posix()] = _verify_checksum(results_path, RESULTS_SHA256)
        hashes[SAMPLES_REL.as_posix()] = _verify_checksum(samples_path)
        if baseline_path.is_file():
            hashes[BASELINE_4105_REL.as_posix()] = _verify_checksum(baseline_path)

    with np.load(samples_path) as f:
        samples = {k: f[k] for k in f.files}
    np.testing.assert_array_equal(samples['frame'], ROWS)

    long_rates_list = []
    short_rates_list = []
    with zipfile.ZipFile(results_path) as zf:
        for i, case in enumerate(CASES):
            member = f'{RESULTS_RUN}/{case}.npz'
            with np.load(io.BytesIO(zf.read(member))) as f:
                expected_idx = np.asarray([j for ci, j in ROWS if ci == i], dtype=np.int64)
                np.testing.assert_array_equal(f['center_index'], expected_idx)
                long_rates_list.append(f['long_rates'])
                if load_short_rates:
                    short_rates_list.append(f['short_rates'])

    long_rates = np.concatenate(long_rates_list, axis=0)
    if not np.isfinite(long_rates).all() or (long_rates < 0).any():
        raise ValueError('Non-finite or negative archived V1 long_rates')

    out: Dict[str, object] = dict(
        archive_root=root,
        hashes=hashes,
        cases=CASES,
        k_160=dict(ROAD090_K_160),
        frame=samples['frame'],
        centers=samples['centers'],
        offset=samples['offset'],
        omega_gt=samples['omega_gt'],
        vz_gt=samples['vz_gt'],
        edge=samples['edge'],
        long_rates=long_rates,
        long_ideal=samples['long_ideal'],
        long_valid=samples['long_valid'],
        long_visible=samples['long_visible'],
        long_flow_lk=samples['long_flow'],
        long_q_lk=samples['long_q'],
    )
    if load_short_rates:
        out['short_rates'] = np.concatenate(short_rates_list, axis=0)
        out['short_ideal'] = samples['short_ideal']
        out['short_valid'] = samples['short_valid']
        out['short_visible'] = samples['short_visible']
        out['short_flow_lk'] = samples['short_flow']
        out['short_q_lk'] = samples['short_q']

    if baseline_path.is_file():
        with np.load(baseline_path) as f:
            np.testing.assert_array_equal(f['frame'], ROWS)
            out['baseline_4105_yaw'] = f['peer_energy_yaw']
            out['baseline_4105_energy_yaw'] = f['energy_energy_yaw']
            out['baseline_4105_vz'] = f['peer_full_vz']

    return out


def load_road090_gray_clips(
    archive_root: str | Path | None = None,
    *,
    verify_hashes: bool = True,
) -> Dict[str, np.ndarray]:
    """Load the 13 archived 160x48 uint8 grayscale road090 clips from results.zip."""
    root = resolve_archive_root(archive_root)
    results_path = root / RESULTS_REL
    if verify_hashes:
        _verify_checksum(results_path, RESULTS_SHA256)
    clips: Dict[str, np.ndarray] = {}
    with zipfile.ZipFile(results_path) as zf:
        for i, case in enumerate(CASES):
            with np.load(io.BytesIO(zf.read(f'{RESULTS_RUN}/{case}_input.npz'))) as f:
                gray = f['gray']
                if gray.shape != (LENGTHS[i], 48, 160) or gray.dtype != np.uint8:
                    raise ValueError(f'Unexpected gray clip shape/dtype for {case}: {gray.shape}, {gray.dtype}')
                clips[case] = gray
    return clips


def load_road090_metric3d_depth(
    points_160: np.ndarray,
    archive_root: str | Path | None = None,
    *,
    verify_hashes: bool = True,
) -> Tuple[np.ndarray, str]:
    """Load Metric3D depth sampled at the 32 retinal sites -> (2269, 32) float32 meters."""
    root = resolve_archive_root(archive_root)
    depth_path = root / METRIC3D_REL
    digest = _verify_checksum(depth_path) if verify_hashes else ''
    pts = np.asarray(points_160, dtype=np.int64)
    with np.load(depth_path) as f:
        np.testing.assert_array_equal(f['rows'], ROWS)
        depth = f['depth'][:, pts[:, 1], pts[:, 0]].astype(np.float32)
    if not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError('Invalid archived Metric3D depth values')
    return depth, digest


def load_road180_bundle(
    archive_root: str | Path | None = None,
    *,
    verify_hashes: bool = True,
) -> Dict[str, object]:
    """Load verified road180 ground truth, geometry, and 4.10.5/6 candidate baselines."""
    root = resolve_archive_root(archive_root)
    results_path = root / ROAD180_RESULTS_REL
    traces_path = root / ROAD180_TRACES_REL
    hashes: Dict[str, str] = {}
    if verify_hashes:
        hashes[ROAD180_RESULTS_REL.as_posix()] = _verify_checksum(results_path)
        hashes[ROAD180_TRACES_REL.as_posix()] = _verify_checksum(traces_path)

    with np.load(traces_path) as f:
        np.testing.assert_array_equal(f['180_frame'], ROWS)
        out: Dict[str, object] = dict(
            archive_root=root,
            hashes=hashes,
            cases=CASES,
            k_160=dict(ROAD090_K_160),
            frame=f['180_frame'],
            omega_gt=f['180_omega_gt'],
            vz_gt=f['180_vz_gt'],
            baseline_4105_yaw=f['180_candidate_yaw'],
            baseline_4105_energy_yaw=f['180_energy_yaw'],
            baseline_4105_vz=f['180_candidate_metric'],
        )
    return out


def load_road180_gray_clips(
    archive_root: str | Path | None = None,
    *,
    verify_hashes: bool = True,
) -> Dict[str, np.ndarray]:
    """Load the 13 archived 160x48 uint8 grayscale road180 clips from results.zip."""
    root = resolve_archive_root(archive_root)
    results_path = root / ROAD180_RESULTS_REL
    if verify_hashes:
        _verify_checksum(results_path)
    clips: Dict[str, np.ndarray] = {}
    with zipfile.ZipFile(results_path) as zf:
        for i, case in enumerate(CASES):
            with np.load(io.BytesIO(zf.read(f'{ROAD180_RESULTS_RUN}/{case}_input.npz'))) as f:
                gray = f['gray']
                if gray.shape != (LENGTHS[i], 48, 160) or gray.dtype != np.uint8:
                    raise ValueError(f'Unexpected road180 gray clip shape/dtype for {case}: {gray.shape}, {gray.dtype}')
                clips[case] = gray
    return clips


def load_road180_metric3d_depth(
    points_160: np.ndarray,
    archive_root: str | Path | None = None,
    *,
    verify_hashes: bool = True,
) -> Tuple[np.ndarray, str]:
    """Load road180 Metric3D depth sampled at arbitrary retinal sites -> (2269, S) float32 meters."""
    root = resolve_archive_root(archive_root)
    depth_path = root / ROAD180_METRIC3D_REL
    digest = _verify_checksum(depth_path) if verify_hashes else ''
    pts = np.asarray(points_160, dtype=np.int64)
    with np.load(depth_path) as f:
        np.testing.assert_array_equal(f['rows'], ROWS)
        depth = f['depth'][:, pts[:, 1], pts[:, 0]].astype(np.float32)
    if not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError('Invalid archived road180 Metric3D depth values')
    return depth, digest

