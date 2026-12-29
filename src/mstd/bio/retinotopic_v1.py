"""Dense retinotopic V1 cortical tiling (Phase B6.2).

Removes the artificial 32-point sparse sampling bottleneck inherited from the
old slow pseudo-inverse solver by running full-frame MotionEnergy V1 (centered
or strictly causal) and sampling dense retinotopic MT columns (e.g., 8x16 = 128
columns) uniformly across the interior visual field.
"""
from __future__ import annotations

from math import factorial
from typing import Tuple

import numpy as np

from mstd.v1 import DIFF, GAUSS, NORM, ORIENTATIONS, V1Config, edge_maps
from mstd.bio.v1_quadrature import _gaussian_blur_2d


def retinotopic_grid(
    n_rows: int = 8,
    n_cols: int = 16,
    *,
    x_bounds: Tuple[int, int] = (12, 147),
    y_bounds: Tuple[int, int] = (10, 37),
) -> np.ndarray:
    """Construct a dense retinotopic grid of (S, 2) int64 coordinates on the 160x48 canvas."""
    if n_rows < 2 or n_cols < 2:
        raise ValueError('n_rows and n_cols must be >= 2')
    xs = np.round(np.linspace(x_bounds[0], x_bounds[1], n_cols)).astype(np.int64)
    ys = np.round(np.linspace(y_bounds[0], y_bounds[1], n_rows)).astype(np.int64)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], axis=-1)


def _correlate_1d(arr: np.ndarray, kernel: Tuple[float, ...] | np.ndarray, axis: int) -> np.ndarray:
    k = np.asarray(kernel, dtype=arr.dtype)
    radius = len(k) // 2
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(arr, pad)
    out = np.zeros_like(arr)
    for i, w in enumerate(k):
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(i, i + arr.shape[axis])
        out += padded[tuple(sl)] * w
    return out


def _exact_windowed_temporal_kernels() -> dict[int, np.ndarray]:
    """Exact 9-tap temporal kernels matching MotionEnergyV1's 9-frame centered buffer.

    Eliminates asymmetric zero-padding step edges near clip boundaries while
    matching MotionEnergyV1._step to >0.99999 correlation at every frame.
    """
    g = np.asarray(GAUSS, dtype=np.float64)
    kernels: dict[int, np.ndarray] = {}
    for ot in range(4):
        w = np.zeros(9, dtype=np.float64)
        for k in range(9):
            h = np.zeros(9, dtype=np.float64)
            h[k] = 1.0
            s = _correlate_1d(h, g, 0)
            w[k] = _correlate_1d(s, DIFF[ot], 0)[4] if ot else s[4]
        kernels[ot] = w.astype(np.float32)
    return kernels


_TEMPORAL_KERNELS = _exact_windowed_temporal_kernels()


def _motion_energy_sequence(frames_float32: np.ndarray, config: V1Config = V1Config()) -> np.ndarray:
    """Vectorized MotionEnergy V1 over a fixed-cadence clip (T, H, W) -> (T, 28, H, W) float32.

    Matches mstd.v1.MotionEnergyV1 centered at frame t using exact 9-frame window [t-4..t+4].
    """
    T, H, W = frames_float32.shape
    edge = edge_maps(W, H, dtype=np.float32)[0]
    norm = np.asarray(NORM, dtype=np.float32).astype(np.float64)
    e64 = edge_maps(W, H, dtype=np.float64)[0]
    support = _correlate_1d(_correlate_1d(e64 * e64, norm, -1), norm, -2)
    comp = ((norm.sum() ** 2) / support).astype(np.float64)

    spatial = _correlate_1d(_correlate_1d(frames_float32, GAUSS, -1), GAUSS, -2)
    dirs = np.asarray(ORIENTATIONS, dtype=np.float32)
    base = np.zeros((T, 28, H, W), dtype=np.float32)
    for ot in range(4):
        temporal = _correlate_1d(spatial, _TEMPORAL_KERNELS[ot], 0)
        for oy in range(4 - ot):
            ox = 3 - oy - ot
            term = temporal
            if ox:
                term = _correlate_1d(term, DIFF[ox], -1)
            if oy:
                term = _correlate_1d(term, DIFF[oy], -2)
            coeff = (dirs[0] ** ox) * (dirs[1] ** oy) * (dirs[2] ** ot)
            mult = float(6 // factorial(ox) // factorial(oy) // factorial(ot))
            base += (term * np.float32(mult))[:, None, :, :] * coeff[None, :, None, None]

    linear = base * edge[None, None, :, :]
    scaled = (linear.astype(np.float64) * config.linear_gain).astype(np.float32)
    rectified = ((scaled.astype(np.float64) ** 2) * config.rect_gain).astype(np.float32)
    pop = rectified.mean(axis=1)  # (T, H, W)
    pop = _correlate_1d(_correlate_1d(pop, NORM, -1), NORM, -2) * np.float32(config.norm_strength)
    pop = (pop.astype(np.float64) * comp[None, :, :]).astype(np.float32)
    rates = (
        (rectified * np.float32(config.complex_gain)).astype(np.float64)
        / (pop[:, None, :, :].astype(np.float64) + config.c50 ** 2)
    ).astype(np.float32)
    return np.maximum(rates, np.float32(0.0))


def extract_dense_v1_sites(
    gray_clip: np.ndarray,
    points_160: np.ndarray,
    center_frames: np.ndarray,
    *,
    step: int = 4,
    half_scale: bool = True,
    config: V1Config = V1Config(),
) -> np.ndarray:
    """Extract centered MotionEnergy V1 3x3 patches at arbitrary retinotopic sites.

    Returns float32 array of shape (len(center_frames), S, 9, 28).
    """
    pts = np.asarray(points_160, dtype=np.int64)
    grid_off = np.array([(dx, dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)], dtype=np.int64)
    xy = pts[:, None, :] + grid_off[None, :, :]  # (S, 9, 2)
    gray = np.asarray(gray_clip, dtype=np.float32) / np.float32(255.0)
    c_idx = np.asarray(center_frames, dtype=np.int64)
    out = np.empty((len(c_idx), len(pts), 9, 28), dtype=np.float32)

    if half_scale:
        blurred = _gaussian_blur_2d(gray, 1.0, 3).astype(np.float32)
        for r_par in range(2):
            for c_par in range(2):
                mask = (pts[:, 0] % 2 == c_par) & (pts[:, 1] % 2 == r_par)
                if not mask.any():
                    continue
                sub_clip = blurred[:, r_par::2, c_par::2]
                coords = (xy[mask] - pts[mask, None, :]) + (pts[mask, None, :] // 2)
                cx_s, cy_s = coords[..., 0], coords[..., 1]
                for phase in range(step):
                    sel = np.flatnonzero((c_idx % step) == phase)
                    if not len(sel):
                        continue
                    sub_t = sub_clip[phase::step]
                    r_seq = _motion_energy_sequence(sub_t, config=config)  # (T_sub, 28, 24, 80)
                    t_local = c_idx[sel] // step
                    # Gather (len(sel), S_mask, 9, 28)
                    gathered = r_seq[t_local][:, :, cy_s, cx_s]  # (N, 28, S_mask, 9)
                    out[sel[:, None], np.flatnonzero(mask)[None, :]] = np.moveaxis(gathered, 1, -1)
    else:
        cx_s, cy_s = xy[..., 0], xy[..., 1]
        for phase in range(step):
            sel = np.flatnonzero((c_idx % step) == phase)
            if not len(sel):
                continue
            sub_t = gray[phase::step]
            r_seq = _motion_energy_sequence(sub_t, config=config)
            t_local = c_idx[sel] // step
            gathered = r_seq[t_local][:, :, cy_s, cx_s]
            out[sel] = np.moveaxis(gathered, 1, -1)
    return out


def exact_hermite_kernels(sigma: float = 1.50, radius: int = 6) -> dict[int, np.ndarray]:
    """Continuous 1D Hermite-Gaussian V1 simple-cell derivative kernels G^(0..3) (Young 1987; Simoncelli & Heeger 1998).

    Using radius >= 4 * sigma eliminates discrete finite-difference sin(omega) warping so
    Fourier derivative ratios equal (i * omega)^n across the full velocity range.
    """
    if sigma <= 0 or radius < 2:
        raise ValueError('sigma must be positive and radius >= 2')
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    g = np.exp(-0.5 * (x / sigma) ** 2) / (np.sqrt(2.0 * np.pi) * sigma)
    s2 = sigma * sigma
    k0 = g
    k1 = (x / s2) * g
    k2 = ((x * x - s2) / (s2 * s2)) * g
    k2 = k2 - (k2.sum() / k0.sum()) * k0
    k3 = ((x * x * x - 3.0 * s2 * x) / (s2 * s2 * s2)) * g
    return {
        0: k0.astype(np.float32),
        1: k1.astype(np.float32),
        2: k2.astype(np.float32),
        3: k3.astype(np.float32),
    }


def _correlate_1d_edge(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    k = np.asarray(kernel, dtype=arr.dtype)
    radius = len(k) // 2
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(arr, pad, mode='edge')
    out = np.zeros_like(arr)
    for i, w in enumerate(k):
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(i, i + arr.shape[axis])
        out += padded[tuple(sl)] * w
    return out


def _hermite_v1_sequence(
    frames_float32: np.ndarray,
    *,
    sigma: float = 1.50,
    radius: int = 6,
    config: V1Config = V1Config(),
) -> np.ndarray:
    """Continuous isotropic 3D Hermite-Gaussian V1 motion-energy population -> (T, 28, H, W) float32."""
    T, H, W = frames_float32.shape
    ks = exact_hermite_kernels(sigma=sigma, radius=radius)
    edge = edge_maps(W, H, dtype=np.float32)[0]
    norm = np.asarray(NORM, dtype=np.float32).astype(np.float64)
    e64 = edge_maps(W, H, dtype=np.float64)[0]
    support = _correlate_1d(_correlate_1d(e64 * e64, norm, -1), norm, -2)
    comp = ((norm.sum() ** 2) / support).astype(np.float64)

    dirs = np.asarray(ORIENTATIONS, dtype=np.float32)
    base = np.zeros((T, 28, H, W), dtype=np.float32)
    t_terms = {ot: _correlate_1d_edge(frames_float32, ks[ot], 0) for ot in range(4)}
    for ot in range(4):
        for oy in range(4 - ot):
            ox = 3 - oy - ot
            term = _correlate_1d(_correlate_1d(t_terms[ot], ks[ox], -1), ks[oy], -2)
            coeff = (dirs[0] ** ox) * (dirs[1] ** oy) * (dirs[2] ** ot)
            mult = float(6 // factorial(ox) // factorial(oy) // factorial(ot))
            base += (term * np.float32(mult))[:, None, :, :] * coeff[None, :, None, None]

    linear = base * edge[None, None, :, :]
    scaled = (linear.astype(np.float64) * config.linear_gain).astype(np.float32)
    rectified = ((scaled.astype(np.float64) ** 2) * config.rect_gain).astype(np.float32)
    pop = rectified.mean(axis=1)
    pop = _correlate_1d(_correlate_1d(pop, NORM, -1), NORM, -2) * np.float32(config.norm_strength)
    pop = (pop.astype(np.float64) * comp[None, :, :]).astype(np.float32)
    rates = (
        (rectified * np.float32(config.complex_gain)).astype(np.float64)
        / (pop[:, None, :, :].astype(np.float64) + config.c50 ** 2)
    ).astype(np.float32)
    return np.maximum(rates, np.float32(0.0))


def extract_hermite_v1_sites(
    gray_clip: np.ndarray,
    points_160: np.ndarray,
    center_frames: np.ndarray,
    *,
    step: int = 1,
    sigma: float = 1.50,
    radius: int = 6,
    config: V1Config = V1Config(),
) -> np.ndarray:
    """Extract continuous 3D Hermite-Gaussian V1 3x3 patches at arbitrary retinotopic sites.

    Returns float32 array of shape (len(center_frames), S, 9, 28).
    """
    pts = np.asarray(points_160, dtype=np.int64)
    grid_off = np.array([(dx, dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)], dtype=np.int64)
    xy = pts[:, None, :] + grid_off[None, :, :]
    cx_s, cy_s = xy[..., 0], xy[..., 1]
    gray = np.asarray(gray_clip, dtype=np.float32) / np.float32(255.0)
    c_idx = np.asarray(center_frames, dtype=np.int64)
    out = np.empty((len(c_idx), len(pts), 9, 28), dtype=np.float32)
    for phase in range(step):
        sel = np.flatnonzero((c_idx % step) == phase)
        if not len(sel):
            continue
        r_seq = _hermite_v1_sequence(gray[phase::step], sigma=sigma, radius=radius, config=config)
        t_local = c_idx[sel] // step
        gathered = r_seq[t_local][:, :, cy_s, cx_s]
        out[sel] = np.moveaxis(gathered, 1, -1)
    return out
