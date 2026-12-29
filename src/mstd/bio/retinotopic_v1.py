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
    sigma_t: float | None = None,
    radius_t: int | None = None,
    spatial_pad_mode: str = 'constant',
    config: V1Config = V1Config(),
) -> np.ndarray:
    """Continuous 3D Hermite-Gaussian V1 motion-energy population -> (T, 28, H, W) float32.

    Supports isotropic (sigma_t=None -> sigma_t=sigma) and anisotropic magnocellular
    spatiotemporal V1 channels (sigma_s > sigma_t, Simoncelli & Heeger 1998) whose
    MT velocity-plane scale is exactly ``sigma / sigma_t`` px/frame per unit MT speed.
    """
    if spatial_pad_mode not in ('constant', 'edge'):
        raise ValueError(f'Unsupported spatial_pad_mode: {spatial_pad_mode}')
    st = sigma if sigma_t is None else float(sigma_t)
    rt = radius if radius_t is None else int(radius_t)
    T, H, W = frames_float32.shape
    ks_s = exact_hermite_kernels(sigma=sigma, radius=radius)
    ks_t = exact_hermite_kernels(sigma=st, radius=rt)
    if st != sigma:
        # Dimensionless Hermite normalization matched to the sigma=1.50 V1 operating point
        # so Fourier derivative ratios satisfy (i * sigma_s * wx, i * sigma_s * wy, i * sigma_t * wt).
        ks_s = {n: (ks_s[n] * np.float32((sigma / 1.50) ** n)) for n in range(4)}
        ks_t = {n: (ks_t[n] * np.float32((st / 1.50) ** n)) for n in range(4)}

    corr_s = _correlate_1d_edge if spatial_pad_mode == 'edge' else _correlate_1d
    edge = edge_maps(W, H, dtype=np.float32)[0]
    norm = np.asarray(NORM, dtype=np.float32).astype(np.float64)
    e64 = edge_maps(W, H, dtype=np.float64)[0]
    support = _correlate_1d(_correlate_1d(e64 * e64, norm, -1), norm, -2)
    comp = ((norm.sum() ** 2) / support).astype(np.float64)

    dirs = np.asarray(ORIENTATIONS, dtype=np.float32)
    base = np.zeros((T, 28, H, W), dtype=np.float32)
    t_terms = {ot: _correlate_1d_edge(frames_float32, ks_t[ot], 0) for ot in range(4)}
    for ot in range(4):
        for oy in range(4 - ot):
            ox = 3 - oy - ot
            term = corr_s(corr_s(t_terms[ot], ks_s[ox], -1), ks_s[oy], -2)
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
    sigma_t: float | None = None,
    radius_t: int | None = None,
    spatial_pad_mode: str = 'constant',
    chunk_frames: int | None = None,
    config: V1Config = V1Config(),
) -> np.ndarray:
    """Extract continuous 3D Hermite-Gaussian V1 3x3 patches at arbitrary retinotopic sites.

    Returns float32 array of shape (len(center_frames), S, 9, 28).
    When ``chunk_frames`` is set, long sequences are processed in overlapping temporal
    windows with ``radius_t`` halo so peak memory stays bounded with identical outputs.
    """
    pts = np.asarray(points_160, dtype=np.int64)
    grid_off = np.array([(dx, dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)], dtype=np.int64)
    xy = pts[:, None, :] + grid_off[None, :, :]
    cx_s, cy_s = xy[..., 0], xy[..., 1]
    gray = np.asarray(gray_clip, dtype=np.float32) / np.float32(255.0)
    c_idx = np.asarray(center_frames, dtype=np.int64)
    out = np.empty((len(c_idx), len(pts), 9, 28), dtype=np.float32)
    rt = radius if radius_t is None else int(radius_t)

    for phase in range(step):
        sel = np.flatnonzero((c_idx % step) == phase)
        if not len(sel):
            continue
        sub_gray = gray[phase::step]
        t_local = c_idx[sel] // step
        T_sub = len(sub_gray)
        if chunk_frames is None or chunk_frames <= 0 or T_sub <= chunk_frames:
            r_seq = _hermite_v1_sequence(
                sub_gray,
                sigma=sigma,
                radius=radius,
                sigma_t=sigma_t,
                radius_t=radius_t,
                spatial_pad_mode=spatial_pad_mode,
                config=config,
            )
            gathered = r_seq[t_local][:, :, cy_s, cx_s]
            out[sel] = np.moveaxis(gathered, 1, -1)
        else:
            for t0 in range(0, T_sub, chunk_frames):
                t1 = min(t0 + chunk_frames, T_sub)
                in_chunk = (t_local >= t0) & (t_local < t1)
                if not in_chunk.any():
                    continue
                lo = max(0, t0 - rt)
                hi = min(T_sub, t1 + rt)
                r_win = _hermite_v1_sequence(
                    sub_gray[lo:hi],
                    sigma=sigma,
                    radius=radius,
                    sigma_t=sigma_t,
                    radius_t=radius_t,
                    spatial_pad_mode=spatial_pad_mode,
                    config=config,
                )
                sel_c = sel[in_chunk]
                tl_c = t_local[in_chunk] - lo
                gathered = r_win[tl_c][:, :, cy_s, cx_s]
                out[sel_c] = np.moveaxis(gathered, 1, -1)
    return out
