"""Pure biological V1 quadrature simple-cell pathway (Adelson & Bergen 1985).

Computes even/odd (E, O) Gabor simple-cell receptive field responses and
temporal quadrature cross-correlations (D, C, A) directly driving MT velocity
neurons via pre-wired cos(k.v) / sin(k.v) synaptic coincidences.

Zero atan2, zero phase unwrapping, zero spatial phase gradient, zero 2x2 LK
matrix inversion, and zero hard switching.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class QuadratureV1Config:
    """Biophysical parameters for oriented V1 quadrature Gabor simple cells."""

    num_orientations: int = 8
    wavelength_px: float = 4.2
    sigma_px: float = 1.6
    radius_px: int = 5
    temporal_sigma_steps: float = 2.0
    preblur_sigma_px: float = 1.0
    preblur_radius_px: int = 3

    def __post_init__(self) -> None:
        if self.num_orientations < 4:
            raise ValueError('At least 4 orientations required')
        if self.wavelength_px <= 0 or self.sigma_px <= 0 or self.radius_px < 1:
            raise ValueError('Positive Gabor wavelength, sigma, and radius required')
        if self.temporal_sigma_steps <= 0:
            raise ValueError('Positive temporal_sigma_steps required')


def _gaussian_blur_2d(images: np.ndarray, sigma: float, radius: int) -> np.ndarray:
    """Separable 2D Gaussian pre-filter in pure NumPy (reflect boundary)."""
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    arr = np.asarray(images, dtype=np.float64)
    # Blur along X (axis=-1)
    pad_x = np.pad(arr, ((0, 0), (0, 0), (radius, radius)), mode='reflect')
    out_x = np.zeros_like(arr)
    for i, w in enumerate(k):
        out_x += w * pad_x[:, :, i:i + arr.shape[2]]
    # Blur along Y (axis=-2)
    pad_y = np.pad(out_x, ((0, 0), (radius, radius), (0, 0)), mode='reflect')
    out_y = np.zeros_like(arr)
    for i, w in enumerate(k):
        out_y += w * pad_y[:, i:i + arr.shape[1], :]
    return out_y


class QuadratureV1:
    """Oriented even/odd V1 simple-cell bank with Adelson-Bergen coincidence readout."""

    def __init__(self, config: QuadratureV1Config | None = None) -> None:
        self.config = config or QuadratureV1Config()
        cfg = self.config
        self.angles = np.arange(cfg.num_orientations, dtype=np.float64) * (np.pi / cfg.num_orientations)
        r = cfg.radius_px
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        env = np.exp(-0.5 * (xx * xx + yy * yy) / (cfg.sigma_px ** 2))
        env /= env.sum()

        kernels = []
        k_vecs = []
        for th in self.angles:
            kx = (2.0 * np.pi / cfg.wavelength_px) * np.cos(th)
            ky = (2.0 * np.pi / cfg.wavelength_px) * np.sin(th)
            k_vecs.append((kx, ky))
            wave = np.exp(-1j * (kx * xx + ky * yy))
            # Zero-DC quadrature Gabor kernel (E - iO convention)
            kern = env * (wave - (env * wave).sum())
            kernels.append(kern.ravel())

        self.kernel_bank = np.asarray(kernels, dtype=np.complex128).T  # ((2r+1)^2, K)
        self.wavevectors = np.asarray(k_vecs, dtype=np.float64)        # (K, 2)

        # 8-pair temporal Gaussian weights across a 9-frame window (for centered baseline comparison).
        tw = np.exp(-0.5 * ((np.arange(8, dtype=np.float64) - 3.5) / cfg.temporal_sigma_steps) ** 2)
        self.time_weights_centered = tw / tw.sum()

    def build_mt_synapses(self, velocities: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Pre-wire fixed cos(k.v) and sin(k.v) synaptic weights to MT velocity neurons (M, K)."""
        vels = np.asarray(velocities, dtype=np.float64)
        if vels.ndim != 2 or vels.shape[1] != 2:
            raise ValueError('velocities must have shape (M, 2)')
        phi = vels @ self.wavevectors.T  # (M, K)
        return np.cos(phi).astype(np.float32), np.sin(phi).astype(np.float32)

    def sample_complex_responses(self, images_float: np.ndarray, coords: np.ndarray) -> np.ndarray:
        """Evaluate complex Gabor responses Z = E + iO at specified (S, P, 2) coordinates."""
        cfg = self.config
        imgs = np.asarray(images_float, dtype=np.float64)
        c = np.asarray(coords, dtype=np.int64)
        if imgs.ndim != 3 or c.ndim != 3 or c.shape[-1] != 2:
            raise ValueError('Expected images (T, H, W) and coords (S, P, 2)')
        r = cfg.radius_px
        w = 2 * r + 1
        pad = np.pad(imgs, ((0, 0), (r, r), (r, r)), mode='reflect')
        views = np.lib.stride_tricks.sliding_window_view(pad, (w, w), axis=(1, 2))
        x, y = c.reshape(-1, 2).T
        if (x < 0).any() or (y < 0).any() or (x >= imgs.shape[2]).any() or (y >= imgs.shape[1]).any():
            raise ValueError('Sample coordinates out of image bounds')
        patches = views[:, y, x].reshape(len(imgs) * len(x), -1)
        z = (patches @ self.kernel_bank).reshape(len(imgs), c.shape[0], c.shape[1], cfg.num_orientations)
        return z.astype(np.complex64)

    def extract_clip_coincidence(
        self,
        gray_clip: np.ndarray,
        points_160: np.ndarray,
        centers_idx: np.ndarray,
        *,
        step: int = 4,
        half_scale: bool = True,
        causal: bool = False,
        causal_tau_steps: float = 2.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute temporal Reichardt/Adelson-Bergen quadrature products (D, C, A).

        Returns
        -------
        D, C, A : float32 arrays of shape (N_centers, S, 9, K)
            Cosine coincidence D = Re(Z0 * conj(Z1)), sine coincidence
            C = Im(Z0 * conj(Z1)), and amplitude product A = |Z0| * |Z1|.
        """
        cfg = self.config
        gray = np.asarray(gray_clip, dtype=np.float64) / 255.0
        pts = np.asarray(points_160, dtype=np.int64)
        grid_off = np.array([(dx, dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)], dtype=np.int64)
        xy = pts[:, None, :] + grid_off[None, :, :]  # (S, 9, 2)

        if half_scale:
            blurred = _gaussian_blur_2d(gray, cfg.preblur_sigma_px, cfg.preblur_radius_px)
            z_all = np.empty((len(gray), len(pts), 9, cfg.num_orientations), dtype=np.complex64)
            for r_par in range(2):
                for c_par in range(2):
                    mask = (pts[:, 0] % 2 == c_par) & (pts[:, 1] % 2 == r_par)
                    if not mask.any():
                        continue
                    sub = blurred[:, r_par::2, c_par::2]
                    coords = (xy[mask] - pts[mask, None, :]) + (pts[mask, None, :] // 2)
                    z_all[:, mask] = self.sample_complex_responses(sub, coords)
        else:
            z_all = self.sample_complex_responses(gray, xy)

        # Pairwise quadrature product Z(t-step) * conj(Z(t)) has phase +k.v (matches positive motion).
        z0 = z_all[:-step]
        z1 = z_all[step:]
        prod = z0 * np.conj(z1)
        amp = np.abs(z0) * np.abs(z1)

        idx = np.asarray(centers_idx, dtype=np.int64)
        if not causal:
            if idx.min() < 4 * step or idx.max() + 4 * step >= len(gray):
                raise ValueError('Incomplete centered window support')
            D = sum(w * prod[idx + (i - 4) * step].real for i, w in enumerate(self.time_weights_centered))
            C = sum(w * prod[idx + (i - 4) * step].imag for i, w in enumerate(self.time_weights_centered))
            A = sum(w * amp[idx + (i - 4) * step] for i, w in enumerate(self.time_weights_centered))
        else:
            # Strictly causal exponential-Gamma past-only integration (for Phase B3).
            n_past = 8
            if idx.min() < n_past * step:
                raise ValueError('Incomplete causal window support')
            lags = np.arange(n_past, dtype=np.float64)  # 0 = most recent pair (t-step, t)
            tw = np.exp(-lags / causal_tau_steps)
            tw /= tw.sum()
            D = sum(w * prod[idx - (l + 1) * step].real for l, w in enumerate(tw))
            C = sum(w * prod[idx - (l + 1) * step].imag for l, w in enumerate(tw))
            A = sum(w * amp[idx - (l + 1) * step] for l, w in enumerate(tw))

        return D.astype(np.float32), C.astype(np.float32), A.astype(np.float32)
