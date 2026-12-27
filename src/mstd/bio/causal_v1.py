"""Strictly causal biological MotionEnergy V1 front-end (Phase B3).

Replaces the non-causal centered 9-frame temporal window (416 ms future wait)
with causal Gamma-envelope temporal derivative kernels (Adelson & Bergen 1985;
Watson 1986; DeAngelis et al. 1995) operating strictly on past and current
frames [t - (n_taps - 1), ..., t].

Because the 4 causal temporal kernels (0th..3rd time derivatives) preserve
exact discrete polynomial moments around the causal Gamma center of mass,
the 28 output channels remain directly compatible with the Simoncelli-Heeger
degree-6 V1 -> MT synaptic weights in FeedforwardMT without retraining or
matrix inversion.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Tuple

import numpy as np

from mstd.v1 import DIFF, GAUSS, NORM, ORIENTATIONS, V1Config, edge_maps


@dataclass(frozen=True)
class CausalV1Config:
    """Biophysical parameters for strictly causal Gamma-steerable MotionEnergy V1."""

    n_taps: int = 9
    gamma_order: int = 3
    gamma_tau_steps: float = 0.75
    v1_config: V1Config = V1Config()

    def __post_init__(self) -> None:
        if self.n_taps < 5:
            raise ValueError('Causal 3rd-order temporal derivative requires n_taps >= 5')
        if self.gamma_order < 1 or self.gamma_tau_steps <= 0:
            raise ValueError('Positive gamma_order and gamma_tau_steps required')


def causal_gamma_kernels(
    n_taps: int = 9,
    order: int = 3,
    tau_steps: float = 0.75,
) -> Tuple[np.ndarray, float]:
    """Construct moment-matched causal Gamma temporal derivative kernels.

    Lag index ``tau = 0`` corresponds to the newest frame ``t``; ``tau = n_taps - 1``
    corresponds to the oldest frame ``t - (n_taps - 1)``. Zero future frames are used.

    Returns
    -------
    kernels : (4, n_taps) float64 array
        Exact 0th, 1st, 2nd, and 3rd causal temporal derivative kernels anchored
        at the Gamma envelope's center of mass ``mu`` steps in the past.
    group_delay_steps : float
        Center-of-mass causal group delay ``mu`` in steps (typically ~2.0-2.5 steps,
        compared to 4.0 steps for the centered symmetric Gaussian).
    """
    tau = np.arange(n_taps, dtype=np.float64)
    s = tau + 0.5
    g0 = (s ** order) * np.exp(-s / tau_steps)
    g0 /= g0.sum()
    mu = float(np.sum(tau * g0))

    # Exact Taylor moments around t - mu: sum_tau k_m(tau) * (mu - tau)^j / j! = delta_{m,j}
    P = np.stack([((mu - tau) ** j) / factorial(j) for j in range(4)], axis=0)  # (4, n_taps)
    G = (P * g0[None, :]) @ P.T
    C = np.linalg.solve(G, np.eye(4, dtype=np.float64))
    kernels = (C.T @ P) * g0[None, :]
    return kernels, mu


def _correlate_1d(arr: np.ndarray, kernel: Tuple[float, ...] | np.ndarray, axis: int) -> np.ndarray:
    """Zero-padded 1D correlation matching mstd.v1.ArrayOps.correlate."""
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


class CausalMotionEnergyV1:
    """Strictly causal streaming 28-channel MotionEnergy V1 filter bank."""

    def __init__(self, width: int, height: int, config: CausalV1Config | None = None) -> None:
        if width < 19 or height < 19:
            raise ValueError('CausalMotionEnergyV1 requires width, height >= 19')
        self.width = int(width)
        self.height = int(height)
        self.config = config or CausalV1Config()
        cfg = self.config

        self.temporal_kernels, self.group_delay_steps = causal_gamma_kernels(
            cfg.n_taps, cfg.gamma_order, cfg.gamma_tau_steps
        )
        self.temporal_kernels = self.temporal_kernels.astype(np.float32)

        self.edge = edge_maps(self.width, self.height, dtype=np.float32)[0]  # scale 0
        norm = np.asarray(NORM, dtype=np.float64)
        e64 = self.edge.astype(np.float64)
        support = _correlate_1d(_correlate_1d(e64 * e64, norm, -1), norm, -2)
        self.compensation = ((norm.sum() ** 2) / support).astype(np.float32)

        dirs = np.asarray(ORIENTATIONS, dtype=np.float32)
        self.terms = []
        for ot in range(4):
            for oy in range(4 - ot):
                ox = 3 - oy - ot
                coeff = (dirs[0] ** ox) * (dirs[1] ** oy) * (dirs[2] ** ot)
                mult = float(6 // factorial(ox) // factorial(oy) // factorial(ot))
                self.terms.append((ox, oy, ot, mult, coeff[:, None, None]))
        self.reset()

    def reset(self) -> None:
        # Spatially smoothed past frame ring buffer: index 0 = newest frame t, index -1 = oldest.
        self._sp_history = np.zeros((self.config.n_taps, self.height, self.width), dtype=np.float32)
        self.frame_count = 0

    def step(self, frame_gray: np.ndarray) -> np.ndarray:
        """Process one incoming grayscale frame (H, W) strictly causally -> (28, H, W) float32 rates."""
        arr = np.asarray(frame_gray)
        if arr.shape != (self.height, self.width):
            raise ValueError(f'Expected {(self.height, self.width)}, got {arr.shape}')
        gray = (arr.astype(np.float32) / np.float32(255.0)) if arr.dtype == np.uint8 else arr.astype(np.float32)

        # Pre-smooth incoming frame spatially once (saves 9x redundant spatial convolutions!).
        sp = _correlate_1d(_correlate_1d(gray, GAUSS, -1), GAUSS, -2)
        self._sp_history[1:] = self._sp_history[:-1]
        self._sp_history[0] = sp
        self.frame_count += 1

        # 4 causal temporal derivatives (0th..3rd) from strictly past frames [t, t-1, ..., t-(n_taps-1)].
        t_derivs = np.tensordot(self.temporal_kernels, self._sp_history, axes=([1], [0]))  # (4, H, W)

        base = np.zeros((28, self.height, self.width), dtype=np.float32)
        for ox, oy, ot, mult, coeff in self.terms:
            term = t_derivs[ot]
            if ox:
                term = _correlate_1d(term, DIFF[ox], -1)
            if oy:
                term = _correlate_1d(term, DIFF[oy], -2)
            base += (term * np.float32(mult))[None, :, :] * coeff

        vcfg = self.config.v1_config
        linear = base * self.edge[None, :, :]
        scaled = linear * np.float32(vcfg.linear_gain)
        rectified = (scaled * scaled) * np.float32(vcfg.rect_gain)
        pop = rectified.mean(axis=0)
        pop = _correlate_1d(_correlate_1d(pop, NORM, -1), NORM, -2) * np.float32(vcfg.norm_strength) * self.compensation
        rates = (rectified * np.float32(vcfg.complex_gain)) / (pop[None, :, :] + np.float32(vcfg.c50 ** 2))
        return np.maximum(rates, np.float32(0.0))

    def process_clip_sites(
        self,
        gray_clip: np.ndarray,
        points_160: np.ndarray,
        output_frames: np.ndarray,
        *,
        step: int = 4,
        half_scale: bool = True,
    ) -> np.ndarray:
        """Run strictly causal V1 over a clip and read out 3x3 patches at ``output_frames``.

        At real output frame ``t``, ONLY frames ``<= t`` (at stride ``step``) are seen.
        For ``step=4``, frames ``t, t-4, t-8, ..., t-32`` enter the causal buffer.
        Returns shape ``(len(output_frames), S, 9, 28)`` float32.
        """
        from mstd.bio.v1_quadrature import _gaussian_blur_2d

        pts = np.asarray(points_160, dtype=np.int64)
        grid_off = np.array([(dx, dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2)], dtype=np.int64)
        xy = pts[:, None, :] + grid_off[None, :, :]  # (S, 9, 2)
        gray = np.asarray(gray_clip, dtype=np.float32) / np.float32(255.0)
        out_idx = np.asarray(output_frames, dtype=np.int64)
        frame_to_pos = {int(f): i for i, f in enumerate(out_idx)}
        out = np.empty((len(out_idx), len(pts), 9, 28), dtype=np.float32)

        if half_scale:
            blurred = _gaussian_blur_2d(gray, 1.0, 3).astype(np.float32)
            # Group sites by (row_parity, col_parity) and stream each temporal phase independently.
            for r_par in range(2):
                for c_par in range(2):
                    mask = (pts[:, 0] % 2 == c_par) & (pts[:, 1] % 2 == r_par)
                    if not mask.any():
                        continue
                    sub_clip = blurred[:, r_par::2, c_par::2]
                    coords = (xy[mask] - pts[mask, None, :]) + (pts[mask, None, :] // 2)
                    cx_s, cy_s = coords[..., 0], coords[..., 1]
                    for phase in range(step):
                        self.reset()
                        for t in range(phase, len(sub_clip), step):
                            r_map = self.step(sub_clip[t])  # (28, 24, 80)
                            pos = frame_to_pos.get(t)
                            if pos is not None:
                                # Gather (S_mask, 9, 28)
                                out[pos, mask] = np.moveaxis(r_map[:, cy_s, cx_s], 0, -1)
        else:
            cx_s, cy_s = xy[..., 0], xy[..., 1]
            for phase in range(step):
                self.reset()
                for t in range(phase, len(gray), step):
                    r_map = self.step(gray[t])
                    pos = frame_to_pos.get(t)
                    if pos is not None:
                        out[pos] = np.moveaxis(r_map[:, cy_s, cx_s], 0, -1)
        return out
