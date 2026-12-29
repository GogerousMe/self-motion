"""Phase B8: Multi-scale 2D Gabor V1 + 3-frame retinotopic-delay Reichardt MT.

Biologically grounded feedforward V1 -> MT pathway specifically solving large
inter-frame visual displacements (e.g., 10 Hz outdoor driving at 10-20 m/s and
+-30 deg/s turns) without temporal aliasing, 1-second depth smearing, or wide-RF
horizon-into-road bleed:

1. V1 Simple/Complex Cells (De Valois et al. 1982; Adelson & Bergen 1985):
   Multi-scale, multi-orientation zero-DC 2D quadrature Gabor receptive fields
   with per-scale Carandini & Heeger (2012) divisive contrast normalization so
   low-contrast road asphalt and high-contrast roadside structures contribute
   on an equal footing, paired with a Naka-Rushton V1 contrast energy gate.
2. Retinotopic-Delay V1 -> MT Convergence (Baker & Cynader 1986; Pack, Conway,
   Born & Livingstone 2006, Neuron):
   Each MT velocity neuron tuned to v_m = (u_m, v_m) integrates delayed V1
   afferents across the exact 3-frame (t-1, t, t+1) transient window from
   retinotopically shifted positions (x_s - v_m, t-1) <-> (x_s, t) <-> (x_s + v_m, t+1)
   over a compact spatial receptive field (3x3 px cross), followed by an
   expansive cortical F-I curve, Heeger squared divisive normalization, and
   within-MT lateral winner-take-most sharpening.

Zero runtime matrix inversion, zero Lucas-Kanade 2x2 solves, zero IRLS, zero
atan2, zero learned parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

try:
    import cv2 as cv
except ImportError:  # pragma: no cover - pure NumPy fallback
    cv = None


@dataclass(frozen=True)
class ReichardtMTConfig:
    """Biophysical parameters for Phase B8 multi-scale Gabor V1 -> Reichardt MT."""

    num_orientations: int = 6
    wavelengths_px: Tuple[float, ...] = (4.0, 8.0)
    sigma_ratio: float = 0.45
    # Per-scale V1 divisive contrast normalization semi-saturation.
    v1_c50: float = 0.015
    # V1 complex-cell contrast gate semi-saturation (suppresses uniform blank sky).
    gate_c50: float = 0.030
    # Half-pixel-aligned MT velocity lattice bounds (px/frame on working canvas).
    inner_u_max_px: float = 4.0
    inner_v_max_px: float = 2.5
    outer_u_max_px: float = 13.0
    outer_v_max_px: float = 4.0
    # Compact MT spatial pooling footprint: 'point1', 'cross5' (3x3 cross), or 'box9'.
    rf_mode: str = 'cross5'
    # Expansive cortical F-I selectivity gain (larger = sharper velocity tuning).
    fi_kappa: float = 12.0
    # Heeger squared divisive normalization semi-saturation.
    sigma_mt: float = 0.05
    # Within-MT lateral winner-take-most sharpening exponent (1.0 = off).
    lateral_sharpen_power: float = 2.0

    def __post_init__(self) -> None:
        if self.num_orientations < 2 or not self.wavelengths_px:
            raise ValueError('Invalid V1 Gabor orientation or wavelength specification')
        if any(w <= 1.0 for w in self.wavelengths_px) or self.sigma_ratio <= 0:
            raise ValueError('wavelengths_px must be > 1.0 and sigma_ratio > 0')
        if self.v1_c50 <= 0 or self.gate_c50 < 0:
            raise ValueError('Invalid V1 contrast normalization constants')
        if self.outer_u_max_px < self.inner_u_max_px or self.outer_v_max_px < self.inner_v_max_px:
            raise ValueError('Outer MT speed bounds must be >= inner bounds')
        if self.rf_mode not in ('point1', 'cross5', 'box9'):
            raise ValueError(f'Unsupported rf_mode: {self.rf_mode}')
        if self.fi_kappa <= 0 or self.sigma_mt <= 0 or self.lateral_sharpen_power < 1.0:
            raise ValueError('Invalid MT F-I or normalization parameters')


def build_v1_gabor_bank(
    num_orientations: int = 6,
    wavelengths_px: Tuple[float, ...] = (4.0, 8.0),
    sigma_ratio: float = 0.45,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Construct pre-wired zero-DC 2D quadrature Gabor V1 simple-cell pairs (even, odd)."""
    kernels: List[Tuple[np.ndarray, np.ndarray]] = []
    for lam in wavelengths_px:
        sig = float(lam) * float(sigma_ratio)
        rad = max(2, int(np.ceil(2.2 * sig)))
        coords = np.arange(-rad, rad + 1, dtype=np.float64)
        yy, xx = np.meshgrid(coords, coords, indexing='ij')
        env = np.exp(-0.5 * (xx * xx + yy * yy) / (sig * sig))
        env_sum = float(env.sum())
        for i in range(num_orientations):
            th = i * np.pi / num_orientations
            kx = (2.0 * np.pi / lam) * np.cos(th)
            ky = (2.0 * np.pi / lam) * np.sin(th)
            phase = kx * xx + ky * yy
            ke = env * np.cos(phase)
            ko = env * np.sin(phase)
            # Zero-DC LGN center-surround antagonism
            ke -= (ke.sum() / env_sum) * env
            ko -= (ko.sum() / env_sum) * env
            norm = float(np.sqrt((ke * ke + ko * ko).sum())) + 1e-12
            kernels.append(((ke / norm).astype(np.float32), (ko / norm).astype(np.float32)))
    return kernels


def build_halfpx_velocity_lattice(config: ReichardtMTConfig) -> np.ndarray:
    """Construct half-pixel-aligned 2D MT velocity preference bank (M, 2) float32."""
    u_in = np.arange(-config.inner_u_max_px, config.inner_u_max_px + 0.01, 0.5)
    v_in = np.arange(-config.inner_v_max_px, config.inner_v_max_px + 0.01, 0.5)
    ui, vi = np.meshgrid(u_in, v_in)
    parts = [np.stack([ui.ravel(), vi.ravel()], axis=-1)]

    if config.outer_u_max_px > config.inner_u_max_px:
        u_neg = np.arange(-config.outer_u_max_px, -config.inner_u_max_px - 0.25, 0.5)
        u_pos = np.arange(config.inner_u_max_px + 0.5, config.outer_u_max_px + 0.01, 0.5)
        u_out = np.concatenate([u_neg, u_pos])
        v_out = np.arange(-config.outer_v_max_px, config.outer_v_max_px + 0.01, 1.0)
        uo, vo = np.meshgrid(u_out, v_out)
        parts.append(np.stack([uo.ravel(), vo.ravel()], axis=-1))

    if config.outer_v_max_px > config.inner_v_max_px:
        u_top = np.arange(-config.inner_u_max_px, config.inner_u_max_px + 0.01, 1.0)
        v_neg = np.arange(-config.outer_v_max_px - 0.5, -config.inner_v_max_px - 0.5, 1.0)
        v_pos = np.arange(config.inner_v_max_px + 1.0, config.outer_v_max_px + 0.51, 1.0)
        v_top = np.concatenate([v_neg, v_pos])
        if len(v_top) > 0:
            ut, vt = np.meshgrid(u_top, v_top)
            parts.append(np.stack([ut.ravel(), vt.ravel()], axis=-1))

    return np.concatenate(parts, axis=0).astype(np.float32)


def _filter2d_edge(frame_hw: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D correlation with edge replication (uses OpenCV SIMD when available, else exact NumPy)."""
    if cv is not None:
        return cv.filter2D(frame_hw, cv.CV_32F, kernel, borderType=cv.BORDER_REPLICATE)
    kh, kw = kernel.shape
    ry, rx = kh // 2, kw // 2
    padded = np.pad(frame_hw, ((ry, ry), (rx, rx)), mode='edge')
    h, w = frame_hw.shape
    out = np.zeros((h, w), dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            wt = float(kernel[dy, dx])
            if abs(wt) > 1e-7:
                out += padded[dy : dy + h, dx : dx + w] * np.float32(wt)
    return out


def _upsample_2x_midpoint(arr_hwc: np.ndarray) -> np.ndarray:
    """Exact 2x bilinear midpoint grid: (2y, 2x) == (y, x) and odd indices are exact 0.5-px midpoints."""
    h, w, c = arr_hwc.shape
    out = np.empty((2 * h - 1, 2 * w - 1, c), dtype=np.float32)
    out[0::2, 0::2] = arr_hwc
    out[0::2, 1::2] = 0.5 * (arr_hwc[:, :-1] + arr_hwc[:, 1:])
    out[1::2, 0::2] = 0.5 * (arr_hwc[:-1, :] + arr_hwc[1:, :])
    out[1::2, 1::2] = 0.25 * (
        arr_hwc[:-1, :-1] + arr_hwc[:-1, 1:] + arr_hwc[1:, :-1] + arr_hwc[1:, 1:]
    )
    return out


class ReichardtV1ToMT:
    """End-to-end Phase B8 multi-scale 2D Gabor V1 -> 3-frame retinotopic-delay MT network."""

    def __init__(self, config: ReichardtMTConfig | None = None) -> None:
        self.config = config or ReichardtMTConfig()
        self.kernels = build_v1_gabor_bank(
            num_orientations=self.config.num_orientations,
            wavelengths_px=self.config.wavelengths_px,
            sigma_ratio=self.config.sigma_ratio,
        )
        self.num_scales = len(self.config.wavelengths_px)
        self.num_channels = 2 * len(self.kernels)
        self.velocities = build_halfpx_velocity_lattice(self.config)  # (M, 2) float32
        self.num_neurons = len(self.velocities)

        if self.config.rf_mode == 'point1':
            self.rf_offsets = np.array([(0, 0)], dtype=np.int64)
            self.rf_weights = np.array([1.0], dtype=np.float32)
        elif self.config.rf_mode == 'cross5':
            self.rf_offsets = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)], dtype=np.int64)
            self.rf_weights = np.array([0.32, 0.17, 0.17, 0.17, 0.17], dtype=np.float32)
        else:
            self.rf_offsets = np.array([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], dtype=np.int64)
            w = np.exp(-0.5 * (self.rf_offsets ** 2).sum(axis=-1) / (1.2 ** 2)).astype(np.float32)
            self.rf_weights = w / w.sum()

    def encode_v1_frame(self, gray_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute locally contrast-normalized 2D Gabor V1 map (H, W, C) and V1 contrast gate (H, W)."""
        cfg = self.config
        fr = np.asarray(gray_frame, dtype=np.float32) * np.float32(1.0 / 255.0)
        h, w = fr.shape
        feat = np.empty((h, w, self.num_channels), dtype=np.float32)
        for k, (ke, ko) in enumerate(self.kernels):
            feat[:, :, 2 * k] = _filter2d_edge(fr, ke)
            feat[:, :, 2 * k + 1] = _filter2d_edge(fr, ko)

        # Pure biological V1 complex-cell contrast energy (before per-scale normalization)
        # serves as the Naka-Rushton contrast gate suppressing uniform blank sky.
        raw_energy = np.sqrt((feat * feat).sum(axis=-1))
        if cfg.gate_c50 > 0.0:
            gate = raw_energy / (raw_energy + np.float32(cfg.gate_c50))
        else:
            gate = np.ones((h, w), dtype=np.float32)

        # Per-scale Carandini & Heeger divisive contrast normalization so fine low-contrast
        # road texture is preserved alongside high-contrast distant buildings/horizon.
        ch_per_scale = 2 * cfg.num_orientations
        c50_sq = np.float32(cfg.v1_c50 * cfg.v1_c50)
        for sc in range(self.num_scales):
            sl = slice(sc * ch_per_scale, (sc + 1) * ch_per_scale)
            en = np.sqrt((feat[:, :, sl] ** 2).sum(axis=-1, keepdims=True) + c50_sq)
            feat[:, :, sl] /= en

        # Unit-norm across concatenated scales so dot product lies strictly in [-1, +1].
        en_all = np.sqrt((feat * feat).sum(axis=-1, keepdims=True))
        feat /= np.maximum(en_all, np.float32(1e-6))
        return feat, gate.astype(np.float32)

    def forward_sequence(
        self,
        gray_clip: np.ndarray,
        points_px: np.ndarray,
        center_frames: np.ndarray,
    ) -> np.ndarray:
        """Run streaming low-RAM 3-frame V1 -> Reichardt MT over a grayscale clip.

        Parameters
        ----------
        gray_clip : (T, H, W) array
            Grayscale sequence (0..255).
        points_px : (S, 2) int array
            Retinotopic column coordinates (x, y) on the (W, H) canvas.
        center_frames : (N,) int array
            Center frame indices (must satisfy 1 <= t <= T - 2).

        Returns
        -------
        mt_population : (N, S, M) float32 array
            Nonnegative MT velocity-population firing rates.
        """
        clip = np.asarray(gray_clip)
        if clip.ndim != 3:
            raise ValueError(f'Expected 3D gray_clip (T, H, W), got {clip.shape}')
        T, Hh, Ww = clip.shape
        pts = np.asarray(points_px, dtype=np.int64)
        c_idx = np.asarray(center_frames, dtype=np.int64)
        if len(c_idx) == 0:
            return np.empty((0, len(pts), self.num_neurons), dtype=np.float32)
        if c_idx.min() < 1 or c_idx.max() > T - 2:
            raise ValueError(f'center_frames must satisfy 1 <= t <= {T - 2}')

        cfg = self.config
        S = len(pts)
        M = self.num_neurons
        R = len(self.rf_offsets)
        H2, W2 = 2 * Hh - 1, 2 * Ww - 1

        # Precompute exact integer indices on the 2x midpoint grid for all (S, R, M).
        du2 = np.rint(self.velocities[:, 0] * 2.0).astype(np.int64)
        dv2 = np.rint(self.velocities[:, 1] * 2.0).astype(np.int64)

        x_c = np.clip(pts[:, None, 0] + self.rf_offsets[None, :, 0], 0, Ww - 1)
        y_c = np.clip(pts[:, None, 1] + self.rf_offsets[None, :, 1], 0, Hh - 1)
        x2_c = 2 * x_c
        y2_c = 2 * y_c

        xp2 = x2_c[:, :, None] - du2[None, None, :]
        yp2 = y2_c[:, :, None] - dv2[None, None, :]
        xn2 = x2_c[:, :, None] + du2[None, None, :]
        yn2 = y2_c[:, :, None] + dv2[None, None, :]

        in_p = ((xp2 >= 0) & (xp2 < W2) & (yp2 >= 0) & (yp2 < H2)).astype(np.float32)
        in_n = ((xn2 >= 0) & (xn2 < W2) & (yn2 >= 0) & (yn2 < H2)).astype(np.float32)
        idx_p = np.clip(yp2, 0, H2 - 1) * W2 + np.clip(xp2, 0, W2 - 1)
        idx_n = np.clip(yn2, 0, H2 - 1) * W2 + np.clip(xn2, 0, W2 - 1)

        inv_denom = (1.0 / np.maximum(in_p + in_n, np.float32(1e-6))).astype(np.float32)
        w_p = in_p * inv_denom * self.rf_weights[None, :, None]
        w_n = in_n * inv_denom * self.rf_weights[None, :, None]

        # Streaming 3-frame sliding cache: keeps peak RAM < 25 MB regardless of sequence length T!
        v1_cache: dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        up_cache: dict[int, np.ndarray] = {}

        def get_v1(frame_i: int) -> Tuple[np.ndarray, np.ndarray]:
            if frame_i not in v1_cache:
                v1_cache[frame_i] = self.encode_v1_frame(clip[frame_i])
            return v1_cache[frame_i]

        def get_up(frame_i: int) -> np.ndarray:
            if frame_i not in up_cache:
                f_hwc, _ = get_v1(frame_i)
                up_cache[frame_i] = _upsample_2x_midpoint(f_hwc).reshape(H2 * W2, self.num_channels)
            return up_cache[frame_i]

        # Process in sorted frame order so the 3-frame cache is maximally reused and evicted cleanly.
        order = np.argsort(c_idx)
        pop = np.empty((len(c_idx), S, M), dtype=np.float32)
        kappa_f = np.float32(cfg.fi_kappa)
        sigma_mt_f = np.float32(cfg.sigma_mt)
        sharpen_p = float(cfg.lateral_sharpen_power)

        for pos_in_order, out_idx in enumerate(order):
            t = int(c_idx[out_idx])
            f_curr, g_curr = get_v1(t)
            fp = get_up(t - 1)
            fn = get_up(t + 1)

            zc = f_curr[y_c, x_c]  # (S, R, C)
            gc = (g_curr[y_c, x_c] * self.rf_weights[None, :]).sum(axis=-1)  # (S,)

            sim = np.zeros((S, M), dtype=np.float32)
            for r in range(R):
                zcr = zc[:, r, :]
                dp = np.einsum('smc,sc->sm', fp[idx_p[:, r, :]], zcr)
                dn = np.einsum('smc,sc->sm', fn[idx_n[:, r, :]], zcr)
                sim += dp * w_p[:, r, :] + dn * w_n[:, r, :]

            raw = np.exp(np.clip(kappa_f * (sim - np.float32(1.0)), np.float32(-40.0), np.float32(0.0)))
            raw *= gc[:, None]
            r2 = raw * raw
            p_t = r2 / (sigma_mt_f + r2.sum(axis=-1, keepdims=True))
            if sharpen_p > 1.0:
                mass = p_t.sum(axis=-1, keepdims=True)
                pw = np.power(p_t, np.float32(sharpen_p))
                p_t = mass * (pw / np.maximum(pw.sum(axis=-1, keepdims=True), np.float32(1e-20)))
            pop[out_idx] = p_t

            # Evict frames strictly behind next_t - 1 to keep memory strictly bounded.
            if pos_in_order + 1 < len(order):
                next_t = int(c_idx[order[pos_in_order + 1]])
                cutoff = next_t - 1
                for k_ev in [k for k in v1_cache if k < cutoff]:
                    del v1_cache[k_ev]
                for k_ev in [k for k in up_cache if k < cutoff]:
                    del up_cache[k_ev]

        return pop
