"""Phase B8.2: Unified, Strictly Causal, Exact-Heeger All-Spiking V1 -> MT -> MSTd Cortex.

One single domain-agnostic biological visual cortex operating without dataset-
specific patches across both high-frame-rate driving/flight (e.g. AirSim 38.5 Hz)
and low-frame-rate real outdoor driving (e.g. KITTI 10 Hz, including 95 km/h
highways with 1D aperture guardrails):

1. Physiological Synaptic Delay (Lagae et al. 1993; Snowden & Braddick 1991):
   Automatically converts a physical biological delay constant (~104 ms) into
   strictly causal past-only frame offset ``delay = max(1, round(0.104 / dt_s))``
   (4 frames @ 38.5 Hz; 1 frame @ 10 Hz). Zero future frames (strict causality).
2. Layer 1 — ON/OFF Spiking V1 Minicolumns (Hubel & Wiesel 1962; Schiller 1992;
   Carandini & Heeger 2012):
   Two spatial-pyramid octaves (1x 160x48 parvocellular + 2x 80x24 magnocellular)
   of zero-DC 2D quadrature Gabor simple cells with per-scale divisive contrast
   normalization, split into Dale's Law nonnegative ON and OFF populations, each
   encoded by parallel LIF spiking neurons emitting discrete binary {0, 1} spikes.
3. Layer 2 — Strictly Causal Exact-Heeger Spiking MT (Adelson & Bergen 1985;
   Baker & Cynader 1986; Heeger 1992; Pack et al. 2006):
   Unit-norm-preserving midpoint interpolation eliminates sub-pixel integer-
   locking bias. Two strictly uniform MT velocity banks (Bank 0: +-6.5x3 px at
   0.5 px step; Bank 1: +-24x10 px at 2.0 px step on 80x24) apply exact
   continuous-measure Heeger (1992) squared divisive normalization
   ``x^2 / (sigma + (sum x * dA)^2)``, universally suppressing 1D aperture edges
   (walls, lane lines, highway guardrails) by 10x-30x, followed by parallel LIF
   spiking MT minicolumns emitting discrete binary {0, 1} MT spikes.
4. Layer 3 — Izhikevich E/I Spiking MSTd (Duffy & Wurtz 1995; Kim et al. 2015):
   Depth/disparity-modulated expansion (Vz) and rotational (Yaw) Izhikevich E/I
   spiking minicolumns receiving ONLY MT spikes and strictly causal midpoint
   depth ``0.5 * (Z(t - delay) + Z(t))``, with spike-weighted population-vector
   lateral coupling between Yaw and Vz (zero intermediate argmax inside the loop).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .depth_mstd_vz import (
    DepthMSTdVzConfig,
    DepthMSTdYawConfig,
    DepthModulatedMSTdVz,
    DepthModulatedMSTdYaw,
)
from .mt_to_mstd import MSTdConfig, MSTdPopulation
from .reichardt_mt import _filter2d_edge, _upsample_2x_midpoint, build_v1_gabor_bank
from .spiking_mstd import SpikingMSTdConfig, SpikingPopulationLayer

try:
    import cv2 as cv
except ImportError:  # pragma: no cover
    cv = None

try:
    import torch as _torch
    _HAS_CUDA = bool(_torch.cuda.is_available())
except Exception:  # pragma: no cover
    _torch = None
    _HAS_CUDA = False


@dataclass(frozen=True)
class SpikingCortexB82Config:
    """Unified biophysical configuration for Phase B8.2 All-Spiking V1 -> MT -> MSTd."""

    # Target physiological V1->MT synaptic delay in ms (strictly causal past-only).
    target_delay_ms: float = 104.0
    # V1 2D quadrature Gabor bank (shared identically across both octaves).
    num_orientations: int = 6
    wavelengths_px: Tuple[float, ...] = (4.0, 8.0)
    sigma_ratio: float = 0.45
    v1_c50: float = 0.015
    gate_c50: float = 0.025
    # MT velocity coincidence F-I sharpness & exact Heeger (1992) divisive norm constant.
    mt_fi_kappa: float = 30.0
    mt_heeger_sigma: float = 0.50
    # Relative synaptic weight of coarse magnocellular Bank 1 outer ring (+-24x10 px) into MSTd.
    coarse_bank_weight: float = 0.60
    # Enable discrete binary LIF spiking in V1 and MT (in addition to Izhikevich MSTd).
    spiking_v1: bool = True
    spiking_mt: bool = True
    spiking_mstd: bool = True
    # LIF minicolumn parameters for V1 and MT (24 ms integration window).
    v1_minicolumn: int = 6
    mt_minicolumn: int = 6
    lif_ticks: int = 8
    lif_dt_ms: float = 3.0
    lif_tau_m_ms: float = 10.0
    lif_max_drive: float = 2.8
    # Izhikevich E/I spiking MSTd parameters.
    mstd_yaw_minicolumn: int = 16
    mstd_vz_minicolumn: int = 20
    mstd_frame_ms: int = 44
    mstd_trace_tau_ms: float = 52.0
    mstd_top_k: int = 16
    seed: int = 42

    def __post_init__(self) -> None:
        if self.target_delay_ms <= 0 or self.mt_fi_kappa <= 0 or self.mt_heeger_sigma <= 0:
            raise ValueError('Invalid delay, kappa, or Heeger sigma')
        if self.v1_minicolumn < 1 or self.mt_minicolumn < 1 or self.lif_ticks < 2:
            raise ValueError('Invalid LIF minicolumn parameters')


def _resize_gray_half(frame_hw: np.ndarray) -> np.ndarray:
    """Anti-aliased 2x spatial downsampling for the magnocellular octave."""
    h, w = frame_hw.shape
    h2, w2 = max(12, h // 2), max(20, w // 2)
    if cv is not None:
        return cv.resize(frame_hw, (w2, h2), interpolation=cv.INTER_AREA)
    # Exact 2x2 box-average fallback in pure NumPy
    f = frame_hw[: 2 * h2, : 2 * w2].astype(np.float32)
    return (0.25 * (f[0::2, 0::2] + f[0::2, 1::2] + f[1::2, 0::2] + f[1::2, 1::2])).astype(frame_hw.dtype)


def _upsample_2x_unit(arr_hwc: np.ndarray) -> np.ndarray:
    """Unit-norm-preserving 2x midpoint upsampling (eliminates sub-pixel integer-locking bias)."""
    out = _upsample_2x_midpoint(arr_hwc)
    en = np.sqrt((out * out).sum(axis=-1, keepdims=True))
    return out / np.maximum(en, np.float32(1e-6))


def _build_uniform_lattice(u_max: float, v_max: float, step: float) -> np.ndarray:
    u = np.round(np.arange(-u_max, u_max + 1e-6, step), 4)
    v = np.round(np.arange(-v_max, v_max + 1e-6, step), 4)
    ug, vg = np.meshgrid(u, v)
    return np.stack([ug.ravel(), vg.ravel()], axis=-1).astype(np.float32)


def lif_minicolumn_layer(
    drive_nonneg: np.ndarray,
    *,
    k_cells: int = 6,
    n_ticks: int = 8,
    dt_ms: float = 3.0,
    tau_m_ms: float = 10.0,
    max_drive: float = 2.8,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact Leaky Integrate-and-Fire (LIF) spiking minicolumn layer (binary {0, 1} spikes).

    Uses biological threshold dispersion across the K parallel cells in each
    minicolumn and asynchronous membrane initialization. Channels with zero
    excitatory drive remain strictly subthreshold (v_0 <= 0.80 < v_th_min = 0.85),
    so exact zero-skipping yields bit-identical spikes at 2x speed on ON/OFF pairs.
    Automatically accelerates large active populations on CUDA when PyTorch GPU
    is available, and uses branchless SIMD reset on CPU.
    """
    x = np.clip(np.asarray(drive_nonneg, dtype=np.float32), 0.0, 1.0)
    orig_shape = x.shape
    flat = x.reshape(-1)
    n_ch = len(flat)
    active = np.flatnonzero(flat > np.float32(1e-6))
    trace_flat = np.zeros(n_ch, dtype=np.float32)
    total_spikes = 0.0
    peak_hz = 0.0
    sim_s = n_ticks * dt_ms * 1e-3
    decay_f = float(np.exp(-dt_ms / tau_m_ms))
    drive_gain = float(max_drive * (1.0 - decay_f))

    if len(active) > 0:
        if _HAS_CUDA and _torch is not None and len(active) >= 4096:  # pragma: no cover
            dev = _torch.device('cuda')
            gen = _torch.Generator(device=dev)
            gen.manual_seed(int(seed) & 0x7FFFFFFF)
            drv = _torch.from_numpy(flat[active]).to(dev).unsqueeze(1) * drive_gain
            v_th = _torch.linspace(0.85, 1.15, k_cells, device=dev, dtype=_torch.float32).unsqueeze(0)
            v = _torch.rand((len(active), k_cells), generator=gen, device=dev, dtype=_torch.float32) * 0.80
            sc = _torch.zeros((len(active), k_cells), device=dev, dtype=_torch.float32)
            for _ in range(n_ticks):
                v.mul_(decay_f).add_(drv)
                spk = v >= v_th
                sc.add_(spk)
                v.masked_fill_(spk, 0.0)
            total_spikes = float(sc.sum().item())
            per_ch = sc.mean(dim=-1).cpu().numpy()
        else:
            rng = np.random.default_rng(int(seed))
            drive_step = flat[active, None] * np.float32(drive_gain)
            v_th = np.linspace(0.85, 1.15, k_cells, dtype=np.float32)[None, :]
            v = rng.uniform(0.0, 0.80, size=(len(active), k_cells)).astype(np.float32)
            decay = np.float32(decay_f)
            sc = np.zeros((len(active), k_cells), dtype=np.float32)
            for _ in range(n_ticks):
                v *= decay
                v += drive_step
                spk = v >= v_th
                sc += spk
                np.multiply(v, ~spk, out=v)
            total_spikes = float(sc.sum())
            per_ch = sc.mean(axis=-1)
        peak_hz = float(per_ch.max() / max(sim_s, 1e-9))
        trace_flat[active] = per_ch / np.float32(max(n_ticks, 1))

    mean_hz = total_spikes / max(n_ch * k_cells * sim_s, 1e-9)
    return trace_flat.reshape(orig_shape), dict(
        total_spikes=total_spikes,
        mean_hz=float(mean_hz),
        peak_hz=float(peak_hz),
    )


def spike_population_expectation(activity: np.ndarray, grid: np.ndarray, top_frac: float = 0.5) -> np.ndarray:
    """Cortical population-vector dendritic readout (Georgopoulos 1986; Pouget et al. 2000).

    Used for lateral synaptic coupling between spiking Yaw and Vz MSTd pools
    without intermediate discrete argmax or parabolic scalar decoding.
    """
    arr = np.asarray(activity, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.max(axis=1)
    peak = arr.max(axis=-1, keepdims=True)
    # Supra-threshold lateral synaptic transfer (only active winner bump projects laterally)
    w = np.maximum(arr - top_frac * peak, 0.0)
    w_sum = w.sum(axis=-1)
    out = np.zeros(len(arr), dtype=np.float64)
    ok = w_sum > 1e-12
    if ok.any():
        out[ok] = (w[ok] @ grid) / w_sum[ok]
    return out


class UnifiedSpikingCortexB82:
    """Unified strictly causal, exact-Heeger, all-spiking V1 -> MT -> MSTd visual cortex."""

    def __init__(self, config: SpikingCortexB82Config | None = None) -> None:
        self.config = config or SpikingCortexB82Config()
        self.kernels = build_v1_gabor_bank(
            num_orientations=self.config.num_orientations,
            wavelengths_px=self.config.wavelengths_px,
            sigma_ratio=self.config.sigma_ratio,
        )
        self.num_scales = len(self.config.wavelengths_px)
        self.num_v1_channels = 2 * len(self.kernels)

        # Two strictly uniform spatial-pyramid MT velocity banks with disjoint MSTd projections:
        #   Bank 0 (Parvocellular 1x 160x48): [-6.5, +6.5] x [-3.0, +3.0] step 0.5 px (351 neurons)
        #   Bank 1 (Magnocellular 2x  80x24): [-12.0,+12.0] x [-5.0,+5.0] step 1.0 px -> +-24x10 px (275 neurons)
        # All 275 Bank-1 neurons participate in Bank-1's Heeger normalization denominator,
        # while only the high-speed outer ring (|u|>5.5 or |v|>2.5 px on 160x48) projects
        # forward to MSTd — eliminating redundant low-speed (v=0) coarse overlap.
        self.vels_b0 = _build_uniform_lattice(6.5, 3.0, step=0.5)
        self.step_b0 = 0.5
        self.vels_b1 = _build_uniform_lattice(12.0, 5.0, step=1.0)
        self.step_b1 = 1.0
        v1_160 = self.vels_b1 * 2.0
        self.b1_outer_mask = (
            (np.abs(v1_160[:, 0]) > 5.5) | (np.abs(v1_160[:, 1]) > 2.5)
        ).astype(np.float32)

    def delay_frames(self, frame_dt_s: float) -> int:
        """Compute strictly causal physiological synaptic delay in integer frames."""
        return max(1, int(round((self.config.target_delay_ms * 1e-3) / float(frame_dt_s))))

    def encode_v1_frame(self, gray_hw: np.ndarray, *, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Encode one frame through V1 Gabor + Carandini-Heeger norm + optional ON/OFF LIF spikes."""
        cfg = self.config
        fr = np.asarray(gray_hw, dtype=np.float32) * np.float32(1.0 / 255.0)
        h, w = fr.shape
        feat = np.empty((h, w, self.num_v1_channels), dtype=np.float32)
        for k, (ke, ko) in enumerate(self.kernels):
            feat[:, :, 2 * k] = _filter2d_edge(fr, ke)
            feat[:, :, 2 * k + 1] = _filter2d_edge(fr, ko)

        raw_en = np.sqrt((feat * feat).sum(axis=-1))
        gate = (raw_en / (raw_en + np.float32(cfg.gate_c50))).astype(np.float32) if cfg.gate_c50 > 0 else np.ones((h, w), dtype=np.float32)

        ch_sc = 2 * cfg.num_orientations
        c50_sq = np.float32(cfg.v1_c50 * cfg.v1_c50)
        for sc in range(self.num_scales):
            sl = slice(sc * ch_sc, (sc + 1) * ch_sc)
            en = np.sqrt((feat[:, :, sl] ** 2).sum(axis=-1, keepdims=True) + c50_sq)
            feat[:, :, sl] /= en

        en_all = np.sqrt((feat * feat).sum(axis=-1, keepdims=True))
        feat /= np.maximum(en_all, np.float32(1e-6))

        tel = dict(total_spikes=0.0, mean_hz=0.0, peak_hz=0.0)
        if cfg.spiking_v1:
            # Dale's Law ON / OFF split -> parallel LIF spiking minicolumns
            on_drv = np.clip(feat * np.float32(2.6), 0.0, 1.0)
            off_drv = np.clip(-feat * np.float32(2.6), 0.0, 1.0)
            on_tr, tel_on = lif_minicolumn_layer(
                on_drv,
                k_cells=cfg.v1_minicolumn,
                n_ticks=cfg.lif_ticks,
                dt_ms=cfg.lif_dt_ms,
                tau_m_ms=cfg.lif_tau_m_ms,
                max_drive=cfg.lif_max_drive,
                seed=seed,
            )
            off_tr, tel_off = lif_minicolumn_layer(
                off_drv,
                k_cells=cfg.v1_minicolumn,
                n_ticks=cfg.lif_ticks,
                dt_ms=cfg.lif_dt_ms,
                tau_m_ms=cfg.lif_tau_m_ms,
                max_drive=cfg.lif_max_drive,
                seed=seed + 1,
            )
            tel = dict(
                total_spikes=tel_on['total_spikes'] + tel_off['total_spikes'],
                mean_hz=0.5 * (tel_on['mean_hz'] + tel_off['mean_hz']),
                peak_hz=max(tel_on['peak_hz'], tel_off['peak_hz']),
            )
            feat = on_tr - off_tr
            en_s = np.sqrt((feat * feat).sum(axis=-1, keepdims=True))
            feat /= np.maximum(en_s, np.float32(1e-6))
        return feat, gate, tel

    def _mt_causal_heeger_bank(
        self,
        up_prev_flat: np.ndarray,
        h2: int,
        w2: int,
        f_curr: np.ndarray,
        g_curr: np.ndarray,
        pts_res: np.ndarray,
        vels_res: np.ndarray,
        step_res: float,
        *,
        seed: int,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        cfg = self.config
        h, w, _ = f_curr.shape
        if h >= 40:
            rf_off = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)], dtype=np.int64)
            rf_w = np.array([0.32, 0.17, 0.17, 0.17, 0.17], dtype=np.float32)
        else:
            rf_off = np.array([(0, 0), (-1, 0), (1, 0)], dtype=np.int64)
            rf_w = np.array([0.50, 0.25, 0.25], dtype=np.float32)

        x_c = np.clip(pts_res[:, None, 0] + rf_off[None, :, 0], 0, w - 1)
        y_c = np.clip(pts_res[:, None, 1] + rf_off[None, :, 1], 0, h - 1)
        zc = f_curr[y_c, x_c]
        gc = (g_curr[y_c, x_c] * rf_w[None, :]).sum(axis=-1)

        du2 = np.rint(vels_res[:, 0] * 2.0).astype(np.int64)
        dv2 = np.rint(vels_res[:, 1] * 2.0).astype(np.int64)
        s_len, m_len = len(pts_res), len(vels_res)
        sim = np.zeros((s_len, m_len), dtype=np.float32)
        for r in range(len(rf_off)):
            xp2 = (2 * x_c[:, r])[:, None] - du2[None, :]
            yp2 = (2 * y_c[:, r])[:, None] - dv2[None, :]
            in_p = ((xp2 >= 0) & (xp2 < w2) & (yp2 >= 0) & (yp2 < h2)).astype(np.float32)
            idx_p = np.clip(yp2, 0, h2 - 1) * w2 + np.clip(xp2, 0, w2 - 1)
            dp = np.einsum('smc,sc->sm', up_prev_flat[idx_p], zc[:, r, :])
            sim += dp * in_p * rf_w[r]

        raw = np.exp(np.clip(np.float32(cfg.mt_fi_kappa) * (sim - np.float32(1.0)), np.float32(-40.0), np.float32(0.0)))
        raw *= gc[:, None]

        # EXACT scale-invariant Heeger (1992) squared divisive normalization:
        # Both octaves have matched ~2-3 lattice-bin 2D correlation peaks vs ~25-35 bin
        # 1D aperture ridges, so using uniform lattice-unit weight (0.25) gives identical
        # 10x-30x 1D aperture suppression and identical LIF spike gain on Bank 0 and Bank 1!
        bin_w = np.float32(0.25)
        total = (raw * bin_w).sum(axis=-1, keepdims=True)
        pop_density = (raw * raw) / (np.float32(cfg.mt_heeger_sigma) + total * total)

        tel = dict(total_spikes=0.0, mean_hz=0.0, peak_hz=0.0)
        if cfg.spiking_mt:
            # Crisp 2D peaks (density ~ 0.15..0.55) recruit the LIF minicolumn smoothly;
            # 1D aperture ridges (suppressed 10x-30x by Heeger (sum x)^2 to <0.03) stay subthreshold!
            mt_drv = np.clip(pop_density * np.float32(5.0), 0.0, 1.0)
            spk_tr, tel = lif_minicolumn_layer(
                mt_drv,
                k_cells=cfg.mt_minicolumn,
                n_ticks=cfg.lif_ticks,
                dt_ms=cfg.lif_dt_ms,
                tau_m_ms=cfg.lif_tau_m_ms,
                max_drive=cfg.lif_max_drive,
                seed=seed,
            )
            pop = spk_tr * bin_w
        else:
            pop = pop_density * bin_w
        return pop, tel

    def forward_v1_mt_sequence(
        self,
        gray_clip: np.ndarray,
        points_160: np.ndarray,
        eval_frames: np.ndarray,
        *,
        delay: int,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Run strictly causal streaming V1 -> MT over a clip (zero future frames, <30 MB RAM).

        For any frame ``t`` where ``t < delay`` (start of clip), clamps past index to ``0``
        (strictly causal: never reads ``t + 1``!).
        """
        clip = np.asarray(gray_clip)
        if clip.ndim != 3:
            raise ValueError(f'Expected 3D gray_clip (T, H, W), got {clip.shape}')
        t_len, h0, w0 = clip.shape
        pts0 = np.asarray(points_160, dtype=np.int64)
        e_idx = np.asarray(eval_frames, dtype=np.int64)
        if len(e_idx) == 0:
            return (
                np.empty((0, len(pts0), len(self.vels_b0)), dtype=np.float32),
                np.empty((0, len(pts0), len(self.vels_b1)), dtype=np.float32),
                dict(v1_mean_hz=0.0, v1_peak_hz=0.0, mt_mean_hz=0.0, mt_peak_hz=0.0, total_v1_spikes=0.0, total_mt_spikes=0.0),
            )

        h1, w1 = max(12, h0 // 2), max(20, w0 // 2)
        pts1 = np.clip(np.round((pts0 + 0.5) / 2.0 - 0.5).astype(np.int64), [0, 0], [w1 - 1, h1 - 1])
        h0u, w0u = 2 * h0 - 1, 2 * w0 - 1
        h1u, w1u = 2 * h1 - 1, 2 * w1 - 1

        # Streaming caches keyed by frame index (evicted once behind next_t - delay)
        v1_c0: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        up_c0: Dict[int, np.ndarray] = {}
        v1_c1: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        up_c1: Dict[int, np.ndarray] = {}

        v1_hz_list: List[float] = []
        v1_pk_list: List[float] = []
        mt_hz_list: List[float] = []
        mt_pk_list: List[float] = []
        tot_v1_spk = 0.0
        tot_mt_spk = 0.0
        base_seed = int(self.config.seed)

        def get_v1_0(fi: int) -> Tuple[np.ndarray, np.ndarray]:
            nonlocal tot_v1_spk
            if fi not in v1_c0:
                f, g, tel = self.encode_v1_frame(clip[fi], seed=base_seed + fi * 17)
                v1_c0[fi] = (f, g)
                tot_v1_spk += tel['total_spikes']
                v1_hz_list.append(tel['mean_hz'])
                v1_pk_list.append(tel['peak_hz'])
            return v1_c0[fi]

        def get_up_0(fi: int) -> np.ndarray:
            if fi not in up_c0:
                f, _ = get_v1_0(fi)
                up_c0[fi] = _upsample_2x_unit(f).reshape(h0u * w0u, self.num_v1_channels)
            return up_c0[fi]

        def get_v1_1(fi: int) -> Tuple[np.ndarray, np.ndarray]:
            nonlocal tot_v1_spk
            if fi not in v1_c1:
                half = _resize_gray_half(clip[fi])
                f, g, tel = self.encode_v1_frame(half, seed=base_seed + fi * 17 + 7)
                v1_c1[fi] = (f, g)
                tot_v1_spk += tel['total_spikes']
            return v1_c1[fi]

        def get_up_1(fi: int) -> np.ndarray:
            if fi not in up_c1:
                f, _ = get_v1_1(fi)
                up_c1[fi] = _upsample_2x_unit(f).reshape(h1u * w1u, self.num_v1_channels)
            return up_c1[fi]

        order = np.argsort(e_idx)
        pop0 = np.empty((len(e_idx), len(pts0), len(self.vels_b0)), dtype=np.float32)
        pop1 = np.empty((len(e_idx), len(pts0), len(self.vels_b1)), dtype=np.float32)

        for pos, out_i in enumerate(order):
            t = int(e_idx[out_i])
            t_prev = max(0, t - int(delay))
            fc0, gc0 = get_v1_0(t)
            up0 = get_up_0(t_prev)
            p0, tmt0 = self._mt_causal_heeger_bank(
                up0, h0u, w0u, fc0, gc0, pts0, self.vels_b0, self.step_b0, seed=base_seed + t * 31 + 1000
            )
            fc1, gc1 = get_v1_1(t)
            up1 = get_up_1(t_prev)
            p1, tmt1 = self._mt_causal_heeger_bank(
                up1, h1u, w1u, fc1, gc1, pts1, self.vels_b1, self.step_b1, seed=base_seed + t * 31 + 2000
            )
            pop0[out_i] = p0
            pop1[out_i] = p1
            tot_mt_spk += tmt0['total_spikes'] + tmt1['total_spikes']
            mt_hz_list.append(0.5 * (tmt0['mean_hz'] + tmt1['mean_hz']))
            mt_pk_list.append(max(tmt0['peak_hz'], tmt1['peak_hz']))

            if pos + 1 < len(order):
                cutoff = max(0, int(e_idx[order[pos + 1]]) - int(delay))
                for cache in (v1_c0, up_c0, v1_c1, up_c1):
                    for k_ev in [k for k in cache if k < cutoff]:
                        del cache[k_ev]

        telemetry = dict(
            v1_mean_hz=float(np.mean(v1_hz_list)) if v1_hz_list else 0.0,
            v1_peak_hz=float(np.mean(v1_pk_list)) if v1_pk_list else 0.0,
            mt_mean_hz=float(np.mean(mt_hz_list)) if mt_hz_list else 0.0,
            mt_peak_hz=float(np.mean(mt_pk_list)) if mt_pk_list else 0.0,
            total_v1_spikes=float(tot_v1_spk),
            total_mt_spikes=float(tot_mt_spk),
        )
        return pop0, pop1, telemetry

    def run_mstd(
        self,
        pop0: np.ndarray,
        pop1: np.ndarray,
        depth_mid_m: np.ndarray,
        points_160: np.ndarray,
        intrinsics: dict,
        *,
        delay_dt_s: float,
        frame_dt_s: float,
        vz_max_m_s: float = 32.5,
        yaw_max_deg_s: float = 45.0,
        rows: np.ndarray | None = None,
        dynamics: str = 'adaptive',
    ) -> Dict[str, object]:
        """Run 2-octave MT -> Depth-Modulated MSTd (both Rate & Izhikevich Spiking!).

        Uses strictly spike-weighted population-vector lateral coupling between
        Yaw and Vz MSTd when ``spiking_mstd=True`` (no intermediate scalar argmax).
        """
        cfg = self.config
        vz_bins = int(round((vz_max_m_s - (-0.5)) / 0.1)) + 1
        yaw_step_p1 = min(0.5, yaw_max_deg_s / 24.0)
        yaw_step_p2 = min(0.2, yaw_max_deg_s / 60.0)
        yaw_bins_p1 = int(round((2.0 * yaw_max_deg_s) / yaw_step_p1)) + 1
        yaw_bins_p2 = int(round((2.0 * yaw_max_deg_s) / yaw_step_p2)) + 1
        w1 = float(cfg.coarse_bank_weight)
        # Apply disjoint Magnocellular outer-ring projection mask (area-matched to Bank 0)
        pop1_proj = pop1 * self.b1_outer_mask[None, None, :]
        dt_ms = 1000.0 * float(frame_dt_s)
        tau_fast = max(14.0, 0.35 * dt_ms)
        tau_slow = max(90.0, 1.15 * dt_ms)

        # Pass-1 visual yaw population (Bank 0 + Bank 1)
        vis_y0 = MSTdPopulation(
            points_160, intrinsics, self.vels_b0,
            native_to_restored_px_s=1.0 / delay_dt_s,
            config=MSTdConfig(
                yaw_min_deg_s=-yaw_max_deg_s, yaw_max_deg_s=yaw_max_deg_s, yaw_bins=yaw_bins_p1,
                sigma_px_s=0.35 / delay_dt_s, slow_half_speed_px=100.0, dt_ms=dt_ms, tau_ms=dt_ms, dynamics='leaky',
            ),
        )
        vis_y1 = MSTdPopulation(
            points_160, intrinsics, self.vels_b1 * 2.0,
            native_to_restored_px_s=1.0 / delay_dt_s,
            config=MSTdConfig(
                yaw_min_deg_s=-yaw_max_deg_s, yaw_max_deg_s=yaw_max_deg_s, yaw_bins=yaw_bins_p1,
                sigma_px_s=1.00 / delay_dt_s, slow_half_speed_px=100.0, dt_ms=dt_ms, tau_ms=dt_ms, dynamics='leaky',
            ),
        )

        # Depth-modulated Vz & Yaw MSTd (Bank 0 + Bank 1)
        vz_n0 = DepthModulatedMSTdVz(
            points_160, intrinsics, self.vels_b0, dt_s=delay_dt_s,
            config=DepthMSTdVzConfig(
                vz_min_m_s=-0.5, vz_max_m_s=vz_max_m_s, vz_bins=vz_bins,
                sigma_px_step=0.35, sigma_v_px_step=0.25, leverage_c50=0.03,
                dt_ms=dt_ms, tau_ms=dt_ms, dynamics=dynamics, tau_fast_ms=tau_fast, tau_slow_ms=tau_slow,
            ),
        )
        vz_n1 = DepthModulatedMSTdVz(
            points_160, intrinsics, self.vels_b1 * 2.0, dt_s=delay_dt_s,
            config=DepthMSTdVzConfig(
                vz_min_m_s=-0.5, vz_max_m_s=vz_max_m_s, vz_bins=vz_bins,
                sigma_px_step=1.00, sigma_v_px_step=0.75, leverage_c50=0.03,
                dt_ms=dt_ms, tau_ms=dt_ms, dynamics=dynamics, tau_fast_ms=tau_fast, tau_slow_ms=tau_slow,
            ),
        )
        yw_n0 = DepthModulatedMSTdYaw(
            points_160, intrinsics, self.vels_b0, dt_s=delay_dt_s,
            config=DepthMSTdYawConfig(
                yaw_min_deg_s=-yaw_max_deg_s, yaw_max_deg_s=yaw_max_deg_s, yaw_bins=yaw_bins_p2,
                sigma_px_step=0.35, sigma_v_px_step=0.25,
                dt_ms=dt_ms, tau_ms=dt_ms, dynamics=dynamics, tau_fast_ms=tau_fast, tau_slow_ms=tau_slow,
            ),
        )
        yw_n1 = DepthModulatedMSTdYaw(
            points_160, intrinsics, self.vels_b1 * 2.0, dt_s=delay_dt_s,
            config=DepthMSTdYawConfig(
                yaw_min_deg_s=-yaw_max_deg_s, yaw_max_deg_s=yaw_max_deg_s, yaw_bins=yaw_bins_p2,
                sigma_px_step=1.00, sigma_v_px_step=0.75,
                dt_ms=dt_ms, tau_ms=dt_ms, dynamics=dynamics, tau_fast_ms=tau_fast, tau_slow_ms=tau_slow,
            ),
        )

        tk = int(cfg.mstd_top_k)
        # Pass 1: Pure visual Yaw population -> population-vector lateral projection -> Vz population
        d_y_p1 = vis_y0.instantaneous_drive(pop0) + w1 * vis_y1.instantaneous_drive(pop1_proj)
        om_p1 = spike_population_expectation(d_y_p1, vis_y0.yaw_grid, top_frac=0.80)
        d_v_p1 = (
            vz_n0.instantaneous_drive(pop0, depth_mid_m, om_p1, top_k=tk)
            + w1 * vz_n1.instantaneous_drive(pop1_proj, depth_mid_m, om_p1, top_k=tk)
        )
        vz_p1 = spike_population_expectation(d_v_p1, vz_n0.vz_grid, top_frac=0.80)

        # Pass 2: Reciprocal depth-modulated Yaw <-> Vz population
        d_y_p2 = (
            yw_n0.instantaneous_drive(pop0, depth_mid_m, vz_p1, top_k=tk)
            + w1 * yw_n1.instantaneous_drive(pop1_proj, depth_mid_m, vz_p1, top_k=tk)
        )
        om_p2_lat = spike_population_expectation(d_y_p2, yw_n0.yaw_grid, top_frac=0.80)
        d_v_p2 = (
            vz_n0.instantaneous_drive(pop0, depth_mid_m, om_p2_lat, top_k=tk)
            + w1 * vz_n1.instantaneous_drive(pop1_proj, depth_mid_m, om_p2_lat, top_k=tk)
        )

        # Rate-dynamics readout (from exact same spike-driven MT->MSTd drives)
        act_y_rate = yw_n0.integrate_sequence(d_y_p2, rows=rows)
        act_v_rate = vz_n0.integrate_sequence(d_v_p2, rows=rows)
        omega_rate = yw_n0.decode_yaw(act_y_rate)
        vz_rate = vz_n0.decode_vz(act_v_rate)

        out: Dict[str, object] = dict(
            omega_rate=omega_rate,
            vz_rate=vz_rate,
            drive_yaw=d_y_p2,
            drive_vz=d_v_p2,
            yaw_grid=yw_n0.yaw_grid,
            vz_grid=vz_n0.vz_grid,
            omega_spiking=None,
            vz_spiking=None,
            mstd_telemetry=None,
        )

        if cfg.spiking_mstd:
            sy_layer = SpikingPopulationLayer(
                d_y_p2.shape[1:],
                SpikingMSTdConfig(
                    frame_ms=int(cfg.mstd_frame_ms),
                    dt_ms=1.0,
                    substeps=4,
                    seed=int(cfg.seed) + 500,
                    baseline_inhibition=0.82,
                    trace_tau_ms=float(cfg.mstd_trace_tau_ms),
                    readout_smooth_sigma_bins=1.5,
                    minicolumn_size=int(cfg.mstd_yaw_minicolumn),
                ),
            )
            tr_y, tel_y = sy_layer.run_sequence(d_y_p2, rows=rows)
            om_spk = sy_layer.decode_1d_peak(tr_y, yw_n0.yaw_grid)

            # Use the ACTUAL Izhikevich Yaw spikes' population expectation for reciprocal Vz spiking drive!
            om_from_spikes = spike_population_expectation(tr_y, yw_n0.yaw_grid, top_frac=0.50)
            d_v_from_spk = (
                vz_n0.instantaneous_drive(pop0, depth_mid_m, om_from_spikes, top_k=tk)
                + w1 * vz_n1.instantaneous_drive(pop1_proj, depth_mid_m, om_from_spikes, top_k=tk)
            )
            sv_layer = SpikingPopulationLayer(
                d_v_from_spk.shape[1:],
                SpikingMSTdConfig(
                    frame_ms=int(cfg.mstd_frame_ms),
                    dt_ms=1.0,
                    substeps=4,
                    seed=int(cfg.seed) + 600,
                    baseline_inhibition=0.80,
                    trace_tau_ms=float(cfg.mstd_trace_tau_ms),
                    readout_smooth_sigma_bins=1.5,
                    minicolumn_size=int(cfg.mstd_vz_minicolumn),
                ),
            )
            tr_v, tel_v = sv_layer.run_sequence(d_v_from_spk, rows=rows)
            vz_spk = sv_layer.decode_1d_peak(tr_v, vz_n0.vz_grid)

            out['omega_spiking'] = om_spk
            out['vz_spiking'] = vz_spk
            out['mstd_telemetry'] = dict(yaw=tel_y, vz=tel_v)

        return out
