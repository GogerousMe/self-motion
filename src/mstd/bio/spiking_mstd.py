"""Conductance-based Izhikevich E/I spiking MSTd network (Phase B5).

Directly reuses the project's existing neuromorphic primitives in
``mstd.neural`` (IzhikevichPopulation, ExpConductance, DelayLine,
PoissonEncoder) to run a genuine co-driven Rate vs Spiking verification on
the exact same pure feedforward MT -> MSTd synaptic drives (yaw and Vz).

Architecture per population (Dale's Law E/I loop):
  MT population drive -> PoissonEncoder (pooled afferent spikes)
                      -> DelayLine (1 ms) -> AMPA ExpConductance (tau=5 ms)
                      -> Excitatory MSTd IzhikevichPopulation (E)
                      -> DelayLine (1 ms) -> AMPA ExpConductance
                      -> Fast-Spiking Inhibitory Interneuron Pool (I, 16 cells)
                      -> DelayLine (1 ms) -> GABA ExpConductance (tau=10 ms)
                      -> Lateral inhibition back onto all E neurons
  E spikes -> Postsynaptic exponential trace -> Population peak readout.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp
import time
from typing import Dict, Tuple

import numpy as np

from mstd.neural import DelayLine, ExpConductance, IzhikevichPopulation, PoissonEncoder
from mstd.v1 import ArrayOps


@dataclass(frozen=True)
class SpikingMSTdConfig:
    """Biophysical parameters for the Izhikevich E/I spiking MSTd layer."""

    frame_ms: int = 26
    dt_ms: float = 1.0
    substeps: int = 4
    seed: int = 42
    # Feedforward tonic pool inhibition threshold (matches rate Shunting MSTd).
    baseline_inhibition: float = 0.85
    # Peak pooled presynaptic Poisson input rate (Hz) per MSTd neuron.
    max_input_hz: float = 450.0
    # Synaptic conductances (effective Izhikevich units, calibrated for 10-120 Hz firing).
    input_weight: float = 0.095
    e_to_i_weight: float = 0.08
    i_to_e_weight: float = 0.012
    tau_exc_ms: float = 5.0
    tau_inh_ms: float = 10.0
    delay_ticks: int = 1
    num_inhibitory: int = 16
    # Excitatory pyramidal neuron parameters (RS/low-adaptation cortical cell).
    exc_a: float = 0.05
    exc_b: float = 0.2
    exc_c: float = -65.0
    exc_d: float = 4.0
    # Fast-spiking inhibitory interneuron parameters (FS PV basket cell).
    inh_a: float = 0.1
    inh_b: float = 0.2
    inh_c: float = -65.0
    inh_d: float = 2.0
    # Postsynaptic spike-trace time constant for continuous readout (ms).
    trace_tau_ms: float = 104.0
    # Local population smoothing kernel radius (in grid bins) for Poisson-jitter-robust readout.
    readout_smooth_sigma_bins: float = 1.5
    # Number of parallel excitatory pyramidal neurons per tuning minicolumn (Mountcastle 1997).
    minicolumn_size: int = 1
    # Optional ecological heading prior (used when H > 1).
    heading_prior_sigma_deg: float | None = None

    def __post_init__(self) -> None:
        if self.frame_ms < 1 or self.dt_ms <= 0 or self.substeps < 1:
            raise ValueError('Invalid spiking simulation timing parameters')
        if self.dt_ms / self.substeps > 0.5:
            raise ValueError('Izhikevich integration substep must be <= 0.5 ms')
        if self.max_input_hz <= 0 or self.trace_tau_ms <= 0 or self.num_inhibitory < 1 or self.minicolumn_size < 1:
            raise ValueError('Positive max_input_hz, trace_tau_ms, num_inhibitory, and minicolumn_size required')


def _gaussian_1d_smooth(arr: np.ndarray, sigma: float, axis: int = -1) -> np.ndarray:
    """Smooth spike-trace population curve along the tuning axis for peak readout."""
    if sigma <= 0:
        return arr
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    moved = np.moveaxis(arr, axis, -1)
    pad = np.pad(moved, [(0, 0)] * (moved.ndim - 1) + [(radius, radius)], mode='edge')
    out = np.zeros_like(moved, dtype=np.float64)
    for i, w in enumerate(k):
        out += w * pad[..., i:i + moved.shape[-1]]
    return np.moveaxis(out, -1, axis)


class SpikingPopulationLayer:
    """Izhikevich E/I spiking circuit driven by nonnegative rate-population drives."""

    def __init__(
        self,
        shape: Tuple[int, ...],
        config: SpikingMSTdConfig | None = None,
        heading_grid: np.ndarray | None = None,
    ) -> None:
        self.config = config or SpikingMSTdConfig()
        self.shape = tuple(int(s) for s in shape)
        self.n_bins = int(np.prod(self.shape))
        self.col_size = int(self.config.minicolumn_size)
        self.n_exc = self.n_bins * self.col_size
        self.op = ArrayOps(backend='numpy', device='cpu')
        cfg = self.config

        self.encoder = PoissonEncoder(self.op, seed=cfg.seed)
        self.exc_pop = IzhikevichPopulation(
            self.op, (self.n_exc,), a=cfg.exc_a, b=cfg.exc_b, c=cfg.exc_c, d=cfg.exc_d
        )
        self.inh_pop = IzhikevichPopulation(
            self.op, (cfg.num_inhibitory,), a=cfg.inh_a, b=cfg.inh_b, c=cfg.inh_c, d=cfg.inh_d
        )
        self.in_delay = DelayLine(self.op, (self.n_exc,), delay=cfg.delay_ticks)
        self.e2i_delay = DelayLine(self.op, (cfg.num_inhibitory,), delay=cfg.delay_ticks)
        self.i2e_delay = DelayLine(self.op, (self.n_exc,), delay=cfg.delay_ticks)

        self.g_exc_in = ExpConductance(self.op, (self.n_exc,), tau_ms=cfg.tau_exc_ms)
        self.g_e2i = ExpConductance(self.op, (cfg.num_inhibitory,), tau_ms=cfg.tau_exc_ms)
        self.g_i2e = ExpConductance(self.op, (self.n_exc,), tau_ms=cfg.tau_inh_ms)
        self.zero_inh_for_i = np.zeros((cfg.num_inhibitory,), dtype=np.float32)

        if heading_grid is not None and cfg.heading_prior_sigma_deg is not None and len(heading_grid) > 1:
            self.h_prior = np.exp(-0.5 * (np.asarray(heading_grid, dtype=np.float64) / cfg.heading_prior_sigma_deg) ** 2)[:, None]
        else:
            self.h_prior = None

        self.reset()

    def reset(self) -> None:
        self.exc_pop.reset()
        self.inh_pop.reset()
        self.in_delay.reset()
        self.e2i_delay.reset()
        self.i2e_delay.reset()
        self.g_exc_in.reset()
        self.g_e2i.reset()
        self.g_i2e.reset()
        self.trace = np.zeros((self.n_exc,), dtype=np.float64)

    def _prepare_rates_hz(self, frame_drive: np.ndarray) -> np.ndarray:
        cfg = self.config
        x = np.asarray(frame_drive, dtype=np.float64)
        if self.h_prior is not None:
            x = x * self.h_prior
        mean_d = float(x.mean())
        supra = np.maximum(x - cfg.baseline_inhibition * mean_d, 0.0).reshape(self.n_bins)
        scaled = supra / (0.25 * max(mean_d, 1e-12) + float(supra.max()))
        rates_1 = (scaled * cfg.max_input_hz).astype(np.float32)
        if self.col_size == 1:
            return rates_1
        return np.repeat(rates_1, self.col_size)

    def run_sequence(
        self,
        drives: np.ndarray,
        rows: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Simulate the E/I spiking circuit across a sequence of frame drives.

        Resets membrane voltages, conductances, delays, and traces at clip
        boundaries or frame gaps when ``rows`` (clip_id, frame_idx) is given.

        Returns
        -------
        traces : (T, *shape) float64 array
            Postsynaptic spike-trace population activities at the end of each frame.
        telemetry : dict
            Spike counts, firing rates (Hz), wall-clock time, and seed metadata.
        """
        cfg = self.config
        x = np.asarray(drives, dtype=np.float64)
        if x.shape[1:] != self.shape:
            raise ValueError(f'Expected drive trailing shape {self.shape}, got {x.shape[1:]}')
        T = len(x)
        traces = np.empty((T, *self.shape), dtype=np.float64)
        if T == 0:
            return traces, dict(total_exc_spikes=0.0, total_inh_spikes=0.0, mean_exc_hz=0.0, mean_inh_hz=0.0, wall_s=0.0)

        self.encoder.reset()
        n_ticks = int(round(cfg.frame_ms / cfg.dt_ms))
        trace_decay = exp(-cfg.dt_ms / cfg.trace_tau_ms)
        w_in = np.float32(cfg.input_weight)
        # Normalize E->I weight by number of E cells so inhibitory pool stays balanced across 1D/2D grids.
        w_e2i = np.float32(cfg.e_to_i_weight * (121.0 / max(self.n_exc, 1)))
        w_i2e = np.float32(cfg.i_to_e_weight)

        total_exc = 0.0
        total_inh = 0.0
        peak_exc_per_frame = 0.0
        t0 = time.perf_counter()

        for t in range(T):
            contiguous = (
                t > 0
                and (
                    rows is None
                    or (rows[t - 1, 0] == rows[t, 0] and rows[t - 1, 1] + 1 == rows[t, 1])
                )
            )
            if not contiguous:
                self.reset()

            rates_hz = self._prepare_rates_hz(x[t])
            frame_exc_counts = np.zeros((self.n_exc,), dtype=np.float64)

            for _ in range(n_ticks):
                # 1. Deliver delayed synaptic arrivals before stepping neuron ODEs.
                g_e = self.g_exc_in.step(self.in_delay.read(), cfg.dt_ms)
                g_i_lat = self.g_i2e.step(self.i2e_delay.read(), cfg.dt_ms)
                g_e2i_now = self.g_e2i.step(self.e2i_delay.read(), cfg.dt_ms)

                # 2. Advance excitatory MSTd and inhibitory interneuron Izhikevich populations.
                exc_spk = self.exc_pop.step(g_e, g_i_lat, cfg.dt_ms, substeps=cfg.substeps)
                inh_spk = self.inh_pop.step(g_e2i_now, self.zero_inh_for_i, cfg.dt_ms, substeps=cfg.substeps)

                # 3. Sample incoming MT Poisson spikes and write delayed synaptic events.
                in_spk = self.encoder.sample(rates_hz, cfg.dt_ms)
                self.in_delay.write(in_spk * w_in)
                e_sum = float(exc_spk.sum())
                i_sum = float(inh_spk.sum())
                self.e2i_delay.write(np.full((cfg.num_inhibitory,), e_sum * w_e2i, dtype=np.float32))
                self.i2e_delay.write(np.full((self.n_exc,), i_sum * w_i2e, dtype=np.float32))

                # 4. Update postsynaptic readout trace.
                self.trace = self.trace * trace_decay + exc_spk
                frame_exc_counts += exc_spk
                total_exc += e_sum
                total_inh += i_sum

            peak_exc_per_frame += float(frame_exc_counts.reshape(self.n_bins, self.col_size).mean(axis=1).max())
            traces[t] = self.trace.reshape(*self.shape, self.col_size).mean(axis=-1)

        wall_s = time.perf_counter() - t0
        total_sim_s = T * (cfg.frame_ms / 1000.0)
        telemetry = dict(
            seed=int(cfg.seed),
            total_exc_spikes=float(total_exc),
            total_inh_spikes=float(total_inh),
            mean_exc_hz=float(total_exc / (self.n_exc * total_sim_s)),
            mean_inh_hz=float(total_inh / (cfg.num_inhibitory * total_sim_s)),
            mean_peak_exc_hz=float((peak_exc_per_frame / T) / (cfg.frame_ms / 1000.0)),
            wall_s=float(wall_s),
        )
        return traces, telemetry

    def decode_1d_peak(self, traces: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """Read out continuous peak along the last axis (yaw or Vz) with local Gaussian smoothing."""
        arr = np.asarray(traces, dtype=np.float64)
        if arr.ndim == 3:
            # Collapse heading axis by max activity across headings (H, Y -> Y)
            smoothed = _gaussian_1d_smooth(arr, self.config.readout_smooth_sigma_bins, axis=-1)
            curve = smoothed.max(axis=1)
        elif arr.ndim == 2:
            curve = _gaussian_1d_smooth(arr, self.config.readout_smooth_sigma_bins, axis=-1)
        else:
            raise ValueError(f'Expected 2D or 3D trace array, got shape {arr.shape}')

        i = curve.argmax(axis=1)
        rows = np.arange(len(i))
        mid = curve[rows, i]
        left = curve[rows, np.maximum(i - 1, 0)]
        right = curve[rows, np.minimum(i + 1, len(grid) - 1)]
        shift = 0.5 * (right - left) / np.maximum(2.0 * mid - left - right, 1e-15)
        shift[(i == 0) | (i == len(grid) - 1)] = 0.0
        step = float(grid[1] - grid[0])
        return grid[i] + np.clip(shift, -0.5, 0.5) * step
