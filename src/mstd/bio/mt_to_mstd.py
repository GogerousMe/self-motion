"""Direct MT-population -> MSTd synaptic projection and rate dynamics.

No intermediate 2D optical-flow vector or scalar quality score is decoded
between MT and MSTd. Each MSTd neuron integrates nonnegative MT velocity
population activities via pre-wired retinotopic template synapses.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class MSTdConfig:
    """Biophysical configuration for the MSTd composite-motion population."""

    yaw_min_deg_s: float = -6.0
    yaw_max_deg_s: float = 6.0
    yaw_bins: int = 121
    heading_angles_deg: Tuple[float, ...] = (0.0,)
    # Template compatibility width in restored 160x48 px/s (matches 0.05/0.104).
    sigma_px_s: float = 0.05 / 0.104
    # Slow-speed MT -> rotational MSTd synaptic gain (native px/step half-point).
    slow_half_speed_px: float = 0.5
    # Temporal integration (ms).
    dt_ms: float = 26.0
    tau_ms: float = 104.0
    # Dynamics mode: 'leaky' (Phase B1 baseline) or 'shunting' (Phase B2 competition).
    dynamics: str = 'shunting'
    # Feedforward tonic pool inhibition threshold (fraction of mean MSTd drive).
    baseline_inhibition: float = 0.85
    # Ecological central-heading prior width in deg (None = uniform across headings).
    heading_prior_sigma_deg: float | None = None
    shunting_gain: float = 3.0
    shunting_recurrent: float = 0.5
    shunting_inhibition: float = 2.0
    shunting_half_sat: float = 0.35
    shunting_substeps: int = 4
    adaptation_gain: float = 0.0
    adaptation_tau_ms: float = 260.0

    def __post_init__(self) -> None:
        if self.yaw_bins < 3 or self.yaw_max_deg_s <= self.yaw_min_deg_s:
            raise ValueError('Invalid yaw grid')
        if not self.heading_angles_deg:
            raise ValueError('At least one heading angle required')
        if self.sigma_px_s <= 0 or self.slow_half_speed_px <= 0:
            raise ValueError('Positive template sigma and slow_half_speed_px required')
        if self.dt_ms <= 0 or self.tau_ms <= 0:
            raise ValueError('Positive dt_ms and tau_ms required')
        if self.dynamics not in ('leaky', 'shunting'):
            raise ValueError(f'Unsupported dynamics mode: {self.dynamics}')
        if self.baseline_inhibition < 0 or self.shunting_half_sat <= 0:
            raise ValueError('Invalid shunting threshold or half-saturation')
        if self.heading_prior_sigma_deg is not None and self.heading_prior_sigma_deg <= 0:
            raise ValueError('heading_prior_sigma_deg must be positive when set')

    def yaw_grid(self) -> np.ndarray:
        return np.linspace(self.yaw_min_deg_s, self.yaw_max_deg_s, self.yaw_bins, dtype=np.float64)

    def heading_grid(self) -> np.ndarray:
        return np.asarray(self.heading_angles_deg, dtype=np.float64)


def build_mt_to_mstd_weights(
    points_px: np.ndarray,
    intrinsics: dict,
    velocities_native: np.ndarray,
    *,
    native_to_restored_px_s: float = 2.0 / 0.104,
    config: MSTdConfig | None = None,
) -> np.ndarray:
    """Pre-wire retinotopic MT -> MSTd synaptic weight tensor.

    Parameters
    ----------
    points_px : (S, 2) array
        Retinal site coordinates on the restored 160x48 grid.
    intrinsics : dict
        Camera intrinsics {'fx_px', 'fy_px', 'cx_px', 'cy_px'} on restored grid.
    velocities_native : (M, 2) array
        Preferred velocities of the MT population in native px/step.
    native_to_restored_px_s : float
        Unit conversion from native px/step to restored px/s.
    config : MSTdConfig

    Returns
    -------
    weights : (S, M, H, Y) float32 array
        Nonnegative pre-wired synaptic weights from MT neuron (s, m) to
        MSTd neuron (heading h, yaw y).
    """
    cfg = config or MSTdConfig()
    pts = np.asarray(points_px, dtype=np.float64)
    vels = np.asarray(velocities_native, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError('points_px must have shape (S, 2)')
    if vels.ndim != 2 or vels.shape[1] != 2:
        raise ValueError('velocities_native must have shape (M, 2)')

    f = np.array([intrinsics['fx_px'], intrinsics['fy_px']], dtype=np.float64)
    c = np.array([intrinsics['cx_px'], intrinsics['cy_px']], dtype=np.float64)
    xy = (pts - c) / f  # (S, 2)
    x, y = xy[:, 0], xy[:, 1]

    # Unit right-yaw (deg/s) template at each retinal site in restored px/s.
    rot = -np.stack([1.0 + x * x, x * y], axis=-1) * f * (np.pi / 180.0)  # (S, 2)

    yaw_grid = cfg.yaw_grid()       # (Y,)
    head_grid = cfg.heading_grid()  # (H,)

    # Radial expansion unit vectors for each candidate heading h.
    foe_x = np.tan(np.deg2rad(head_grid))[:, None]  # (H, 1)
    radial = np.stack(
        [(x[None, :] - foe_x) * f[0], np.broadcast_to(y[None, :] * f[1], (len(head_grid), len(pts)))],
        axis=-1,
    )  # (H, S, 2)
    rad_norm = np.linalg.norm(radial, axis=-1, keepdims=True)
    unit = radial / np.maximum(rad_norm, 1e-9)  # (H, S, 2)
    degenerate = (rad_norm[..., 0] < 1e-6)      # (H, S)

    vels_px_s = vels * native_to_restored_px_s  # (M, 2)
    # Biological slow-speed subpopulation projection gain (depends only on MT neuron tuning).
    speed_gain = 1.0 / (1.0 + (vels ** 2).sum(axis=-1) / (cfg.slow_half_speed_px ** 2))  # (M,)

    # Residual velocity after subtracting yaw template: (S, M, Y, 2)
    delta = vels_px_s[None, :, None, :] - yaw_grid[None, None, :, None] * rot[:, None, None, :]
    u_d, v_d = delta[..., 0], delta[..., 1]  # (S, M, Y)

    weights = np.empty((len(pts), len(vels), len(head_grid), len(yaw_grid)), dtype=np.float32)
    inv_2sig2 = 0.5 / (cfg.sigma_px_s ** 2)
    for h_idx in range(len(head_grid)):
        ux = unit[h_idx, :, 0, None, None]
        uy = unit[h_idx, :, 1, None, None]
        tang = ux * v_d - uy * u_d
        inward = np.minimum(ux * u_d + uy * v_d, 0.0)
        loss = tang * tang + inward * inward
        if degenerate[h_idx].any():
            deg_mask = degenerate[h_idx]
            loss[deg_mask] = u_d[deg_mask] ** 2 + v_d[deg_mask] ** 2
        w_h = np.exp(-loss * inv_2sig2) * speed_gain[None, :, None]
        weights[:, :, h_idx, :] = w_h.astype(np.float32)
    return weights


class MSTdPopulation:
    """End-to-end MSTd population integrating direct MT population rates."""

    def __init__(
        self,
        points_px: np.ndarray,
        intrinsics: dict,
        velocities_native: np.ndarray,
        *,
        native_to_restored_px_s: float = 2.0 / 0.104,
        config: MSTdConfig | None = None,
    ) -> None:
        self.config = config or MSTdConfig()
        self.yaw_grid = self.config.yaw_grid()
        self.heading_grid = self.config.heading_grid()
        self.weights = build_mt_to_mstd_weights(
            points_px,
            intrinsics,
            velocities_native,
            native_to_restored_px_s=native_to_restored_px_s,
            config=self.config,
        )  # (S, M, H, Y)
        self.num_sites, self.num_mt, self.num_headings, self.num_yaws = self.weights.shape
        self._w_flat = self.weights.reshape(self.num_sites * self.num_mt, self.num_headings * self.num_yaws)

    def instantaneous_drive(self, mt_population: np.ndarray, *, normalize_drive: bool = True) -> np.ndarray:
        """Compute instantaneous MSTd synaptic drive directly from MT firing rates.

        Parameters
        ----------
        mt_population : (..., S, M) nonnegative array
        normalize_drive : bool
            Global divisive gain control across MSTd neurons per frame.

        Returns
        -------
        drive : (..., H, Y) float64 array
        """
        pop = np.asarray(mt_population, dtype=np.float32)
        if pop.shape[-2:] != (self.num_sites, self.num_mt):
            raise ValueError(f'Expected trailing shape {(self.num_sites, self.num_mt)}, got {pop.shape[-2:]}')
        if not np.isfinite(pop).all() or (pop < 0).any():
            raise ValueError('MT population rates must be finite and nonnegative')
        lead = pop.shape[:-2]
        flat = pop.reshape(-1, self.num_sites * self.num_mt)
        drive = (flat @ self._w_flat).astype(np.float64).reshape(*lead, self.num_headings, self.num_yaws)
        if normalize_drive:
            mean_drive = drive.mean(axis=(-2, -1), keepdims=True)
            drive = drive / np.maximum(mean_drive, 1e-12)
        return drive

    def integrate_sequence(self, drive: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        """Run temporal neural dynamics across a sequence of MSTd drives.

        Resets state cleanly at clip boundaries or frame gaps when ``rows``
        (shape ``(T, 2)`` of ``(clip_id, frame_idx)``) is provided.
        """
        x = np.asarray(drive, dtype=np.float64)
        if x.ndim != 3 or x.shape[1:] != (self.num_headings, self.num_yaws):
            raise ValueError(f'Expected drive shape (T, {self.num_headings}, {self.num_yaws}), got {x.shape}')
        cfg = self.config
        T = len(x)
        out = np.empty_like(x)
        if T == 0:
            return out

        def is_contiguous(t: int) -> bool:
            if rows is None:
                return True
            return bool(rows[t - 1, 0] == rows[t, 0] and rows[t - 1, 1] + 1 == rows[t, 1])

        if cfg.dynamics == 'leaky':
            decay = float(np.exp(-cfg.dt_ms / cfg.tau_ms))
            out[0] = x[0]
            for t in range(1, T):
                if is_contiguous(t):
                    out[t] = decay * out[t - 1] + (1.0 - decay) * x[t]
                else:
                    out[t] = x[t]
            return out

        # Grossberg / Layton shunting competitive dynamics with feedforward tonic
        # pool inhibition and optional spike-frequency adaptation.
        h_dt = cfg.dt_ms / cfg.shunting_substeps
        n_cells = self.num_headings * self.num_yaws
        state = np.zeros(n_cells, dtype=np.float64)
        adapt = np.zeros(n_cells, dtype=np.float64)
        c2 = cfg.shunting_half_sat ** 2

        # Optional ecological central-heading prior (Duffy & Wurtz 1991 MSTd over-representation).
        if cfg.heading_prior_sigma_deg is not None and self.num_headings > 1:
            h_prior = np.exp(-0.5 * (self.heading_grid / cfg.heading_prior_sigma_deg) ** 2)[:, None]
        else:
            h_prior = np.ones((self.num_headings, 1), dtype=np.float64)

        for t in range(T):
            if t == 0 or not is_contiguous(t):
                state[:] = 0.0
                adapt[:] = 0.0
            # Feedforward tonic pool inhibition removes flat background before competition.
            frame_drive = x[t] * h_prior
            mean_d = float(frame_drive.mean())
            supra = np.maximum(frame_drive - cfg.baseline_inhibition * mean_d, 0.0).reshape(n_cells)
            # Soft contrast gain control (preserves peak sharpness without amplifying flat noise).
            inp_scaled = supra / (0.25 * max(mean_d, 1e-12) + float(supra.max()))
            for _ in range(cfg.shunting_substeps):
                fb = (state * state) / (c2 + state * state)
                total_fb = float(fb.sum())
                inh = cfg.shunting_inhibition * (total_fb - fb) / max(n_cells - 1, 1)
                exc = cfg.shunting_gain * inp_scaled + cfg.shunting_recurrent * fb
                da = (-state + (1.0 - state) * exc - state * (inh + cfg.adaptation_gain * adapt)) / cfg.tau_ms
                state = np.clip(state + h_dt * da, 0.0, 1.0)
                if cfg.adaptation_gain > 0.0:
                    adapt = np.clip(adapt + h_dt * (state - adapt) / cfg.adaptation_tau_ms, 0.0, 1.0)
            out[t] = state.reshape(self.num_headings, self.num_yaws)
        return out

    def decode_yaw(self, activity: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Local continuous parabolic peak readout over the yaw population.

        Returns
        -------
        yaw_deg_s : (T,) float64 array
        heading_deg : (T,) float64 array
        """
        act = np.asarray(activity, dtype=np.float64)
        if act.ndim != 3 or act.shape[1:] != (self.num_headings, self.num_yaws):
            raise ValueError(f'Expected activity shape (T, {self.num_headings}, {self.num_yaws})')
        # Collapse heading axis by max activity across headings (single heading = index 0).
        h_idx = act.argmax(axis=1)  # (T, Y)
        curve = act.max(axis=1)     # (T, Y)
        if not np.isfinite(curve).all():
            raise ValueError('Non-finite MSTd activity')
        i = curve.argmax(axis=1)
        rows = np.arange(len(i))
        mid = curve[rows, i]
        left = curve[rows, np.maximum(i - 1, 0)]
        right = curve[rows, np.minimum(i + 1, self.num_yaws - 1)]
        shift = 0.5 * (right - left) / np.maximum(2.0 * mid - left - right, 1e-15)
        shift[(i == 0) | (i == self.num_yaws - 1)] = 0.0
        step = float(self.yaw_grid[1] - self.yaw_grid[0])
        yaw = self.yaw_grid[i] + np.clip(shift, -0.5, 0.5) * step
        heading = self.heading_grid[h_idx[rows, i]]
        return yaw, heading
