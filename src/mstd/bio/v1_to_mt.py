"""Pure feedforward V1 -> MT velocity-population model (Phase B1).

Implements a biologically grounded V1 -> MT cascade without runtime matrix
inversion, pseudo-inverse derivative recovery, Lucas-Kanade 2x2 solves, or
hand-crafted cornerness scores:

1. Fixed pre-wired V1 -> MT synaptic weights derived once at initialization
   from the 28 degree-6 steerable MotionEnergy V1 orientations
   (Simoncelli & Heeger 1998, Vision Research).
2. Local V1 contrast divisive normalization (Carandini & Heeger 2012).
3. Two selectable spatial RF integration modes:
   - 'rf_linear': Gaussian spatial pooling followed by MT velocity-plane E/I
     (single-stage Simoncelli & Heeger 1998).
   - 'subunit': Nonlinear velocity-selective subunit pooling before spatial RF
     integration (Rust et al. 2006; Qian, Andersen & Adelson 1994 transparent
     motion — prevents depth-edge mixing into phantom intermediate velocities).
4. Dale's Law nonnegative out-of-plane inhibition + Weiss-Simoncelli-Adelson
   (2002) tonic slow-speed prior + expansive cortical F-I curve.
5. Direction-opponent inhibition (Heeger et al. 1999) + Heeger (1992)
   power-law divisive normalization across the MT velocity population.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from typing import Tuple

import numpy as np

from mstd.v1 import ORIENTATIONS


@dataclass(frozen=True)
class MTConfig:
    """Biophysical parameters for the feedforward V1 -> MT population."""

    # Inner uniform slow-motion lattice (zero density bias near stationary).
    inner_max_px: float = 0.45
    inner_grid_n: int = 19
    # Outer fast-motion rings (prevents boundary clamping during fast translation).
    outer_speeds_px: Tuple[float, ...] = (0.68, 1.0, 1.5, 2.3, 3.5)
    outer_dirs: int = 16
    # Spatial RF Gaussian width over 3x3 subfield offsets in {-1, 0, +1}.
    rf_sigma: float = 1.5
    # Local V1 divisive normalization semi-saturation.
    sigma_v1: float = 1.0
    # Contrast response semi-saturation (suppresses blank/zero-texture patches).
    contrast_c50: float = 0.05
    # Expansive cortical F-I selectivity gain (larger = narrower velocity tuning).
    fi_kappa: float = 200.0
    # Weiss-Simoncelli-Adelson (2002) tonic slow-speed prior weight.
    slow_prior: float = 0.002
    # Direction-opponent inhibition weight (Heeger et al. 1999).
    opponent_weight: float = 0.3
    # Divisive normalization exponent (1 = linear, 2 = Heeger squared norm) & c50.
    norm_power: float = 2.0
    sigma_mt: float = 10.0
    # Spatial pooling architecture: 'rf_linear' or 'subunit'.
    pooling_mode: str = 'subunit'
    # Optional second-stage MT divisive normalization after subunit pooling.
    subunit_sigma: float = 10.0
    stage2_norm: bool = False
    stage2_sigma: float = 0.01

    def __post_init__(self) -> None:
        if self.inner_grid_n < 3 or self.inner_grid_n % 2 != 1:
            raise ValueError('inner_grid_n must be an odd integer >= 3 (contains exact zero)')
        if self.inner_max_px <= 0:
            raise ValueError('inner_max_px must be positive')
        if self.outer_dirs < 4 or self.outer_dirs % 2 != 0:
            raise ValueError('outer_dirs must be an even integer >= 4 for exact opponency')
        if any(s <= self.inner_max_px for s in self.outer_speeds_px):
            raise ValueError('outer_speeds_px must exceed inner_max_px')
        if self.rf_sigma <= 0 or self.sigma_v1 <= 0 or self.contrast_c50 < 0:
            raise ValueError('Invalid V1/RF normalization constants')
        if self.fi_kappa <= 0 or self.slow_prior < 0 or not 0.0 <= self.opponent_weight <= 1.0:
            raise ValueError('Invalid MT F-I or opponent parameters')
        if self.norm_power <= 0 or self.sigma_mt <= 0 or self.subunit_sigma <= 0:
            raise ValueError('Invalid MT divisive normalization parameters')
        if self.pooling_mode not in ('rf_linear', 'subunit'):
            raise ValueError(f'Unsupported pooling_mode: {self.pooling_mode}')


class VelocityLattice:
    """Inversion-symmetric 2D MT velocity preference bank (native px/step)."""

    def __init__(self, config: MTConfig) -> None:
        g = np.linspace(-config.inner_max_px, config.inner_max_px, config.inner_grid_n, dtype=np.float64)
        ug, vg = np.meshgrid(g, g)
        inner = np.stack([ug.ravel(), vg.ravel()], axis=-1)  # (N^2, 2)
        n_inner = len(inner)
        self.zero_index = n_inner // 2

        thetas = np.arange(config.outer_dirs, dtype=np.float64) * (2.0 * np.pi / config.outer_dirs)
        outer_list = [
            (s * np.cos(th), s * np.sin(th))
            for s in config.outer_speeds_px
            for th in thetas
        ]
        if outer_list:
            outer = np.asarray(outer_list, dtype=np.float64)
            self.velocities = np.concatenate([inner, outer], axis=0)
        else:
            self.velocities = inner
        self.num_neurons = len(self.velocities)
        self.speed_sq = (self.velocities ** 2).sum(axis=-1)
        self.speeds = np.sqrt(self.speed_sq)

        # Exact opposite-velocity partner index (-v_m) for direction-opponent inhibition.
        opp = np.empty(self.num_neurons, dtype=np.int64)
        # Inner lattice is reversed under (u, v) -> (-u, -v).
        opp[:n_inner] = np.arange(n_inner - 1, -1, -1, dtype=np.int64)
        half_dirs = config.outer_dirs // 2
        for ring_idx in range(len(config.outer_speeds_px)):
            base = n_inner + ring_idx * config.outer_dirs
            for d in range(config.outer_dirs):
                opp[base + d] = base + ((d + half_dirs) % config.outer_dirs)
        self.opponent_index = opp
        # Verify exact inversion symmetry.
        np.testing.assert_allclose(self.velocities[self.opponent_index], -self.velocities, atol=1e-12)


def build_steerable_v1_to_mt_weights(
    velocities: np.ndarray,
    orientations: Tuple[Tuple[float, ...], ...] = ORIENTATIONS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute fixed Simoncelli-Heeger (1998) degree-6 V1 -> MT synaptic weights.

    Because the 28 MotionEnergy V1 channels compute squared 3rd-order steerable
    spatiotemporal derivatives (n_f . w)^6, and there are exactly C(6+2, 2) = 28
    homogeneous degree-6 monomials in (w_x, w_y, w_t), both the isotropic total
    energy ||w||^6 and the out-of-plane motion energy (u w_x + v w_y + w_t)^2 ||w||^4
    are exact linear combinations of the 28 V1 complex-cell channels.

    This basis inversion happens ONCE at network construction (wiring time),
    never at inference time.

    Returns
    -------
    w_tot : (28,) float64 array
        Synaptic weights reading out isotropic total energy ||w||^6.
    w_err : (M, 28) float64 array
        Synaptic weights reading out out-of-plane energy for each MT neuron m.
    """
    dirs = np.asarray(orientations, dtype=np.float64).T  # (28, 3)
    if dirs.shape != (28, 3):
        raise ValueError(f'Expected 28x3 V1 orientations, got {dirs.shape}')

    monomials = [(a, b, 6 - a - b) for a in range(7) for b in range(7 - a)]
    idx = {m: i for i, m in enumerate(monomials)}
    basis = np.zeros((28, 28), dtype=np.float64)
    for f in range(28):
        nx, ny, nt = dirs[f]
        for j, (a, b, c) in enumerate(monomials):
            mult = factorial(6) // (factorial(a) * factorial(b) * factorial(c))
            basis[f, j] = mult * (nx ** a) * (ny ** b) * (nt ** c)

    # Isotropic total energy ||w||^6 = (w_x^2 + w_y^2 + w_t^2)^3
    c_tot = np.zeros(28, dtype=np.float64)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                e = [0, 0, 0]
                e[i] += 2
                e[j] += 2
                e[k] += 2
                c_tot[idx[tuple(e)]] += 1.0
    w_tot = np.linalg.solve(basis.T, c_tot)

    # 3x3 symmetric basis for w_p * w_q * ||w||^4
    w_sym = np.zeros((3, 3, 28), dtype=np.float64)
    for p in range(3):
        for q in range(3):
            c_pq = np.zeros(28, dtype=np.float64)
            for i in range(3):
                for j in range(3):
                    e = [0, 0, 0]
                    e[p] += 1
                    e[q] += 1
                    e[i] += 2
                    e[j] += 2
                    c_pq[idx[tuple(e)]] += 1.0
            w_sym[p, q] = np.linalg.solve(basis.T, c_pq)

    vels = np.asarray(velocities, dtype=np.float64)
    if vels.ndim != 2 or vels.shape[1] != 2:
        raise ValueError('velocities must have shape (M, 2)')
    v_tilde = np.concatenate([vels, np.ones((len(vels), 1), dtype=np.float64)], axis=-1)
    w_err = np.einsum('mp,mq,pqf->mf', v_tilde, v_tilde, w_sym)
    return w_tot, w_err


class FeedforwardMT:
    """Pure feedforward V1 -> MT velocity-population network."""

    def __init__(
        self,
        config: MTConfig | None = None,
        orientations: Tuple[Tuple[float, ...], ...] = ORIENTATIONS,
    ) -> None:
        self.config = config or MTConfig()
        self.lattice = VelocityLattice(self.config)
        w_tot, w_err = build_steerable_v1_to_mt_weights(self.lattice.velocities, orientations)
        self.w_tot = w_tot.astype(np.float32)       # (28,)
        self.w_err = w_err.astype(np.float32)       # (M, 28)
        self.speed_sq = self.lattice.speed_sq.astype(np.float32)

        # Fixed 3x3 Gaussian receptive-field spatial pooling kernel.
        grid = np.array([(x, y) for y in range(-1, 2) for x in range(-1, 2)], dtype=np.float32)
        g_rf = np.exp(-0.5 * (grid ** 2).sum(axis=1) / (self.config.rf_sigma ** 2))
        self.rf_kernel = (g_rf / g_rf.sum()).astype(np.float32)

        # Mask excluding the stationary neuron from opponent self-inhibition.
        self._moving_mask = np.ones(self.lattice.num_neurons, dtype=np.float32)
        self._moving_mask[self.lattice.zero_index] = 0.0

    def _apply_opponent_and_norm(
        self,
        raw: np.ndarray,
        *,
        sigma: float,
        power: float,
        opponent_weight: float,
    ) -> np.ndarray:
        if opponent_weight > 0.0:
            opp = raw[..., self.lattice.opponent_index] * self._moving_mask
            x = np.maximum(raw - np.float32(opponent_weight) * opp, np.float32(0.0))
        else:
            x = raw
        total = x.sum(axis=-1, keepdims=True)
        if power == 1.0:
            return x / (np.float32(sigma) + total)
        if power == 2.0:
            return (x * x) / (np.float32(sigma) + total * total)
        return (x ** power) / (np.float32(sigma) + (total ** power))

    def _velocity_activation(self, r_v1_norm: np.ndarray, contrast_gate: np.ndarray) -> np.ndarray:
        """Map locally contrast-normalized V1 rates (..., 28) to unnormalized MT F-I rates (..., M)."""
        cfg = self.config
        e_tot = np.maximum(r_v1_norm @ self.w_tot, np.float32(0.0))
        # Dale's Law: out-of-plane inhibitory synaptic drive is strictly nonnegative.
        e_err = np.maximum(r_v1_norm @ self.w_err.T, np.float32(0.0))
        err_frac = e_err / np.maximum(e_tot[..., None], np.float32(1e-6))
        # Weiss-Simoncelli-Adelson slow-speed prior + expansive cortical F-I curve.
        penalty = err_frac + np.float32(cfg.slow_prior) * self.speed_sq
        raw = np.exp(-np.clip(np.float32(cfg.fi_kappa) * penalty, np.float32(0.0), np.float32(60.0)))
        return raw * contrast_gate[..., None]

    def forward(self, v1_rates: np.ndarray, *, chunk_size: int = 256) -> np.ndarray:
        """Run pure feedforward V1 -> MT population response.

        Parameters
        ----------
        v1_rates : array of shape (..., 9, 28) or (..., 28)
            Nonnegative 28-channel MotionEnergy V1 responses. When the second-to-last
            axis has length 9, it is treated as the 3x3 spatial RF subfields.

        Returns
        -------
        mt_rates : float32 array of shape (..., M)
            Nonnegative MT velocity-population firing rates.
        """
        r = np.asarray(v1_rates, dtype=np.float32)
        if r.shape[-1] != 28 or not np.isfinite(r).all() or (r < 0).any():
            raise ValueError('v1_rates must be finite nonnegative with trailing size 28')

        has_subfields = r.ndim >= 2 and r.shape[-2] == 9
        if not has_subfields:
            return self._forward_single(r)

        lead = r.shape[:-2]
        flat = r.reshape(-1, 9, 28)
        outputs = []
        for start in range(0, len(flat), chunk_size):
            outputs.append(self._forward_patch_chunk(flat[start:start + chunk_size]))
        return np.concatenate(outputs, axis=0).reshape(*lead, self.lattice.num_neurons)

    def _forward_single(self, r: np.ndarray) -> np.ndarray:
        cfg = self.config
        etot_raw = np.maximum(r @ self.w_tot, np.float32(0.0))
        r_norm = r / (etot_raw[..., None] + np.float32(cfg.sigma_v1))
        gate = etot_raw / (etot_raw + np.float32(cfg.contrast_c50)) if cfg.contrast_c50 > 0 else np.ones_like(etot_raw)
        raw = self._velocity_activation(r_norm, gate)
        return self._apply_opponent_and_norm(
            raw, sigma=cfg.sigma_mt, power=cfg.norm_power, opponent_weight=cfg.opponent_weight
        )

    def _forward_patch_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """chunk has shape (B, 9, 28)."""
        cfg = self.config
        # Stage 1: Local V1 contrast divisive normalization per subfield.
        sub_etot = np.maximum(chunk @ self.w_tot, np.float32(0.0))  # (B, 9)
        r_norm = chunk / (sub_etot[..., None] + np.float32(cfg.sigma_v1))
        sub_gate = (
            sub_etot / (sub_etot + np.float32(cfg.contrast_c50))
            if cfg.contrast_c50 > 0
            else np.ones_like(sub_etot)
        )

        if cfg.pooling_mode == 'rf_linear':
            r_pool = np.tensordot(r_norm, self.rf_kernel, axes=([1], [0]))  # (B, 28)
            gate_pool = sub_gate @ self.rf_kernel                          # (B,)
            raw = self._velocity_activation(r_pool, gate_pool)
            return self._apply_opponent_and_norm(
                raw, sigma=cfg.sigma_mt, power=cfg.norm_power, opponent_weight=cfg.opponent_weight
            )

        # Stage 2 ('subunit'): Nonlinear subunit velocity responses BEFORE spatial pooling.
        sub_raw = self._velocity_activation(r_norm, sub_gate)  # (B, 9, M)
        sub_pop = self._apply_opponent_and_norm(
            sub_raw,
            sigma=cfg.subunit_sigma,
            power=cfg.norm_power,
            opponent_weight=cfg.opponent_weight,
        )
        pooled = np.tensordot(sub_pop, self.rf_kernel, axes=([1], [0]))  # (B, M)
        if cfg.stage2_norm:
            return self._apply_opponent_and_norm(
                pooled, sigma=cfg.stage2_sigma, power=cfg.norm_power, opponent_weight=0.0
            )
        return pooled

    def diagnostic_population_vector(self, mt_rates: np.ndarray) -> np.ndarray:
        """Offline diagnostic ONLY: center-of-mass velocity of MT firing rates (native px/step).

        Never used inside the neural V1 -> MT -> MSTd forward pass.
        """
        pop = np.asarray(mt_rates, dtype=np.float64)
        denom = np.maximum(pop.sum(axis=-1, keepdims=True), 1e-12)
        return (pop / denom) @ self.lattice.velocities
