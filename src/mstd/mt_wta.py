"""Offline local WTA diagnostics on saved MT direction activities."""
from dataclasses import asdict, dataclass
from math import isfinite
import numpy as np

@dataclass(frozen=True)
class MTWTAConfig:
    min_evidence: float = 0.05
    min_coherence: float = 0.2
    min_peak_fraction: float = 0.25
    min_relative_margin: float = 0.05

    def __post_init__(self):
        for name, value in asdict(self).items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f'{name} must be finite numeric between zero and one')

def local_wta_readouts(activity, directions_rad, config=None):
    """Select across D at every Y,X, with validity measured before WTA.

    Population vectors reproduce the saved rate-adapter decoding. Winner
    vectors retain the winning activity amplitude. Ambiguous maxima have no
    winning direction. This function reads arrays without updating neurons.
    """
    settings = config or MTWTAConfig()
    values = np.asarray(activity, dtype=np.float32)
    angles = np.asarray(directions_rad, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] != 8 or min(values.shape[1:]) < 1:
        raise ValueError('nonempty 8,Y,X MT activity required')
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('finite nonnegative MT activity required')
    if angles.shape != (8,) or not np.isfinite(angles).all():
        raise ValueError('eight finite directions required')
    distance = abs((angles[:, None] - angles[None, :] + np.pi) % (2 * np.pi) - np.pi)
    if np.any(distance[~np.eye(8, dtype=bool)] < 1e-06):
        raise ValueError('distinct directions required')
    units = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    population = np.einsum('dyx,dc->yxc', values, units)
    amplitude = np.linalg.norm(population, axis=-1)
    total = values.sum(axis=0)
    denominator = np.maximum(total, 1e-12)
    coherence = amplitude / denominator
    population_valid = (
        (total > 1e-12)
        & (amplitude > 1e-12)
        & (amplitude >= settings.min_evidence)
        & (coherence >= settings.min_coherence)
    )
    winner = values.argmax(axis=0)
    top = np.partition(values, -2, axis=0)[-2:]
    runner, peak = (top[0], top[1])
    unique = peak > runner
    peak_fraction = peak / denominator
    margin = (peak - runner) / denominator
    winner_valid = population_valid & unique
    gated_valid = (
        winner_valid
        & (peak_fraction >= settings.min_peak_fraction)
        & (margin >= settings.min_relative_margin)
    )
    winner_vectors = units[winner] * peak[..., None]
    winner_vectors = np.where((unique & (total > 0))[..., None], winner_vectors, 0)
    return dict(
        population_vectors=population,
        winner_vectors=winner_vectors,
        population_valid=population_valid,
        winner_valid=winner_valid,
        gated_valid=gated_valid,
        winner_index=np.where(unique & (total > 0), winner, -1),
        peak_fraction=peak_fraction,
        relative_margin=margin,
        coherence=coherence,
    )

def angular_difference_deg(a, b):
    a, b = (np.asarray(a), np.asarray(b))
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cosine = np.divide(
        (a * b).sum(axis=-1),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator > 1e-12,
    )
    return np.where(
        denominator > 1e-12,
        np.degrees(np.arccos(np.clip(cosine, -1, 1))),
        np.nan,
    )
