"""Causal geometry-gated MSTd population feedback onto MT-E conductances."""
from dataclasses import asdict, dataclass, replace
from math import ceil, isfinite

import numpy as np

from .neural import finite
from .validity import geometry_checks


@dataclass(frozen=True)
class HeadingFeedbackConfig:
    enabled: bool = False
    mode: str = 'population'
    gain_per_ms: float = 0.001
    max_increment_per_ms: float = 0.01
    min_valid_ms: float = 0.0

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('heading_feedback.enabled must be boolean')
        if self.mode not in ('population', 'winner'):
            raise ValueError('unsupported heading feedback mode')
        for name in ('gain_per_ms', 'max_increment_per_ms', 'min_valid_ms'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite nonnegative numeric')
            if name != 'min_valid_ms' and value > float(np.finfo(np.float32).max):
                raise ValueError(f'{name} must fit float32 conductance arithmetic')

    def description(self):
        return asdict(self)


TICK_FIELDS = (
    'raw_valid', 'gate', 'consecutive_valid_ms', 'mt_evidence',
    'active_fraction', 'winner_index', 'winner_template_score', 'uniform_score',
    'geometry_excess', 'generated_mean', 'generated_max',
    'arrived_mean', 'arrived_max', 'conductance_mean', 'conductance_max',
)
TICK_UNITS = (
    'boolean', 'boolean', 'ms', 'dimensionless', 'fraction', 'index',
    'dimensionless', 'dimensionless', 'dimensionless',
    'effective conductance increment', 'effective conductance increment',
    'effective conductance increment', 'effective conductance increment',
    'effective conductance', 'effective conductance',
)


class HeadingFeedback:
    """All tick calculations stay on the selected array device.

    Template-direction affinities use x-right, y-down image coordinates.
    The supported population is normalized before its convex template mixture.
    Generation occurs after MSTd advances. The model owns transport delay.
    """
    def __init__(self, ops, mstd, direction_units, dt_ms, config=None):
        self.ops, self.mstd = ops, mstd
        self.config = config or HeadingFeedbackConfig()
        self.dt_ms = dt_ms
        if not isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError('positive finite feedback dt_ms required')
        if self.config.max_increment_per_ms * dt_ms > float(np.finfo(np.float32).max):
            raise ValueError('feedback increment exceeds float32 range')
        if mstd.validity_config.mode != 'geometry_support':
            raise ValueError('heading feedback requires geometry_support validity')
        if self.config.min_valid_ms / dt_ms >= 2**62:
            raise ValueError('feedback hold duration exceeds tick counter range')
        self.required_ticks = max(1, ceil(self.config.min_valid_ms / dt_ms - 1e-9))
        if ops.torch:
            affinity = ops.torch.einsum('hcyx,dc->hdyx', mstd.templates, direction_units)
            self.affinity = affinity.clamp(0, 1)
        else:
            self.affinity = np.clip(np.einsum('hcyx,dc->hdyx', mstd.templates, direction_units), 0, 1)
        self.reset()

    def reset(self):
        op = self.ops
        self.valid_ticks = (op.torch.zeros((), dtype=op.torch.int64, device=op.device)
                            if op.torch else np.asarray(0, dtype=np.int64))
        self.state = None

    def step(self, mt):
        op, mst, cfg = self.ops, self.mstd, self.config
        validity = mst.validity_config
        vectors, scores, activity = mt['vectors'], mst.scores, mst.activity
        if op.torch:
            amplitude = vectors.square().sum(dim=0).sqrt()
            norm = amplitude.sum().clamp_min(1e-12)
            uniform = vectors.sum(dim=(1, 2)).square().sum().sqrt() / norm
            fraction = (amplitude >= validity.local_evidence_threshold).float().mean()
            evidence = amplitude.mean()
            winner = activity.argmax()
            selected = scores.gather(0, winner.reshape(1)).squeeze(0)
        else:
            amplitude = np.sqrt((vectors * vectors).sum(axis=0))
            norm = np.maximum(amplitude.sum(), 1e-12)
            uniform = np.linalg.norm(vectors.sum(axis=(1, 2))) / norm
            fraction = np.asarray((amplitude >= validity.local_evidence_threshold).mean(), dtype=np.float32)
            evidence = amplitude.mean()
            winner = np.argmax(activity)
            selected = scores[winner]
        checks = geometry_checks(validity, mst.config, evidence, selected, uniform, fraction)
        raw_valid = checks['evidence'] & checks['active_fraction'] & checks['template_score'] & checks['geometry_excess']
        supported = (scores >= validity.min_template_score) & (scores - uniform >= validity.min_geometry_excess)
        weights = activity * supported
        if cfg.mode == 'winner':
            indices = (op.torch.arange(len(mst.centers), device=op.device) if op.torch else np.arange(len(mst.centers)))
            weights = weights * (indices == winner)
        if op.torch:
            self.valid_ticks = op.torch.where(raw_valid, (self.valid_ticks + 1).clamp_max(2**62), 0)
            weights = weights / weights.sum().clamp_min(1e-12)
            gate = raw_valid & (self.valid_ticks >= self.required_ticks) & (activity.sum() > 0) & cfg.enabled
            support = op.torch.einsum('h,hdyx->dyx', weights, self.affinity).clamp(0, 1)
            generated = (support * cfg.gain_per_ms).clamp_max(cfg.max_increment_per_ms) * self.dt_ms * gate
        else:
            self.valid_ticks = np.where(raw_valid, np.minimum(self.valid_ticks + 1, 2**62), 0)
            weights = weights / np.maximum(weights.sum(), 1e-12)
            gate = raw_valid & (self.valid_ticks >= self.required_ticks) & (activity.sum() > 0) & cfg.enabled
            support = np.clip(np.einsum('h,hdyx->dyx', weights, self.affinity), 0, 1)
            generated = np.minimum(support * cfg.gain_per_ms, cfg.max_increment_per_ms) * self.dt_ms * gate
        generated = op.float32(generated)
        if not finite(op, generated):
            raise FloatingPointError('nonfinite MSTd feedback')
        self.state = dict(raw_valid=raw_valid, gate=gate,
                          consecutive_valid_ms=self.valid_ticks * self.dt_ms,
                          mt_evidence=evidence, active_fraction=fraction, winner_index=winner,
                          winner_template_score=selected, uniform_score=uniform,
                          geometry_excess=selected - uniform,
                          weights=weights, support=support, generated=generated)
        return generated

    def tick_diagnostics(self, arrived, conductance):
        values = dict(self.state)
        for name, array in (('generated', values['generated']), ('arrived', arrived), ('conductance', conductance)):
            values[name + '_mean'] = array.mean()
            values[name + '_max'] = array.max()
        return self.ops.stack([self.ops.array(values[key]) for key in TICK_FIELDS])


def feedback_variants():
    """Small engineering candidates; MT/MSTd settings are held fixed by runners."""
    base = HeadingFeedbackConfig(enabled=True)
    return dict(off=replace(base, enabled=False), zero_gain=replace(base, gain_per_ms=0),
                population_g001=base, population_g005=replace(base, gain_per_ms=.005),
                population_hold100=replace(base, min_valid_ms=100),
                winner_g001=replace(base, mode='winner'))
