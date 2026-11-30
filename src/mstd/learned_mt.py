"""Frozen continuous direction adapter for the normal model entry.

Only raw V1 enters inference. Both directions share the original learned
motion gate and evidence amplitude. This is not an E/I spike generator.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .constraint_direction_readout import RateConstraints, combine, predict_encoded
from .learned_readout import DIRECTIONS, UNITS, eight_activity, predict as gate_direction
from .motion_validity import scores
from .spatial_direction_readout import v1_features
from .spatial_relation_readout import predict as base_predict


@dataclass(frozen=True)
class LearnedMTConfig:
    mode: str = 'constraint_residual'
    model_path: str = ''
    model_sha256: str = ''
    gate_path: str = ''
    gate_sha256: str = ''
    motion_gate_enabled: bool = True
    rescue_enabled: bool = False
    rescue_path: str = ''
    rescue_sha256: str = ''

    def __post_init__(self):
        if type(self.motion_gate_enabled) is not bool:raise ValueError('motion_gate_enabled must be boolean')
        if not self.motion_gate_enabled and self.rescue_enabled:raise ValueError('no-gate control cannot enable rescue')
        if self.mode not in ('factorized_baseline', 'constraint_residual'):
            raise ValueError('unknown learned direction mode')
        if type(self.rescue_enabled) is not bool:raise ValueError('rescue_enabled must be boolean')
        if self.rescue_enabled and not (self.rescue_path and self.rescue_sha256):raise ValueError('enabled rescue requires frozen model/path')
        for name in ('model_path', 'gate_path','rescue_path'):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f'{name} must be a path string')
        for name in ('model_sha256', 'gate_sha256','rescue_sha256'):
            value = getattr(self, name)
            if not isinstance(value, str) or (value and (len(value) != 64 or any(c not in '0123456789abcdef' for c in value))):
                raise ValueError(f'invalid {name}')


def read_frozen(path, digest):
    if not path or not digest:
        raise ValueError('learned MT requires model/gate paths and SHA256 values')
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f'frozen readout checksum mismatch: {path}')
    return json.loads(payload.decode('utf-8-sig'))


class LearnedDirectionMT:
    """NumPy direction head; returns fields on the selected V1/MSTd device."""
    def __init__(self, ops, width, height, frame_ms, config):
        self.ops, self.width, self.height = ops, width, height
        self.config = config
        self.model = read_frozen(config.model_path, config.model_sha256)
        self.gate = read_frozen(config.gate_path, config.gate_sha256)
        if self.model.get('kind') != 'constraint_residual_v1':
            raise ValueError('unsupported frozen residual artifact')
        if self.model.get('use_constraints') is not True or 'base' not in self.model:
            raise ValueError('a constraint residual and its frozen base are required')
        if self.gate['direction_readout']['radius'] != 2:
            raise ValueError('this frozen evidence adapter requires radius 2')
        if not np.allclose(self.gate['direction_readout']['directions_rad'], DIRECTIONS):
            raise ValueError('direction coordinate convention mismatch')
        # Validate the frozen gate before the first image, without a truth input.
        scores(self.gate, np.zeros((1, 28)))
        self.solver = RateConstraints() if config.mode == 'constraint_residual' else None
        self.units = ops.array(UNITS)
        self.frame_ms = frame_ms
        self.rescue=None
        if config.rescue_enabled:
            from .motion_rescue import MotionRescue
            self.rescue=MotionRescue(width,height,self.gate,config.gate_sha256,read_frozen(config.rescue_path,config.rescue_sha256))

    def reset(self):
        # The head has no temporal neural state; only V1 and MSTd do.
        if self.solver is not None:
            self.solver.fallback_fraction = 0.
        if self.rescue:self.rescue.reset()

    def step(self, raw_rates, image=None):
        raw = np.asarray(self.ops.host(raw_rates))
        if raw.shape != (3, 28, self.height, self.width):
            raise ValueError('expected SFYX V1 rates')
        features = v1_features(raw)
        if self.config.mode == 'constraint_residual':
            encoded, old = combine(raw, self.model['base'], self.solver)
            direction = predict_encoded(self.model, encoded, old)
        else:
            direction = base_predict(self.model['base'], features)
        central = features.reshape(-1, 420)[:, :84].reshape(-1, 3, 28).sum(axis=1)
        original_head = gate_direction(self.gate['direction_readout'], central)
        original_activity = eight_activity(original_head)
        original_activity /= 1 + original_activity.sum(axis=1, keepdims=True)
        keep = ((scores(self.gate, central) > self.gate['threshold']) &
                (np.linalg.norm(original_head, axis=1) > 1e-12))
        legacy_keep=keep.copy();added=prob=None
        if not self.config.motion_gate_enabled:
            # Remove the entire hard mask, without any new strength/quality cut.
            # The legacy artifact is still required for the frozen amplitude recipe.
            keep=np.ones_like(keep)
            added=~legacy_keep
            prob=scores(self.gate,central).reshape(self.height,self.width)
        if self.rescue:
            proposal,prob=self.rescue.step(raw,self.ops.host(image) if hasattr(image,'detach') else image)
            strength=np.linalg.norm(original_activity@UNITS,axis=1)
            added=(~keep)&proposal.reshape(-1)&(strength>=.02)&(np.linalg.norm(direction.reshape(-1,2),axis=1)>1e-12)
            keep=keep|added
        original = np.moveaxis(((original_activity @ UNITS) * keep[:, None]).reshape(self.height, self.width, 2), -1, 0)
        amplitude = np.linalg.norm(original, axis=0)
        unit = direction / np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-12)
        vectors = np.moveaxis(unit, -1, 0) * amplitude[None]
        # Synthesis of eight_activity is 2*v; retain the exact measured field.
        activity = np.moveaxis(eight_activity(np.moveaxis(vectors, 0, -1) / 2), -1, 0)
        result = {key: self.ops.array(value) for key, value in dict(
            direction_rates=activity, pooled_rates=activity, activity=activity,
            vectors=vectors, support_vectors=original).items()}
        result['evidence'] = float(amplitude.mean())
        if self.config.mode=='constraint_residual':
            # Passive observable diagnostics already computed by the frozen head.
            result['direction_constraints']=encoded[...,-32:]
        if self.rescue or not self.config.motion_gate_enabled:
            original_legacy=np.moveaxis(((original_activity@UNITS)*legacy_keep[:,None]).reshape(self.height,self.width,2),-1,0)
            legacy_vectors=np.moveaxis(unit,-1,0)*np.linalg.norm(original_legacy,axis=0)[None]
            result.update(legacy_vectors=self.ops.array(legacy_vectors),rescue_added=self.ops.array(added.reshape(self.height,self.width)),rescue_probability=self.ops.array(prob))
        return result

    def description(self):
        return dict(**asdict(self.config), computation_backend='numpy', computation_device='cpu',
                    output_device=self.ops.device, output_backend=self.ops.backend,
                    temporal_state='causal image history for additive rescue' if self.rescue else 'none; frame-held continuous direction evidence',
                    units='dimensionless; not Hz, spikes, pixel displacement or vehicle speed',
                    amplitude='original normalized vector norm; hard mask '+('enabled' if self.config.motion_gate_enabled else 'disabled'),
                    inference_inputs=['raw V1 rates','past/current image'] if self.rescue else ['raw V1 rates only'], truth_used=False,
                    rescue_policy='legacy OR temporal learned rescue; legacy accepted vectors preserved' if self.rescue else 'disabled',
                    calibration_geometry=self.gate['feature_signature']['geometry'],
                    calibration_frame_ms=self.gate['feature_signature']['frame_ms'],
                    input_geometry=[self.width, self.height], input_frame_ms=self.frame_ms,
                    domain_shift=([self.width, self.height] != self.gate['feature_signature']['geometry'] or
                                  self.frame_ms != self.gate['feature_signature']['frame_ms']))
