"""Fixed response-only spatial weighting and old instantaneous transition guard.

This prototype is not calibrated confidence. GT-based attribution belongs in the
offline runner, not this inference module. Shared V1 and old solvers stay intact.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'cache/time_acceptance_python_deps'), str(ROOT/'src'), str(ROOT/'tools/prototypes')]
import numpy as np
from neural_relative_yaw_spatial_v01 import input_signature, json_hash, read_config
from neural_yaw_reliability_filter_audit_v01 import weighted_solve, quality_weights
from neural_yaw_information_localization_v01 import enough
from neural_yaw_transition_guard_v01 import TransitionGuard
from mstd.constraint_direction_readout import RateConstraints
from mstd.v1_tensor_probe import EXPONENTS

CONFIG = ROOT/'configs/prototypes/neural_yaw_analytic_repair_v01.json'


def local_measurement(patch, solver):
    """Same un-clipped normal equations/mask as the frozen temporal probe."""
    patch = np.asarray(patch)
    if patch.shape != (32, 9, 28) or not np.isfinite(patch).all() or np.any(patch < 0):
        raise ValueError('finite nonnegative 32 x 9 x 28 rates required')
    t, phase = solver.recover(patch.reshape(-1, 28))
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-30)
    ids = {e: i for i, e in enumerate(EXPONENTS)}
    orders = [(2, 0, 0), (1, 1, 0), (0, 2, 0), (1, 0, 1), (0, 1, 1), (0, 0, 2)]
    a = np.stack([t[:, ids[(x+1, y, z)]] for x, y, z in orders], -1)
    b = np.stack([t[:, ids[(x, y+1, z)]] for x, y, z in orders], -1)
    d = -np.stack([t[:, ids[(x, y, z+1)]] for x, y, z in orders], -1)
    w = np.array([1, 2, 1, 2, 2, 1])
    j = np.stack([(w*a*a).sum(-1), (w*a*b).sum(-1), (w*b*b).sum(-1),
                  (w*a*d).sum(-1), (w*b*d).sum(-1), (w*d*d).sum(-1)], -1).reshape(32, 9, 6).mean(1)
    aa, ab, bb, ac, bc, cc = j.T
    trace = aa+bb
    ridge = 1e-6*np.maximum(trace, 1e-12)
    det = np.maximum((aa+ridge)*(bb+ridge)-ab*ab, 1e-30)
    u = ((bb+ridge)*ac-ab*bc)/det
    v = ((aa+ridge)*bc-ab*ac)/det
    ratio = (trace-np.sqrt(np.maximum((aa-bb)**2+4*ab*ab, 0)))/2/np.maximum(trace, 1e-30)
    residual = np.maximum(cc-2*u*ac-2*v*bc+u*u*aa+2*u*v*ab+v*v*bb, 0)
    pooled = patch.mean(1)
    mask = (trace >= 1e-6) & (ratio >= .01) & (pooled.sum(1) >= 1e-6)
    vector = pooled.reshape(-1).astype(float)
    vector /= max(float(np.linalg.norm(vector)), 1e-20)
    temporal = dict(spatial_energy=float(np.median(trace)), activity=float(np.median(patch.sum(2).mean(1))),
                    reconstruction_residual=float(np.mean(phase)))
    return np.stack([u, v], -1), mask, dict(ratio=ratio, residual=residual), temporal, vector


class AnalyticRepair:
    def __init__(self, config=None):
        self.config = read_config(CONFIG) if config is None else config
        if self.config['frame_interval_s'] != .104:
            raise ValueError('fixed existing solver requires 104ms')
        self.solver = RateConstraints()
        self.guard = TransitionGuard(self.config['guard_settings'], self.config['guard_hold_frames'])
        self.previous = None
        self.config_sha256 = json_hash(self.config)

    def step(self, patch, frame, frame_interval_s, signature):
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)) or frame < 0:
            raise ValueError('nonnegative original frame index required')
        if frame_interval_s != .104 or signature != input_signature(self.config):
            raise ValueError('cadence/geometry/sampling mismatch')
        field, mask, quality, temporal, vector = local_measurement(patch, self.solver)
        contiguous = self.previous is None or frame == self.previous[0]+1
        temporal['activity_jump'] = 0. if self.previous is None or not contiguous else float(abs(np.log(
            (temporal['activity']+1e-9)/(self.previous[1]+1e-9))))
        temporal['pattern_change'] = 0. if self.previous is None or not contiguous else float(np.clip(
            1-np.dot(vector, self.previous[2]), 0, 1))
        supported = frame >= 8 and enough(mask)
        guarded, reason = self.guard.update(temporal, supported)
        if not contiguous:
            guarded, reason = False, 'discontinuous_stream'
        base = weighted_solve(field, mask.astype(float)) if supported else None
        weighted = weighted_solve(field, mask*quality_weights(quality)) if supported else None
        values = dict(base=(base, supported), quality=(weighted, supported),
                      instant=(base, guarded), quality_instant=(weighted, guarded))
        result = {}
        for method, (rate, valid) in values.items():
            guarded_method = method in ('instant', 'quality_instant')
            result[method] = dict(valid=bool(valid), reason=('ok' if valid else reason) if guarded_method else
                ('ok' if valid else ('warmup' if frame < 8 else 'insufficient_spatial_support')),
                yaw_rate_deg_s=float(rate) if valid else None,
                yaw_delta_deg=float(rate)*.208 if valid else None,
                validity_status='transition_screened_uncalibrated' if guarded_method else 'spatial_support_only',
                trusted=None)
        self.previous = (int(frame), temporal['activity'], vector.copy())
        return dict(methods=result, source_start_frame=max(0, int(frame)-8), source_end_frame=int(frame),
            interval_start_frame=int(frame)-5 if frame >= 8 else None,
            interval_end_frame=int(frame)-3 if frame >= 8 else None,
            interval_start_time_s=(int(frame)-5)*.104 if frame >= 8 else None,
            interval_end_time_s=(int(frame)-3)*.104 if frame >= 8 else None,
            duration_s=.208, available_after_frame=int(frame), config_sha256=self.config_sha256,
            diagnostics=dict(**temporal, supported_positions=int(mask.sum()),
                median_local_ratio=float(np.median(quality['ratio'])), median_local_residual=float(np.median(quality['residual']))))
