"""Frozen-V1 spatial population candidate. Research interface, not a live entry point.

Dictionary learning uses inputs only; the final ridge readout uses yaw labels.
No geometry observer, analytic fallback, GT or visibility label enters inference.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'cache/time_acceptance_python_deps'), str(ROOT/'src'), str(ROOT/'tools/prototypes')]
import numpy as np
from neural_yaw_temporal_information_probe_v01 import response_features
from neural_yaw_reliability_filter_audit_v01 import SAMPLE_XY
from mstd.constraint_direction_readout import RateConstraints

DEFAULT_CONFIG = ROOT/'configs/prototypes/neural_relative_yaw_spatial_v01.json'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_config(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def input_signature(config):
    return dict(geometry=config['geometry'], frame_interval_s=config['frame_interval_s'],
                scale_index=0, units='Hz', layout='location_patch_filter',
                sampling_positions=np.asarray(SAMPLE_XY).reshape(32, 9, 2).tolist(),
                filter_channels=28)


def population(features, config):
    """Encode response-derived local velocities; keep the fixed 4x8 position order."""
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or features.shape[1] != 1408 or not np.isfinite(features).all():
        raise ValueError('features must be finite N x 1408')
    physical = features[:, 896:].reshape(-1, 32, 16)
    rule = config['support']
    mask = ((physical[..., 0]+physical[..., 2] >= rule['minimum_spatial_fraction']) &
            (physical[..., 8] >= rule['minimum_eigen_ratio']) &
            (physical[..., 14] >= np.log1p(rule['minimum_activity'])))
    grid = mask.reshape(-1, 4, 8)
    counts = mask.sum(1)
    rows = grid.any(2).sum(1)
    columns = grid.any(1).sum(1)
    valid = ((counts >= rule['minimum_positions']) & (rows >= rule['minimum_rows']) &
             (columns >= rule['minimum_columns']))
    p = config['population']
    theta = np.arange(p['directions'])*2*np.pi/p['directions']
    speeds = np.asarray(p['speeds_px_frame'])
    centers = (speeds[:, None, None]*np.stack([np.cos(theta), np.sin(theta)], -1)).reshape(-1, 2)
    width = np.repeat(np.maximum(p['minimum_width'], p['relative_width']*speeds), p['directions'])
    velocity = physical[..., 6:8]
    distance = ((velocity[:, :, None, :]-centers[None, None, :, :])**2).sum(-1)
    moving = np.exp(-distance/(2*width**2))
    static = np.exp(-(velocity**2).sum(-1)/(2*p['static_width']**2))[..., None]
    activity = np.concatenate([moving, static], axis=-1)
    activity /= np.maximum(activity.sum(-1, keepdims=True), 1e-30)
    confidence = np.clip(2*physical[..., 8], 0, 1)/(1+np.maximum(physical[..., 9], 0))
    activity *= (confidence*mask)[..., None]
    return activity.reshape(len(features), -1), valid, dict(positions=counts, rows=rows, columns=columns)


def random_dictionary(dimensions, config):
    s = config['spatial']
    basis = np.random.default_rng(s['seed']).uniform(.1, 1., (s['units'], dimensions))
    return basis/np.linalg.norm(basis, axis=1, keepdims=True)


def encode(x, basis, config):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError('population must be finite and nonnegative')
    s = config['spatial']
    cross = x@basis.T
    gram = basis@basis.T
    h = np.full((len(x), len(basis)), .1)
    for _ in range(s['encoding_iterations']):
        h *= cross/np.maximum(h@gram+s['sparsity'], 1e-30)
    return h


def learn_dictionary(x, config):
    """Input-only NMF objective .5||X-HD||^2 + lambda*sum(H), unit-norm rows D."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError('training population must be finite, nonnegative and nonempty')
    basis = random_dictionary(x.shape[1], config)
    h = np.full((len(x), len(basis)), .1)
    s = config['spatial']
    history = []
    for iteration in range(s['learning_iterations']):
        h *= (x@basis.T)/np.maximum(h@(basis@basis.T)+s['sparsity'], 1e-30)
        basis *= (h.T@x)/np.maximum((h.T@h)@basis, 1e-30)
        norm = np.maximum(np.linalg.norm(basis, axis=1), 1e-30)
        basis /= norm[:, None]
        h *= norm[None, :]
        if iteration in (0, s['learning_iterations']-1):
            history.append(dict(iteration=iteration+1, objective=float(.5*np.sum((x-h@basis)**2)+s['sparsity']*h.sum())))
    return basis, history


def fit_readout(x, y, dev_x, dev_y, dev_groups, config):
    """Train-only standardization. Dev sequence macro MAE selects fixed ridge grid."""
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-8] = 1
    z = (x-mean)/scale
    dz = (dev_x-mean)/scale
    intercept = float(y.mean())
    target = y-intercept
    dual = x.shape[1] > len(x)
    gram = z@z.T if dual else z.T@z
    values, vectors = np.linalg.eigh(gram)
    projection = vectors.T@(target if dual else z.T@target)
    choices = []
    best = None
    for alpha in config['readout']['ridge_alphas']:
        coef = vectors@(projection/(np.maximum(values, 0)+len(x)*alpha))
        weight = z.T@coef if dual else coef
        prediction = dz@weight+intercept
        loss = float(np.mean([np.mean(abs(prediction[dev_groups == g]-dev_y[dev_groups == g])) for g in np.unique(dev_groups)]))
        choices.append(dict(alpha=alpha, dev_macro_mae=loss))
        if best is None or loss < best[0]:
            best = (loss, alpha, weight)
    return dict(mean=mean, scale=scale, weight=best[2], intercept=np.array(intercept)), dict(selected_alpha=best[1], choices=choices)


class SpatialYaw:
    def __init__(self, config, method, basis, readout, provenance=None):
        if method not in ('direct_population', 'random_spatial', 'learned_spatial'):
            raise ValueError('unknown candidate method')
        self.config = json.loads(json.dumps(config))
        self.method = method
        self.basis = np.asarray(basis, dtype=float)
        self.readout = {k: np.asarray(v, dtype=float) for k, v in readout.items()}
        self.provenance = provenance or {}
        dimensions = 32*(config['population']['directions']*len(config['population']['speeds_px_frame'])+1)
        code_dimensions = dimensions if method == 'direct_population' else config['spatial']['units']
        expected = (0, dimensions) if method == 'direct_population' else (code_dimensions, dimensions)
        if self.basis.shape != expected or np.any(self.basis < 0):
            raise ValueError('dictionary shape/sign mismatch')
        if any(self.readout[k].shape != (code_dimensions,) for k in ('mean', 'scale', 'weight')):
            raise ValueError('readout shape mismatch')
        if self.readout['intercept'].shape != () or np.any(self.readout['scale'] <= 0):
            raise ValueError('invalid readout scale/intercept')
        arrays = [self.basis, *(self.readout[k] for k in sorted(self.readout))]
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError('nonfinite model')
        self.config_sha256 = json_hash(config)
        self.model_sha256 = json_hash(dict(config=self.config_sha256, method=method,
            arrays=[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]))
        self.solver = RateConstraints()

    def predict_features(self, features):
        x, valid, quality = population(features, self.config)
        h = x if self.method == 'direct_population' else encode(x, self.basis, self.config)
        prediction = ((h-self.readout['mean'])/self.readout['scale'])@self.readout['weight']+self.readout['intercept']
        # Preserve raw diagnostic predictions separately; callers must respect validity.
        quality['reconstruction_l2'] = (np.zeros(len(x)) if self.method == 'direct_population' else np.linalg.norm(x-h@self.basis, axis=1))
        return prediction, valid, quality

    def step(self, rates, frame, frame_interval_s, signature):
        started = time.perf_counter()
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)) or frame < 0:
            raise ValueError('frame must be a nonnegative original frame index')
        if frame_interval_s != self.config['frame_interval_s'] or signature != input_signature(self.config):
            raise ValueError('input cadence/geometry/sampling signature mismatch')
        rates = np.asarray(rates)
        if rates.shape != (32, 9, 28) or not np.isfinite(rates).all() or np.any(rates < 0):
            raise ValueError('rates must be finite nonnegative 32 x 9 x 28')
        frame = int(frame)
        dt = frame_interval_s
        warm = frame >= self.config['output']['source_history_frames']-1
        feature, _unused_analytic = response_features(rates, self.solver)
        prediction, support, quality = self.predict_features(feature[None, :])
        valid = warm and bool(support[0])
        start = frame+self.config['output']['interval_start_offset']
        end = frame+self.config['output']['interval_end_offset']
        duration = (end-start)*dt
        rate = float(prediction[0]) if valid else None
        return dict(valid=valid, reason='ok' if valid else ('warmup' if not warm else 'insufficient_spatial_support'),
                    yaw_rate_deg_s=rate, yaw_delta_deg=None if rate is None else rate*duration,
                    source_start_frame=max(0, frame-8), source_end_frame=frame,
                    interval_start_frame=start if warm else None, interval_end_frame=end if warm else None,
                    interval_start_time_s=start*dt if warm else None, interval_end_time_s=end*dt if warm else None,
                    duration_s=duration, available_after_frame=frame, available_after_time_s=frame*dt,
                    model_sha256=self.model_sha256, config_sha256=self.config_sha256,
                    quality={k: float(v[0]) for k, v in quality.items()},
                    compute_latency_ms=(time.perf_counter()-started)*1000)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(folder/'weights.npz', basis=self.basis, **self.readout)
        metadata = dict(schema='mstd-neural-yaw-spatial-model-v1', method=self.method, config=self.config,
                        provenance=self.provenance, weights_sha256=digest(folder/'weights.npz'),
                        config_sha256=self.config_sha256, model_sha256=self.model_sha256)
        (folder/'model.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n', encoding='utf-8')

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        meta = json.loads((folder/'model.json').read_text(encoding='utf-8'))
        if meta['schema'] != 'mstd-neural-yaw-spatial-model-v1' or digest(folder/'weights.npz') != meta['weights_sha256']:
            raise ValueError('model schema/checksum mismatch')
        with np.load(folder/'weights.npz', allow_pickle=False) as weights:
            result = cls(meta['config'], meta['method'], weights['basis'],
                         {k: weights[k] for k in ('mean', 'scale', 'weight', 'intercept')}, meta['provenance'])
        if result.model_sha256 != meta['model_sha256'] or result.config_sha256 != meta['config_sha256']:
            raise ValueError('model/config hash mismatch')
        return result
