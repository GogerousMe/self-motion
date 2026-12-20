"""Paired axis restrictions and region stability. No motion labels."""
import numpy as np
from yaw_depth_roles_v01 import design, fit, weights


def solve(flow, q, xy, k, d, dt, axes=('both',)):
    a = design(xy, k, d, dt)
    w = weights(q, np.zeros_like(flow))
    far = d.argsort(1).argsort(1) >= 16
    wf = weights(q*far, np.zeros_like(flow))
    b = (flow.transpose(0, 2, 1)*dt).reshape(-1, 64, 1)
    result = {}
    for name in dict.fromkeys(('full', *axes)):
        wh = wf if name in ('h', 'both') else w
        wv = wf if name in ('v', 'both') else w
        prior = fit(a, flow, np.hstack((wh[:, :32], wv[:, 32:])), dt)
        residual = abs(b-a@prior[:, :, None])[:, :, 0]
        at = a.transpose(0, 2, 1)*(w*np.minimum(1, .02/np.maximum(residual, 1e-20)))[:, None, :]
        result[name+'_seed'] = prior[:, 0]
        result[name] = np.linalg.solve(at@a, at@b)[:, 0, 0]
    return result


def predict(flow, q, xy, k, d, dt):
    result = solve(flow, q, xy, k, d, dt, ('h', 'v', 'both'))
    quadrant = (xy[:, 0] >= k['cx_px']).astype(int) + 2*(xy[:, 1] >= k['cy_px'])
    if not np.all(np.bincount(quadrant, minlength=4) == 8):
        raise ValueError('expected four balanced quadrants')
    deleted = [solve(flow, q*(quadrant != i), xy, k, d, dt) for i in range(4)]
    for name in ('full_seed', 'both'):
        result[name+'_spread'] = np.max([abs(r[name]-result[name]) for r in deleted], axis=0)
    use = result['use'] = result['both_spread'] < result['full_seed_spread']
    result['adaptive'] = np.where(use, result['both'], result['full_seed'])
    return result
