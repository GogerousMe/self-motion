"""Local risk diagnostics. Speed in original-grid pixels per second."""
import numpy as np
from yaw_spatial_consistency_v01 import design, fit, weights, leave_out
from yaw_axis_reliability_v01 import features


def splits(center):
    sites = np.unique(center)
    for block in np.split(np.arange(len(sites)), 3):
        rank = np.searchsorted(sites, center)
        yield (rank < block.min()-1) | (rank > block.max()+1), np.isin(rank, block)


def held_out(x, y, far, center):
    out = np.full_like(y, np.nan, dtype=float)
    for train, test in splits(center):
        mask = train[:, None] & far
        a, b = x[mask], y[mask]
        mu, sd = a.mean(0), np.maximum(a.std(0), 1e-8)
        z = (a-mu)/sd
        beta = np.linalg.solve(z.T@z + len(a)*.01*np.eye(z.shape[1]), z.T@(b-b.mean(0)))
        out[test] = (x[test]-mu)/sd@beta + b.mean(0)
    if not np.isfinite(out).all():
        raise ValueError('invalid held-out predictions')
    return out


def top4(risk, far):
    if not np.isfinite(risk).all() or not (far.sum(1)==16).all():
        raise ValueError('expected 16 far points and finite risks')
    order = np.argsort(np.where(far, -risk, np.inf), axis=1, kind='stable')
    return order.argsort(1)<4


def signals(flow, q, xy, k, d, dt, extra=None):
    u = flow[:,:,0]
    far = d.argsort(1).argsort(1)>=16
    a = design(xy,k,d,dt)
    flat = design(xy,k,np.ones_like(d),dt)
    pred = leave_out(a,flow,q,dt)[:,:,0]
    risks = dict(speed=abs(u), depth=abs(u-pred),
                 flat=abs(u-leave_out(flat,flow,q,dt)[:,:,0]))
    replacements = dict(geometry=pred)
    if extra is not None:
        alt, rates, truth, center = extra
        risks['gap'] = abs(u-alt)
        basic = np.stack([u,abs(u),q],-1)
        neural = features(rates)
        rich = np.concatenate([basic,neural],-1)
        all_x = np.concatenate([rich,np.stack([alt,risks['gap'],pred,risks['depth']],-1)],-1)
        targets = np.stack([truth,np.log1p(abs(u-truth))],-1)
        for name, x in [('basic',basic),('neural',neural),('rich',rich),('combined',all_x)]:
            result = held_out(x,targets,far,center)
            risks[name] = result[:,:,1]
            replacements[name] = result[:,:,0]
    return far, risks, replacements


def estimate_yaw(flow, q, a, dt, reduce=None, replacement=None, far=None):
    w = weights(q,np.zeros_like(flow))
    if reduce is not None:
        h = w[:,:32]
        h *= np.where(reduce,.5,1.)
        h *= .1/h.sum(1,keepdims=True)
    if replacement is not None:
        flow = flow.copy()
        flow[:,:,0] = np.where(far,replacement,flow[:,:,0])
    return fit(a,flow,w,dt)[:,0]
