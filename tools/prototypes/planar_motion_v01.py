"""Frozen yaw fit extended to forward motion. Camera forward is positive."""
import numpy as np
from yaw_spatial_consistency_v01 import design
from yaw_axis_reliability_v01 import weights


def estimate(flow, q, xy, k, depth, dt, *, meters_per_unit=None, zero_lateral=False):
    """Batched projected velocities, original-grid px/s. No pose input."""
    flow, q, depth, xy = [np.asarray(x, dtype=float) for x in (flow,q,depth,xy)]
    if (flow.shape != (len(depth),32,2) or q.shape != flow.shape[:2]
            or xy.shape != (32,2) or not np.isfinite(dt)
            or not np.isfinite(flow).all() or not np.isfinite(xy).all()):
        raise ValueError('invalid samples')
    a = design(xy,k,depth,dt)
    if zero_lateral:
        a = a[:,:,[0,2]]
    b = (flow.transpose(0,2,1)*dt).reshape(-1,64)
    w0 = weights(q,np.zeros_like(flow))
    beta = np.full((len(depth),a.shape[2]),np.nan)
    for i,(matrix,target,initial) in enumerate(zip(a,b,w0)):
        w = initial
        for _ in range(7):
            root = np.sqrt(w)
            solution,_,rank,_ = np.linalg.lstsq(matrix*root[:,None],target*root,rcond=None)
            if rank != a.shape[2]:
                break
            w = initial*np.minimum(1.,.02/np.maximum(abs(target-matrix@solution),1e-20))
        else:
            beta[i] = solution
    normalized = beta[:,-1]/dt
    out = dict(valid=np.isfinite(beta).all(1),omega_deg_s=beta[:,0],
               forward_normalized_s_inv=normalized,
               forward_units_s=normalized/(1/depth).mean(1))
    if meters_per_unit is not None:
        if not np.isscalar(meters_per_unit) or not np.isfinite(meters_per_unit) or meters_per_unit<=0:
            raise ValueError('one positive fixed depth scale required')
        out['vz_m_s'] = out['forward_units_s']*meters_per_unit
    return out
