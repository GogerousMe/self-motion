"""Ground-plane translation with fixed or signal-derived local multipliers."""
import numpy as np
from yaw_joint_direction_v01 import DESIGN,DELTA


def readout(flow,quality,relative=None,learn=False):
    f,q = np.asarray(flow,float),np.asarray(quality,float)
    if (f.shape!=(32,2) or q.shape!=(32,) or not np.isfinite(f).all()
            or not np.isfinite(q).all() or np.any(q<0) or not q.any()):
        raise ValueError('invalid motion support')
    if relative is not None and learn:
        raise ValueError('signal-only estimation excludes depth input')
    rho = np.ones(32) if relative is None else np.asarray(relative,float)
    if rho.shape!=(32,) or not np.isfinite(rho).all() or (rho<=0).any():
        raise ValueError('expected 32 positive multipliers')
    rho = rho/rho.mean()
    b = f.T.ravel()
    initial = np.r_[.1*q*q,q]
    w = initial
    for iteration in range(7):
        a = DESIGN.copy()
        a[:,1:] *= np.tile(rho,2)[:,None]
        root = np.sqrt(w)
        x,_,rank,_ = np.linalg.lstsq(a*root[:,None],b*root,rcond=None)
        if rank!=3:
            raise ValueError('insufficient support')
        if iteration==6:
            break
        w = initial*np.minimum(1.,DELTA/np.maximum(abs(b-a@x),1e-20))
        if learn:
            # Hold rotation and translation direction fixed. Fit one shared
            # multiplier per (u,v) pair, with a prior towards uniform scale.
            t = DESIGN[:,1:]@x[1:]
            residual = b-DESIGN[:,0]*x[0]
            num = (w*t*residual).reshape(2,32).sum(0)
            den = (w*t*t).reshape(2,32).sum(0)
            rho = np.clip((num+DELTA**2)/(den+DELTA**2),.4,2.)
    return float(x[0]),rho
