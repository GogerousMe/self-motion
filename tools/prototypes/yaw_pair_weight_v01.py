"""Diagnostic paired weights for the fixed 4x8 sampling lattice."""
import numpy as np
from yaw_joint_direction_v01 import DESIGN, DELTA, X,Y

MIRROR = np.arange(32).reshape(4,8)[:,::-1].ravel()
assert np.allclose(X,-X[MIRROR]) and np.allclose(Y,Y[MIRROR])


def paired(flow,quality):
    f,q = np.asarray(flow,float),np.asarray(quality,float)
    if f.shape!=(32,2) or q.shape!=(32,) or not np.isfinite(f).all() or not np.isfinite(q).all() or (q<0).any():
        raise ValueError('invalid field')
    q = q*(q[MIRROR]>0)
    initial = np.r_[.1*q*q,q]
    w = initial
    b = f.T.ravel()
    for _ in range(7):
        # Preserve total weight within each mirror pair, also after robust updates.
        w = .5*(w+w.reshape(2,32)[:,MIRROR].ravel())
        root = np.sqrt(w)
        x,_,rank,_ = np.linalg.lstsq(DESIGN*root[:,None],b*root,rcond=None)
        if rank!=3:
            raise ValueError('insufficient support')
        w = initial*np.minimum(1.,DELTA/np.maximum(abs(b-DESIGN@x),1e-20))
    return float(x[0])
