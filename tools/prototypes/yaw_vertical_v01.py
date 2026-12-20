"""Response-only vertical consistency for the fixed horizontal motion geometry."""
import numpy as np
from neural_yaw_soft_depth_v01 import X, Y, C, DELTA


def assess(v, quality):
    """Fit v = a*y - C*x*y*yaw at the other locations. No depth input."""
    v, q = np.asarray(v, float), np.asarray(quality, float)
    if v.shape != (32,) or q.shape != (32,) or not np.isfinite([v,q]).all() or np.any((q<0)|(q>1)):
        raise ValueError('expected 32 finite vertical speeds and weights in [0,1]')
    design = np.column_stack((Y, -C*X*Y))
    others = q[None,:]*(1-np.eye(32))
    w = others
    for _ in range(6):
        gram = (design.T[None]*w[:,None])@design
        if np.any(np.linalg.det(gram)<=1e-15):
            raise ValueError('insufficient spatial support')
        inverse = np.linalg.inv(gram)
        beta = (inverse@((w*v)@design)[...,None])[...,0]
        w = others*np.minimum(1.,DELTA/np.maximum(abs(v-beta@design.T),1e-20))
    pred = (beta*design).sum(1)
    diff = abs(v-pred)
    # Approximate change of vertical-only yaw if this point is added back.
    h = (inverse@design[...,None])[...,0]
    impact = q*diff*abs(h[:,1])/(1+q*(design*h).sum(1))
    spatial = diff/DELTA
    factor = np.maximum(.2, 1/(1+spatial*(impact/.1)))
    return pred, impact, factor
