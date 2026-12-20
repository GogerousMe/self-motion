"""Matched horizontal-only, zero-translation and ground-plane translation comparisons."""
import numpy as np
from yaw_population_joint_v02 import U,V,X,Y,DELTA

DESIGN = np.column_stack((np.r_[U,V],np.r_[-np.ones(32),np.zeros(32)],np.r_[X,Y]))


def estimate(flow,quality,mode):
    field,q = np.asarray(flow,float),np.asarray(quality,float)
    if (field.shape!=(32,2) or q.shape!=(32,) or not np.isfinite(field).all() or
            not np.isfinite(q).all() or np.any(q<0) or not q.any()):
        raise ValueError('invalid field')
    cols = {'locked':1,'lateral':2,'open':3,'vertical':1}[mode]
    a = DESIGN[:,:cols]
    b = field.T.ravel()
    initial = np.r_[.1*q*q,q]
    if mode=='vertical':
        # Old perpendicular-only solver at strictly lateral motion.
        initial[:32] = 0
    w = initial
    for _ in range(7):
        root = np.sqrt(w)
        x,_,rank,_ = np.linalg.lstsq(a*root[:,None],b*root,rcond=None)
        if rank!=cols:
            raise ValueError('insufficient motion support')
        w = initial*np.minimum(1.,DELTA/np.maximum(abs(b-a@x),1e-20))
    return x.tolist()
