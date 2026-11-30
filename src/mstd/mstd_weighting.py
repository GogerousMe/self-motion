"""Opt-in NumPy bridge separating heading scoring weights from local evidence.

Equal/reference weights affect template voting only. Evidence and the active
pixel fraction always come from the original learned field after the same gate.
No weights are trained; these fields are dimensionless, not MT firing rates.
"""
import numpy as np


def heading_input(vectors, mask, mode='native', reference_vectors=None):
    v=np.asarray(vectors,dtype=np.float64)
    mask=np.asarray(mask)
    if v.ndim!=3 or v.shape[0]!=2 or not np.isfinite(v).all():
        raise ValueError('finite 2HW direction field required')
    if mask.shape!=v.shape[1:] or mask.dtype!=np.bool_:
        raise ValueError('boolean HW gate required')
    if mode not in ('native','equal','reference'):
        raise ValueError('unsupported heading weighting mode')
    norm=np.linalg.norm(v,axis=0)
    keep=mask&(norm>1e-12)
    support=v*keep[None]
    unit=np.divide(v,norm[None],out=np.zeros_like(v),where=norm[None]>1e-12)
    if mode=='native':
        field=support.copy()
    elif mode=='equal':
        field=unit*keep[None]
    else:
        ref=np.asarray(reference_vectors,dtype=np.float64)
        if ref.shape!=v.shape or not np.isfinite(ref).all():
            raise ValueError('finite reference field on the same grid required')
        field=unit*np.linalg.norm(ref,axis=0)[None]*keep[None]
    return dict(vectors=field,support_vectors=support,
                evidence=float(np.linalg.norm(support,axis=0).mean()))
