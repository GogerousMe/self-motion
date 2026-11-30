"""Opt-in continuous84-direction candidate. Does not change default MT or gates."""
import numpy as np
from .readout_pooling import SpatialReadoutPool
from .v1 import ArrayOps


def predict84(model,features):
    x=np.asarray(features,dtype=np.float64)
    if x.shape[-1]!=84 or not np.isfinite(x).all():raise ValueError('finite (...,84) features required')
    if model.get('kind')=='tanh84':
        scale=np.asarray(model['scale'])
        if scale.shape!=(84,) or (scale<=0).any():raise ValueError('positive84 normalization scales required')
        z=np.clip((x-model['mean'])/scale,-6,6)
        result=np.tanh(z@np.asarray(model['w1'])+model['b1'])@np.asarray(model['w2'])+model['b2']
    else:
        weights=np.asarray(model['weights'])
        if weights.shape!=(84,2):raise ValueError('84x2 linear model required')
        result=x@weights+model['bias']
    if result.shape!=(*x.shape[:-1],2) or not np.isfinite(result).all():raise ValueError('invalid direction prediction')
    return result


def head_from_v1(model,raw,radius=2):
    """Raw NumPy SFYX rates -> unnormalized YX2 evidence, not Hz or speed."""
    raw=np.asarray(raw)
    if raw.ndim!=4 or raw.shape[:2]!=(3,28) or not np.isfinite(raw).all() or (raw<0).any():
        raise ValueError('finite nonnegative3x28xHxW rates required')
    h,w=raw.shape[-2:];pooled=SpatialReadoutPool(ArrayOps(),w,h,radius)(raw)
    features=np.moveaxis(pooled.reshape(84,h,w),0,-1)
    return predict84(model,features)
