"""Experimental continuous V1 direction decoder, independent of MT E/I.

Only V1 responses enter inference. Directions have image axes x-right/y-down.
Outputs are unnormalised two-component evidence, not Hz or pixel velocity.
"""
import numpy as np
from .readout_pooling import SpatialReadoutPool
from .v1 import ArrayOps

OFFSETS_XY=((0,0),(-2,0),(2,0),(0,-2),(0,2))
MODES=('neighborhood','replicated_center')


def encode_features(features,encoding='raw',reference_rate=None,minimum_rate=0.):
    """Separate a direction spectrum from a common positive rate gain.

    Channel-spectrum mode normalizes each slot/scale's 28 nonnegative rates
    to mean one. Empty populations stay zero; no intensity enters this head.
    Original MT evidence and motion gate must remain on their own raw branch.
    """
    x=np.asarray(features,dtype=np.float64)
    if x.shape[-1]!=420 or not np.isfinite(x).all():raise ValueError('finite (...,420) features required')
    if encoding=='raw':return x
    if encoding=='shared_patch_gain':
        if reference_rate is None or not np.isfinite(reference_rate) or reference_rate<=0:
            raise ValueError('positive finite reference rate required')
        if not np.isfinite(minimum_rate) or minimum_rate<0:raise ValueError('nonnegative finite minimum rate required')
        if (x<0).any():raise ValueError('nonnegative V1 rates required')
        # One scalar per full neighborhood, not one scalar per slot/scale:
        # preserve all relative energies and all neighborhood differences.
        rate=x.mean(axis=-1,keepdims=True);supported=(rate>0)&(rate>=minimum_rate)
        gain=np.divide(reference_rate,rate,out=np.ones_like(rate),where=supported)
        return x*gain
    if encoding!='channel_spectrum':raise ValueError('unknown feature encoding')
    if (x<0).any():raise ValueError('nonnegative V1 rates required for spectra')
    blocks=x.reshape(*x.shape[:-1],5,3,28);total=blocks.sum(axis=-1,keepdims=True)
    return np.divide(28*blocks,total,out=np.zeros_like(blocks),where=total>0).reshape(x.shape)


def v1_features(raw,positions=None,mode='neighborhood'):
    """Return (...,420): five slots, each scale-major 3x28 channels.

    Each slot is a boundary-normalized 5x5 V1 average. Adjacent slots retain
    spatial differences rather than averaging the entire neighborhood again.
    Replicated-center is the same-shape no-neighbor-information control.
    Edge extension defines inference at borders; scored regions are separate.
    """
    raw=np.asarray(raw)
    if raw.ndim!=4 or raw.shape[:2]!=(3,28) or not np.isfinite(raw).all() or (raw<0).any():
        raise ValueError('finite nonnegative 3x28xHxW V1 responses required')
    if mode not in MODES:raise ValueError('unknown feature mode')
    h,w=raw.shape[-2:]
    pooled=SpatialReadoutPool(ArrayOps(),w,h,2)(raw).reshape(84,h,w)
    if positions is None:
        yy,xx=np.indices((h,w));shape=(h,w)
    else:
        pos=np.asarray(positions)
        if pos.ndim!=2 or pos.shape[1]!=2 or not np.issubdtype(pos.dtype,np.integer):
            raise ValueError('integer Nx2 image coordinates required')
        xx,yy=pos[:,0],pos[:,1];shape=(len(pos),)
        if ((xx<0)|(xx>=w)|(yy<0)|(yy>=h)).any():raise ValueError('coordinates outside image')
    slots=[]
    for dx,dy in OFFSETS_XY:
        if mode=='replicated_center':dx=dy=0
        slots.append(np.moveaxis(pooled[:,np.clip(yy+dy,0,h-1),np.clip(xx+dx,0,w-1)],0,-1))
    return np.concatenate(slots,axis=-1).reshape(*shape,420)


def predict(model,features):
    if model.get('kind')!='tanh_spatial_v1_v1':raise ValueError('unsupported direction model')
    x=encode_features(features,model.get('feature_encoding','raw'),model.get('reference_rate'),model.get('minimum_rate',0.))
    mean=np.asarray(model['mean']);scale=np.asarray(model['scale'])
    w1=np.asarray(model['w1']);b1=np.asarray(model['b1']);w2=np.asarray(model['w2']);b2=np.asarray(model['b2'])
    if mean.shape!=(420,) or scale.shape!=(420,) or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError('invalid input normalization')
    if w1.ndim!=2 or w1.shape[0]!=420 or b1.shape!=(w1.shape[1],) or w2.shape!=(w1.shape[1],2) or b2.shape!=(2,):
        raise ValueError('invalid direction network dimensions')
    z=np.clip((x-mean)/scale,-6,6)
    out=np.tanh(z@w1+b1)@w2+b2
    if not np.isfinite(out).all():raise ValueError('nonfinite direction prediction')
    return out


def head_from_v1(model,raw,positions=None):
    if tuple(map(tuple,model.get('offsets_xy',())))!=OFFSETS_XY:raise ValueError('feature offsets mismatch')
    return predict(model,v1_features(raw,positions,model['feature_mode']))
