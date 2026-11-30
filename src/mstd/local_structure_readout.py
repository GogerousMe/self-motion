"""Experimental sampling adapter. No GT, image, pose or scene selector."""
import numpy as np
from .spatial_direction_readout import v1_features,OFFSETS_XY
from .spatial_relation_readout import predict


def features(raw,positions=None,sampling='native5'):
    """Five fixed locations with either native rates or existing5x5 means.

    Offsets remain center,left/right2,up/down2, with edge replication. Native
    sampling removes local averaging; it also narrows support from9x9 to5x5.
    It does not claim to retain every pixel of a full9x9 patch.
    """
    if sampling=='pooled5':return v1_features(raw,positions)
    if sampling!='native5':raise ValueError('unknown input sampling')
    raw=np.asarray(raw)
    if raw.ndim!=4 or raw.shape[:2]!=(3,28) or not np.isfinite(raw).all() or (raw<0).any():
        raise ValueError('finite nonnegative3x28xHxW V1 required')
    h,w=raw.shape[-2:]
    if positions is None:
        yy,xx=np.indices((h,w));shape=(h,w)
    else:
        pos=np.asarray(positions)
        if pos.ndim!=2 or pos.shape[1]!=2 or not np.issubdtype(pos.dtype,np.integer):raise ValueError('integerNx2 positions required')
        xx,yy=pos[:,0],pos[:,1];shape=(len(pos),)
        if ((xx<0)|(xx>=w)|(yy<0)|(yy>=h)).any():raise ValueError('outside image')
    channels=raw.reshape(84,h,w)
    slots=[np.moveaxis(channels[:,np.clip(yy+dy,0,h-1),np.clip(xx+dx,0,w-1)],0,-1) for dx,dy in OFFSETS_XY]
    return np.concatenate(slots,axis=-1).reshape(*shape,420)


def head_from_v1(model,raw,positions=None):
    return predict(model,features(raw,positions,model.get('input_sampling','pooled5')))
