"""Experimental direction inference. No GT, scene mask, pose or RGB input."""
import numpy as np
from .spatial_direction_readout import v1_features


def factor_features(features):
    """435 gain-invariant features preserving ALL relative V1 energies.

    420 normalized channel spectra plus15 log relative slot/scale totals.
    Unlike spectrum-only, this retains the energy ratios between neighbors.
    """
    x=np.asarray(features,dtype=float)
    if x.shape[-1]!=420 or not np.isfinite(x).all() or (x<0).any():raise ValueError('finite nonnegative (...,420) rates required')
    blocks=x.reshape(*x.shape[:-1],15,28);total=blocks.sum(axis=-1,keepdims=True)
    spectrum=np.divide(28*blocks,total,out=np.zeros_like(blocks),where=total>0)
    overall=total.sum(axis=-2,keepdims=True)
    relative=np.divide(15*total,overall,out=np.zeros_like(total),where=overall>0)
    return np.concatenate([spectrum.reshape(*x.shape[:-1],420),np.log1p(relative[...,0])],axis=-1)


def predict(model,features):
    if model.get('kind')!='factorized_relation_v1':raise ValueError('unsupported direction model')
    x=factor_features(features);mean=np.asarray(model['mean']);scale=np.asarray(model['scale'])
    if mean.shape!=(435,) or scale.shape!=(435,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any():raise ValueError('invalid435 normalization')
    z=np.clip((x-mean)/scale,-6,6)
    out=np.tanh(z@np.asarray(model['w1'])+model['b1'])@np.asarray(model['w2'])+model['b2']
    if out.shape!=(*x.shape[:-1],2) or not np.isfinite(out).all():raise ValueError('invalid direction output')
    return out


def head_from_v1(model,raw):
    return predict(model,v1_features(raw))
