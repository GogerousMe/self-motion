"""Observable confidence features for a frozen direction head; no motion GT input."""
import numpy as np
from .learned_readout import predict,eight_activity,UNITS
from .motion_validity import scores,classifier_logits,sigmoid
from .readout_pooling import SpatialReadoutPool
from .v1 import ArrayOps

FEATURES=['head_norm','mt_strength','motion_gate_score','log_v1_total','channel_entropy',
          'neighbor_coherence','center_neighbor_agreement','cross_scale_coherence',
          'scale_energy_entropy','local_contrast','local_gradient','local_brightness']


def observable_fields(raw,image,gate):
    raw=np.asarray(raw);h,w=raw.shape[-2:];op=ArrayOps();pool=SpatialReadoutPool(op,w,h,gate['direction_readout']['radius'])
    pooled=pool(raw);summed=pooled.sum(axis=0);x=summed.reshape(28,-1).T
    head=predict(gate['direction_readout'],x).reshape(h,w,2);head_norm=np.linalg.norm(head,axis=-1)
    activity=eight_activity(head);activity/=1+activity.sum(axis=-1,keepdims=True)
    field=activity@UNITS;strength=np.linalg.norm(field,axis=-1)
    probability=scores(gate,x).reshape(h,w);mask=(probability>gate['threshold'])&(head_norm>1e-12)
    local=pool(np.moveaxis(field,-1,0));local_norm=pool(strength)
    resultant=np.linalg.norm(local,axis=0)
    coherence=resultant/np.maximum(local_norm,1e-12)
    center_cos=np.sum(local*np.moveaxis(field,-1,0),axis=0)/np.maximum(resultant*strength,1e-12)
    weights=np.asarray(gate['direction_readout']['weights_28x2']);bias=np.asarray(gate['direction_readout']['bias_2'])
    per_scale=np.einsum('sfyx,fc->syxc',pooled,weights,optimize=True)+bias/3
    cross=np.linalg.norm(per_scale.sum(axis=0),axis=-1)/np.maximum(np.linalg.norm(per_scale,axis=-1).sum(axis=0),1e-12)
    scale_energy=pooled.sum(axis=1);total_scale=scale_energy.sum(axis=0);fraction=scale_energy/np.maximum(total_scale[None],1e-12)
    scale_entropy=-np.sum(fraction*np.log(np.maximum(fraction,1e-12)),axis=0)/np.log(3)
    profile=summed/np.maximum(summed.sum(axis=0)[None],1e-12)
    entropy=-np.sum(profile*np.log(np.maximum(profile,1e-12)),axis=0)/np.log(28)
    image=np.asarray(image,dtype=float)/255.;mean=pool(image);contrast=np.sqrt(np.maximum(pool(image*image)-mean*mean,0));gy,gx=np.gradient(image)
    gradient=pool(np.hypot(gx,gy))
    features=np.stack([head_norm,strength,probability,np.log1p(total_scale),entropy,np.clip(coherence,0,1),
        np.clip(center_cos,-1,1),np.clip(cross,0,1),scale_entropy,contrast,gradient,mean],axis=-1)
    if not np.isfinite(features).all():raise ValueError('nonfinite confidence features')
    return features,field,mask


def confidence(model,features):
    if model['feature_names']!=FEATURES:raise ValueError('feature recipe differs')
    x=np.asarray(features);shape=x.shape[:-1]
    return sigmoid(classifier_logits(model['classifier'],x.reshape(-1,len(FEATURES)))).reshape(shape)
