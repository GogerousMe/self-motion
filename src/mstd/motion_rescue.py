"""Additive motion rescue. No GT or direction-correctness selector at runtime."""
from collections import deque
import numpy as np
from .direction_reliability import FEATURES,observable_fields
from .motion_validity import classifier_logits,sigmoid
from .readout_pooling import SpatialReadoutPool
from .v1 import ArrayOps

RESCUE_FEATURES=FEATURES+['image_delta1','image_delta3','contrast_normalized_delta1']

def gray(image):
    image=np.asarray(image)
    if image.dtype!=np.uint8 or image.ndim not in (2,3) or (image.ndim==3 and image.shape[-1]!=3):raise ValueError('motion rescue requires original uint8 gray/RGB image')
    return image.astype(float)@np.array([.1299,.587,.114]) if image.ndim==3 else image

def temporal_maps(center,before1,before3,pool):
    c,a,b=(np.asarray(v,dtype=float)/255. for v in (center,before1,before3))
    d1=pool(np.abs(c-a));d3=pool(np.abs(c-b));mean=pool(c)
    contrast=np.sqrt(np.maximum(pool(c*c)-mean*mean,0))
    return np.stack([d1,d3,d1/np.maximum(contrast,1/255.)],axis=-1)

def rescue_decision(model,x):
    x=np.asarray(x,dtype=float)
    if model['feature_names']!=RESCUE_FEATURES or x.shape[-1]!=len(RESCUE_FEATURES) or not np.isfinite(x).all():raise ValueError('motion rescue feature mismatch')
    shape=x.shape[:-1];p=sigmoid(classifier_logits(model['classifier'],x.reshape(-1,x.shape[-1]))).reshape(shape)
    changed=(x[...,-3]>0)|(x[...,-2]>0)
    return (p>model['threshold'])&changed,p

class MotionRescue:
    def __init__(self,width,height,gate,gate_sha256,model):
        if model.get('schema')!='mstd-additive-motion-rescue-v1' or model['legacy_gate_sha256']!=gate_sha256:raise ValueError('rescue model/gate mismatch')
        if model.get('policy')!='legacy_or_temporal_rescue' or model['min_original_strength']!=.02:raise ValueError('unsupported rescue policy')
        self.width,self.height,self.gate,self.model=width,height,gate,model
        self.pool=SpatialReadoutPool(ArrayOps(),width,height,2);self.reset()

    def reset(self):self.images=deque(maxlen=8)

    def step(self,raw,image):
        if image is None:raise ValueError('motion rescue needs a companion original image for every V1 frame')
        g=gray(image)
        if g.shape!=(self.height,self.width):raise ValueError('rescue image geometry mismatch')
        self.images.append(g.copy());n=len(self.images)
        center=self.images[max(0,n-5)];before1=self.images[max(0,n-6)];before3=self.images[max(0,n-8)]
        x,_,_=observable_fields(raw,center,self.gate);extra=temporal_maps(center,before1,before3,self.pool)
        return rescue_decision(self.model,np.concatenate([x,extra],axis=-1))
