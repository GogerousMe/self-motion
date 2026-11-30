"""Observable reliability of the CURRENT direction; never alters MT vectors."""
import numpy as np
from .direction_reliability import FEATURES,observable_fields
from .readout_pooling import SpatialReadoutPool
from .v1 import ArrayOps
from .motion_validity import sigmoid,classifier_logits

CORRECTED_FEATURES=FEATURES+['corrected_neighbor_resultant','corrected_neighbor_cos','corrected_dx_jump','corrected_dy_jump','corrected_abs_x','corrected_abs_y','corrected_linear_cos','corrected_linear_abs_cross']+['constraint_'+str(i) for i in range(32)]

def corrected_features(raw,image,gate,mt):
    legacy,linear,_=observable_fields(raw,image,gate)
    vector=np.asarray(mt['vectors'],dtype=float);h,w=vector.shape[1:]
    unit=vector/np.maximum(np.linalg.norm(vector,axis=0,keepdims=True),1e-12)
    pool=SpatialReadoutPool(ArrayOps(),w,h,2);average=pool(unit);resultant=np.linalg.norm(average,axis=0)
    agree=np.sum(average*unit,axis=0)/np.maximum(resultant,1e-12)
    dy,dx=np.gradient(unit,axis=(1,2));jumps=[np.linalg.norm(v,axis=0) for v in (dx,dy)]
    lu=np.moveaxis(linear,-1,0);lu/=np.maximum(np.linalg.norm(lu,axis=0,keepdims=True),1e-12)
    extra=np.stack([resultant,agree,*jumps,np.abs(unit[0]),np.abs(unit[1]),np.sum(lu*unit,axis=0),np.abs(lu[0]*unit[1]-lu[1]*unit[0])],axis=-1)
    constraints=np.asarray(mt['direction_constraints'],dtype=float)
    if constraints.shape!=(h,w,32):raise ValueError('corrected reliability requires current 32 constraint diagnostics')
    x=np.concatenate([legacy,extra,constraints],axis=-1)
    if x.shape[-1]!=len(CORRECTED_FEATURES) or not np.isfinite(x).all():raise ValueError('invalid corrected confidence features')
    return x

def corrected_confidence(model,x):
    if model['feature_names']!=CORRECTED_FEATURES:raise ValueError('corrected feature recipe mismatch')
    shape=x.shape[:-1];return sigmoid(classifier_logits(model['classifier'],x.reshape(-1,len(CORRECTED_FEATURES)))).reshape(shape)
