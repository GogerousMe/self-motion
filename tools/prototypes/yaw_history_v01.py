"""Five causal V1-derived motion fields. All example labels are training-only."""
import numpy as np
from yaw_separation_v01 import X,C


def features(fields):
    f = np.asarray(fields,float)
    if f.shape!=(5,32,2) or not np.isfinite(f).all():
        raise ValueError('five finite local fields required')
    proxy = -f[:,:,0]/(C*(1+X*X))
    return np.r_[np.median(proxy,axis=1),np.median(np.diff(proxy,axis=0),axis=1)]


class History:
    def __init__(self,x,labels,errors):
        self.x = np.concatenate([x,-np.asarray(x)])
        self.labels = np.tile(labels,2)
        self.errors = np.r_[errors,-np.asarray(errors)]

    def predict(self,x):
        distance = np.linalg.norm(self.x-x,axis=1)
        ids = np.argsort(distance,kind='stable')[:3]
        labels = self.labels[ids]
        for label in ('start','stop','reverse'):
            keep = ids[labels==label]
            if len(keep)>=2 and distance[keep[-1]]<=.8:
                return label,float(np.clip(self.errors[keep].mean(),-.6,.6))
        return 'steady',0.
