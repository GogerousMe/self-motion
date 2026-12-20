"""Response-only axis error probe. Error targets are training-only."""
import numpy as np

def features(rates):
    x=np.asarray(rates,float)
    if x.shape[-2:]!=(9,28) or not np.isfinite(x).all() or (x<0).any():
        raise ValueError('expected nonnegative finite 9x28 Hz')
    total=x.sum(-1,keepdims=True)
    p=x/np.maximum(total,1e-30)
    return np.concatenate([p.mean(-2),p.std(-2),np.log1p(total.mean(-2))],axis=-1)

def train(features,errors):
    x=features.reshape(-1,features.shape[-1])
    y=np.log1p(errors.reshape(-1,2))
    mu=x.mean(0)
    std=np.maximum(x.std(0),1e-8)
    z=(x-mu)/std
    beta=np.linalg.solve(z.T@z+len(x)*.01*np.eye(z.shape[1]),z.T@(y-y.mean(0)))
    return mu,std,beta,y.mean(0)

def estimate(x,model):
    mu,std,beta,bias=model
    return (x-mu)/std@beta+bias

def weights(q,pred):
    if not np.isfinite(pred).all() or not np.isfinite(q).all() or (q<0).any() or np.any(q.sum(1)==0):
        raise ValueError('invalid support')
    penalty=np.exp(-np.clip(pred,0,np.log(10)))
    h=q**2*penalty[:,:,0]
    v=q*penalty[:,:,1]
    return np.concatenate([.1*h/h.sum(1,keepdims=True),v/v.sum(1,keepdims=True)],1)
