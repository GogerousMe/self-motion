"""Independent initial axis totals. Frozen residual weighting still applies."""
import numpy as np


def initial_weights(q,ratio=.1,shared=False):
    q=np.asarray(q,float)
    if q.shape!=(32,) or not np.isfinite(q).all() or np.any(q<0):
        raise ValueError('expected 32 finite nonnegative qualities')
    if not np.isfinite(ratio) or ratio<=0:
        raise ValueError('positive horizontal/vertical ratio required')
    if not q.any():
        return np.zeros(64)
    v=q/q.max()
    h=v if shared else v*v
    return np.r_[ratio*h/h.sum(),v/v.sum()]


def predict(flow,q,xy,k,depth,dt,ratio=.1,shared=False,legacy=False):
    """32 FRD projected image velocities in 160x48 px/s; returns deg/s or None."""
    flow,q,xy,depth=map(lambda x:np.asarray(x,float),(flow,q,xy,depth))
    if flow.shape!=(32,2) or xy.shape!=(32,2) or depth.shape!=(32,) or dt<=0 or not np.isfinite(dt):
        raise ValueError('invalid field or interval')
    if not all(np.isfinite(x).all() for x in (flow,xy,depth)) or (depth<=0).any():
        raise ValueError('invalid geometry')
    w0=initial_weights(q,ratio,shared)
    if legacy:
        w0=np.r_[.1*q*q,q]
    fx,fy=k['fx_px'],k['fy_px']
    x=(xy[:,0]-k['cx_px'])/fx
    y=(xy[:,1]-k['cy_px'])/fy
    r=1/depth
    r/=r.mean()
    c=dt*np.pi/180
    a=np.r_[np.column_stack((-fx*c*(1+x*x),-fx*r,fx*x*r)),
            np.column_stack((-fy*c*x*y,np.zeros(32),fy*y*r))]
    b=flow.T.ravel()*dt
    w=w0
    for _ in range(7):
        root=np.sqrt(w)
        beta,_,rank,_=np.linalg.lstsq(a*root[:,None],b*root,rcond=None)
        if rank!=3:
            return None
        w=w0*np.minimum(1.,.02/np.maximum(abs(b-a@beta),1e-20))
    return float(beta[0])
