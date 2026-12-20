"""Batched leave-one-location-out prediction on the 4 x 8 lattice."""
import numpy as np
from yaw_axis_reliability_v01 import weights


def design(xy,k,d,dt):
    if d.ndim!=2 or d.shape[1]!=32 or not np.isfinite(d).all() or d.min()<=0 or dt<=0:
        raise ValueError('invalid depth or timing')
    fx,fy=k['fx_px'],k['fy_px']
    x,y=((xy-[k['cx_px'],k['cy_px']])/[fx,fy]).T
    r=1/d
    r/=r.mean(1,keepdims=True)
    c=dt*np.pi/180
    return np.stack([np.concatenate([-fx*c*(1+x*x)+0*r,-fy*c*x*y+0*r],1),
        np.concatenate([-fx*r,r*0],1),np.concatenate([fx*x*r,fy*y*r],1)],2)


def fit(a,flow,initial,dt):
    b=(flow.transpose(0,2,1)*dt).reshape(-1,64,1)
    w=initial
    for _ in range(7):
        at=a.transpose(0,2,1)*w[:,None,:]
        beta=np.linalg.solve(at@a,at@b)
        w=initial*np.minimum(1,.02/np.maximum(abs(b-a@beta)[:,:,0],1e-20))
    return beta[:,:,0]


def leave_out(a,flow,q,dt):
    if flow.shape!=(len(q),32,2) or not np.isfinite(flow).all():
        raise ValueError('expected finite 32 x 2 fields')
    out=np.empty_like(flow,dtype=float)
    for j in range(32):
        mask=q.copy()
        mask[:,j]=0
        w=weights(mask,np.zeros_like(flow))
        data=flow.copy()
        data[:,j]=0
        beta=fit(a,data,w,dt)
        out[:,j]=(a[:,[j,j+32]]@beta[:,:,None])[:,:,0]/dt
    return out


def evaluate(flow,q,xy,k,d,dt):
    a=design(xy,k,d,dt)
    pred=leave_out(a,flow,q,dt)
    r=abs(flow-pred)
    penalty=np.log1p(r)
    corrected=flow+.5*(1-np.maximum(.1,1/(1+r)))*(pred-flow)
    vertical=flow.copy()
    vertical[:,:,1]=corrected[:,:,1]
    base=weights(q,r*0)
    spatial=weights((q>0).astype(float),penalty)
    joint=weights(q,penalty)
    methods={'base':(flow,base),'spatial':(flow,spatial),'joint':(flow,joint),
        'correct':(corrected,base),'vertical':(vertical,base),'both':(corrected,joint)}
    yaw={name:fit(a,v,w,dt)[:,0] for name,(v,w) in methods.items()}
    return pred,joint.reshape(-1,2,32).transpose(0,2,1),yaw
