"""Offline paired depth roles. All velocities input in original-grid px/s."""
import numpy as np
from yaw_spatial_consistency_v01 import design,fit
from yaw_axis_reliability_v01 import weights

def robust(a,b,w):
    current=w
    for _ in range(7):
        at=a.transpose(0,2,1)*current[:,None,:]
        beta=np.linalg.solve(at@a,at@b)
        current=w*np.minimum(1,.02/np.maximum(abs(b-a@beta)[:,:,0],1e-20))
    return beta

def evaluate(flow,q,xy,k,d,dt,alternate=None):
    a=design(xy,k,d,dt)
    near=d.argsort(1).argsort(1)<16
    far=~near
    b=(flow.transpose(0,2,1)*dt).reshape(-1,64,1)
    def weight(mask):
        return weights(q*mask,flow*0)
    w=weight(1)
    wn,wf=weight(near),weight(far)
    def horizontal(mult):
        h=w[:,:32]*mult
        return np.concatenate([.1*h/h.sum(1,keepdims=True),w[:,32:]],1)
    result={name:fit(a,flow,wi,dt) for name,wi in [
        ('base',w),('near',wn),('far',wf),('step',horizontal(np.where(near,.5,1.))),
        ('smooth',horizontal(np.clip(d/np.median(d,axis=1,keepdims=True),.5,2.)))]}
    if alternate is not None:
        v=flow.copy()
        v[:,:,0]=np.where(far,alternate[:,:,0],flow[:,:,0])
        result['swap_far_u']=fit(a,v,w,dt)
    # Far initialization followed by one all-field residual-weighted update.
    residual=abs(b[:,:,0]-(a@result['far'][:,:,None])[:,:,0])
    prior=w*np.minimum(1,.02/np.maximum(residual,1e-20))
    at=a.transpose(0,2,1)*prior[:,None,:]
    result['far_first']=np.linalg.solve(at@a,at@b)[:,:,0]
    for name,start,trans,rot in [('split','far',wn,wf),('reverse','near',wf,wn)]:
        yaw=result[start][:,:1,None]
        for _ in range(2):
            shift=robust(a[:,:,1:],b-a[:,:,:1]@yaw,trans)
            yaw=robust(a[:,:,:1],b-a[:,:,1:]@shift,rot)
        result[name]=np.concatenate([yaw,shift],1)[:,:,0]
    # Vertical flow has no lateral component for the horizontal camera model.
    forward=robust(a[:,32:,2:],b[:,32:],w[:,32:])
    horiz=robust(a[:,:32,:2],b[:,:32]-a[:,:32,2:]@forward,w[:,:32])
    result['vertical_first']=np.concatenate([horiz,forward],1)[:,:,0]
    return result
