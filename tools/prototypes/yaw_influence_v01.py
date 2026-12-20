"""Offline diagnostics of the fixed seven-step estimator."""
import numpy as np
from yaw_spatial_consistency_v01 import fit, leave_out
from yaw_far_error_v01 import top4


def trace(a, flow, initial, dt):
    b = (flow.transpose(0,2,1)*dt).reshape(-1,64,1)
    w = initial
    for step in range(7):
        at = a.transpose(0,2,1)*w[:,None,:]
        beta = np.linalg.solve(at@a,at@b)
        if step == 6:
            # Linear map only at the final realized weights.
            return beta[:,:,0], w, np.linalg.solve(at@a,at)[:,0]*dt
        w = initial*np.minimum(1,.02/np.maximum(abs(b-a@beta)[:,:,0],1e-20))


def single_changes(a, flow, initial, dt, truth=None):
    def change(i, value):
        v = flow.copy()
        v[:,i,0] = value
        return fit(a,v,initial,dt)[:,0]
    sensitivity = np.empty_like(flow[:,:,0],dtype=float)
    fixed = np.empty_like(sensitivity) if truth is not None else None
    for i in range(32):
        u = flow[:,i,0]
        sensitivity[:,i] = change(i,u+.5)-change(i,u-.5)
        if truth is not None:
            fixed[:,i] = change(i,truth[:,i,0])
    return sensitivity, fixed


def select(a, flow, q, dt, far, sensitivity):
    gap = abs(flow[:,:,0]-leave_out(a,flow,q,dt)[:,:,0])
    return {name:top4(risk,far) for name,risk in
            [('gap',gap),('sensitivity',abs(sensitivity)),('joint',gap*abs(sensitivity))]}
