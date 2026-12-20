"""Fixed direction-selective units, spatial pooling and two supervised linear heads."""
import numpy as np
from neural_yaw_soft_depth_v01 import X,Y


def encode(flow, weight, spatial=True):
    f,w = np.asarray(flow,float),np.asarray(weight,float)
    if (f.shape!=(32,2) or w.shape!=(32,) or not np.isfinite(f).all()
            or not np.isfinite(w).all() or np.any(w<0) or not w.any()):
        raise ValueError('invalid field')
    # Odd opponent responses, including an unsaturated channel.
    u,v = np.clip(f,[-1.,-.2],[1.,.2]).T
    horizontal = np.column_stack([u,np.tanh(u/.12),np.tanh(u/.35)])
    vertical = np.column_stack([v,np.tanh(v/.01),np.tanh(v/.03)])
    out = []
    for q in ((w>0).astype(float),w):
        q = q/q.sum()
        out.extend(q@horizontal)
        out.extend(q@vertical)
        if spatial:
            # Cancel constant horizontal motion. Pool opposite vertical directions
            # at diagonally opposed quadrants with the yaw sign pattern.
            curvature = X**2
            diagonal = X*Y
            out.extend((q*(curvature-q@curvature))@horizontal)
            out.extend((q*(diagonal-q@diagonal))@vertical)
    return np.asarray(out)


def fit(x,y):
    # Origin fixed by opposition symmetry. Scale learned only from training scenes.
    scale = np.maximum(np.sqrt(np.mean(x*x,axis=0)),1e-8)
    z = x/scale
    weights = np.linalg.solve(z.T@z+.05*len(z)*np.eye(z.shape[1]),z.T@y)
    return weights/scale[:,None]


def predict(x,weights):
    return np.asarray(x)@weights
