"""A slow-speed afferent pool for the independent MSTd diagnostic."""
import numpy as np

def slow_support(q, flow):
    if flow.shape != (*q.shape,2) or not np.isfinite(flow).all():
        raise ValueError('local velocity')
    # Restore native 80x24 displacement; half response at half a pixel/step.
    displacement = flow * (.104/2)
    return q / (1 + (displacement**2).sum(-1)/.5**2)

def bilateral(q, points, cx):
    mirror = points.astype(float).copy()
    mirror[:,0] = 2*cx-mirror[:,0]
    matches = (mirror[:,None]==points[None,:]).all(-1)
    if not (matches.sum(1)==1).all() or q.shape[1]!=len(points) or (q<0).any():
        raise ValueError('mirror support')
    return np.sqrt(q*q[:,matches.argmax(1)])
