"""Fixed spatial templates on V1-derived local motion, no depth or temporal state."""
import numpy as np
from neural_yaw_soft_depth_v01 import X,Y,C,DELTA

# Unit yaw in deg/s; unit lateral translation in equivalent pixels/frame.
U = -C*(1+X*X)
V = -C*X*Y


def joint(flow,weight):
    f,q = np.asarray(flow,float),np.asarray(weight,float)
    if (f.shape!=(32,2) or q.shape!=(32,) or not np.isfinite(f).all() or
            not np.isfinite(q).all() or np.any(q<0) or not q.any()):
        raise ValueError('invalid local field')
    u,v = f.T
    # Horizontal translation varies with depth. Use a weaker horizontal constraint.
    h,d = .1*q*q,q
    for i in range(7):
        # Remove the fitted common shift from BOTH observation and yaw template.
        um = h@u/h.sum()
        tm = h@U/h.sum()
        centered = U-tm
        yaw = (h@(centered*(u-um))+d@(V*v))/(h@(centered**2)+d@(V**2))
        lateral = tm*yaw-um
        if i<6:
            h = .1*q*q*np.minimum(1.,DELTA/np.maximum(abs(u+lateral-U*yaw),1e-20))
            d = q*np.minimum(1.,DELTA/np.maximum(abs(v-V*yaw),1e-20))
    return float(yaw),float(lateral)
