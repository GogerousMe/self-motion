"""Offline horizontal translation and yaw, with optional robust depth penalty."""
import numpy as np
from neural_yaw_local_field_check_v01 import POSITIONS
from neural_yaw_texture_check_v01 import FX

X, Y = ((POSITIONS - [79.5, 23.5]) / FX).T
C = FX * .104 * np.pi / 180
DELTA = .02
STRENGTH = .1


def separate(flow, weights, factor, inverse, locked):
    """Return yaw deg/s, signed translation coefficient and mean translation magnitude in px/frame."""
    if inverse is None:
        raise ValueError("matched profile needs reference depth")
    flow, weights = np.asarray(flow, float), np.asarray(weights, float)
    if (flow.shape != (32, 2) or weights.shape != (32,) or not np.isfinite(flow).all()
            or not np.isfinite(weights).all() or np.any(weights < 0) or not weights.any()):
        raise ValueError('invalid motion support')
    factor = np.asarray(factor,float)
    if factor.shape!=(32,) or not np.isfinite(factor).all() or np.any((factor<=0)|(factor>1)):
        raise ValueError('invalid vertical precision')
    # Transform observations AND model by diag(1,sqrt(factor)) before projection.
    scale = np.sqrt(factor)
    penalty = np.zeros(32)
    rho = np.ones(32)
    if inverse is not None:
        inv = np.asarray(inverse, float)
        if inv.shape != (32, 9) or not np.isfinite(inv).all() or np.any(inv <= 0):
            raise ValueError('expected positive 32x9 inverse depths')
        rho = inv[:, 4] / inv[:, 4].mean()
        penalty.fill(STRENGTH)
        penalty *= weights * inv.min(1) / inv.max(1)


    def huber(e):
        return np.where(abs(e) <= DELTA, .5*e*e, DELTA*(abs(e)-.5*DELTA))

    def profile(angles):
        k = np.tan(np.deg2rad(angles))[:, None]
        nx, ny = k*Y, 1-k*X
        length = np.hypot(scale*nx, ny)
        # Perpendicular residual b+a*yaw. Parallel residual h+g*yaw-d*scale.
        a = scale*C*Y*(X+k)/length
        b = scale*(nx*flow[:, 0]+ny*flow[:, 1])/length
        h = (ny*flow[:, 0]-factor*nx*flow[:, 1])/length
        g = C*(ny*(1+X*X)-factor*nx*X*Y)/length
        d = length*rho
        w, v = weights, weights*penalty
        for i in range(7):
            # Eliminate the common translation scale before solving for yaw.
            dd = np.maximum((v*d*d).sum(1, keepdims=True), 1e-30)
            dh = (v*d*h).sum(1, keepdims=True)/dd
            dg = (v*d*g).sum(1, keepdims=True)/dd
            if locked:
                dh.fill(0.)
                dg.fill(0.)
            gc, hc = g-d*dg, h-d*dh
            yaw = -(w*a*b+v*gc*hc).sum(1)/np.maximum((w*a*a+v*gc*gc).sum(1), 1e-20)
            r = b+a*yaw[:, None]
            t = hc+gc*yaw[:, None]
            if i < 6:
                w = weights*np.minimum(1., DELTA/np.maximum(abs(r), 1e-20))
                v = weights*penalty*np.minimum(1., DELTA/np.maximum(abs(t), 1e-20))
        loss = (weights*(huber(r)+penalty*huber(t))).sum(1)
        j = np.argmin(loss)
        shift = float(dh[j,0]+dg[j,0]*yaw[j])
        magnitude = abs(shift)*np.mean(rho*np.hypot(nx[j],ny[j]))
        return angles[j], (float(yaw[j]),shift,float(magnitude))

    angle, rate = profile(np.linspace(-60, 60, 241))
    for half in (.5, .05):
        angle, rate = profile(np.linspace(max(-60, angle-half), min(60, angle+half), 21))
    return rate
