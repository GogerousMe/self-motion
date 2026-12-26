"""Spatial normalization and causal integration before MSTd peak selection."""
import numpy as np

def balance(q, points, k):
    """Equal total support per quadrant, preserving relative local reliability."""
    q = np.asarray(q, float)
    if q.ndim != 2 or points.shape != (q.shape[1], 2) or not np.isfinite(q).all() or (q < 0).any():
        raise ValueError('support')
    labels = (points[:, 0] > k['cx_px']).astype(int) + 2*(points[:, 1] > k['cy_px'])
    out = np.empty_like(q)
    for i in range(4):
        mask = labels == i
        mass = q[:, mask].sum(1, keepdims=True)
        if (mass <= 0).any():
            raise ValueError('missing quadrant')
        out[:, mask] = q[:, mask] / (4*mass)
    return out

def integrate(activity, rows):
    """104 ms leaky rate state at 26 ms intervals. Reset on gaps and new clips."""
    out = np.array(activity, dtype=float, copy=True)
    if len(rows) != len(out) or not np.isfinite(out).all():
        raise ValueError('activity')
    decay = np.exp(-26/104)
    for t in range(1,len(rows)):
        i,j = rows[t]
        if tuple(rows[t-1]) == (i,j-1):
            out[t] = decay*out[t-1] + (1-decay)*out[t]
    return out
