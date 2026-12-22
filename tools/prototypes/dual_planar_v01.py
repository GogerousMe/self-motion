"""Offline, timestamp-keyed dual V1 windows. Inputs are assigned integer ms and metric Z."""
from dataclasses import dataclass
from time import perf_counter
import cv2
import numpy as np
from score_cadence_v1_v01 import xy, centers, sample, solver, local_measurement, quality_weights
from planar_motion_v01 import estimate

BRANCHES = {'short':26, 'long':104}
SOURCES = ('airsim','metric3d','depthpro','da3','pi3')
PAIRS = {name:(name,name) for name in SOURCES}
PAIRS['split'] = ('metric3d','depthpro')


@dataclass(frozen=True)
class Window:
    sequence: str
    center_ms: int
    dt_ms: int
    indices: tuple

    @property
    def ready_ms(self):
        return self.center_ms + 4*self.dt_ms


def windows(sequence, times_ms, center_ms):
    """One sequence per call. A missing timestamp invalidates only affected branches."""
    t=np.asarray(times_ms)
    if t.ndim!=1 or t.dtype.kind not in 'iu' or np.any(t[1:]<=t[:-1]):
        raise ValueError('timestamps must be strictly increasing integer milliseconds')
    if not isinstance(center_ms,(int,np.integer)):
        raise ValueError('center must be integer milliseconds')
    by_time={int(v):i for i,v in enumerate(t)}
    return {key:Window(sequence,int(center_ms),dt,
                       tuple(by_time.get(int(center_ms)+offset*dt,-1) for offset in range(-4,5)))
            for key,dt in BRANCHES.items()}


def measure(gray, window):
    """Preserve phase at each half-resolution sample, then restore full-grid px/s."""
    start=perf_counter()
    if -1 in window.indices:
        return None
    images=gray[list(window.indices)]
    dt=window.dt_ms/1000
    if images.shape!=(9,48,160) or images.dtype!=np.uint8:
        raise ValueError('expected uint8 grayscale frames at 160x48')
    if window.dt_ms==26:
        rates=sample(images,xy,dt,False)
        scale=1
    else:
        blurred=np.asarray([cv2.GaussianBlur(f,(7,7),1.) for f in images])
        rates=np.empty((32,9,28),dtype=np.float32)
        for row in range(2):
            for col in range(2):
                mask=(centers[:,0]%2==col)&(centers[:,1]%2==row)
                coords=xy[mask]-centers[mask,None]+centers[mask,None]//2
                rates[mask]=sample(blurred[:,row::2,col::2],coords,dt,False)
        scale=2
    flow,valid,info,*_=local_measurement(rates,solver())
    return dict(rates=rates,flow=flow*scale/dt,q=valid*quality_weights(info),
                elapsed_s=perf_counter()-start)


def solve(window, motion, depth_by_key, source, k):
    """Return both components for single-scale controls. No substitution across centers."""
    start=perf_counter()
    out=dict(sequence=window.sequence,center_ms=window.center_ms,ready_ms=window.ready_ms,
             dt_ms=window.dt_ms,source=source,valid=False,omega_deg_s=None,vz_m_s=None)
    def invalid(reason):
        return dict(out,reason=reason,elapsed_s=perf_counter()-start)
    if motion is None:
        return invalid('missing_frame')
    depth=depth_by_key.get((window.sequence,window.center_ms,source))
    if depth is None:
        return invalid('missing_depth')
    z=np.asarray(depth,float)
    if z.shape==(48,160):
        z=z[centers[:,1],centers[:,0]]
    if z.shape!=(32,) or not np.isfinite(z).all() or np.any(z<=0):
        return invalid('invalid_depth')
    if not np.any(motion['q']>0):
        return invalid('no_support')
    e=estimate(motion['flow'][None],motion['q'][None],centers,k,z[None],
               window.dt_ms/1000,meters_per_unit=1.)
    if not e['valid'][0] or not np.isfinite([e['omega_deg_s'][0],e['vz_m_s'][0]]).all():
        return invalid('invalid_fit')
    return dict(out,valid=True,reason='ok',omega_deg_s=float(e['omega_deg_s'][0]),
                vz_m_s=float(e['vz_m_s'][0]),elapsed_s=perf_counter()-start)


def join(short,long):
    if (short['sequence'],short['center_ms'])!=(long['sequence'],long['center_ms']):
        raise ValueError('different sequences or center timestamps')
    if (short['dt_ms'],long['dt_ms'])!=(26,104):
        raise ValueError('unexpected branch timing')
    valid=short['valid'] and long['valid']
    return dict(sequence=short['sequence'],center_ms=short['center_ms'],
                short_ready_ms=short['ready_ms'],long_ready_ms=long['ready_ms'],
                ready_ms=max(short['ready_ms'],long['ready_ms']),
                vz_source=short['source'],omega_source=long['source'],
                vz_valid=short['valid'],omega_valid=long['valid'],valid=valid,
                vz_reason=short['reason'],omega_reason=long['reason'],
                vz_m_s=short['vz_m_s'] if valid else None,
                omega_deg_s=long['omega_deg_s'] if valid else None)


def predict(sequence,gray,times_ms,center_ms,depth_by_key,k,sources=SOURCES):
    if len(gray)!=len(times_ms):
        raise ValueError('frame count mismatch')
    branches={}
    measurements={}
    for label,w in windows(sequence,times_ms,center_ms).items():
        m=measure(gray,w)
        measurements[label]=m
        branches[label]={source:solve(w,m,depth_by_key,source,k) for source in sources}
    paired={name:join(branches['short'][s],branches['long'][l])
            for name,(s,l) in PAIRS.items() if s in sources and l in sources}
    return measurements,branches,paired
