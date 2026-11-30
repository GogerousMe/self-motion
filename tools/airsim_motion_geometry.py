"""Offline pinhole/FRD static-scene geometry. Not a model inference input."""
import numpy as np
from validate_airsim_capture import rotation

def unproject(depth,k,u=None,v=None):
    if u is None:v,u=np.indices(depth.shape,dtype=float)
    return np.stack((depth,(u-k['cx_px'])/k['fx_px']*depth,(v-k['cy_px'])/k['fy_px']*depth),axis=-1)

def transform(points,pose_a,pose_b):
    ra=rotation(pose_a['orientation_xyzw']);rb=rotation(pose_b['orientation_xyzw'])
    return (points@ra.T+np.array(pose_a['position_ned_m'])-np.array(pose_b['position_ned_m']))@rb

def project(points,k):
    z=points[...,0]
    return np.stack((k['cx_px']+k['fx_px']*points[...,1]/z,k['cy_px']+k['fy_px']*points[...,2]/z),axis=-1)

def local_velocity(a,b,dt):
    ra=rotation(a['orientation_xyzw']);rb=rotation(b['orientation_xyzw']);relative=ra.T@rb
    skew=np.array([relative[2,1]-relative[1,2],relative[0,2]-relative[2,0],relative[1,0]-relative[0,1]])/2
    angle=np.arctan2(np.linalg.norm(skew),np.clip((np.trace(relative)-1)/2,-1,1))
    omega=skew*(angle/np.linalg.norm(skew) if np.linalg.norm(skew)>1e-12 else 1)/dt
    t=ra.T@(np.array(b['position_ned_m'])-np.array(a['position_ned_m']))/dt
    return t,omega

def flow_components(depth,k,translation,omega):
    p=unproject(depth,k);z=p[...,0]
    td=np.broadcast_to(-np.asarray(translation),p.shape);rd=-np.cross(np.asarray(omega),p)
    def derivative(d):return np.stack((k['fx_px']*(d[...,1]-p[...,1]/z*d[...,0])/z,k['fy_px']*(d[...,2]-p[...,2]/z*d[...,0])/z))
    trans,rot=derivative(td),derivative(rd)
    return trans,rot
