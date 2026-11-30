"""Analytic image stimuli. Truth stays separate from observable model features."""
import random
import numpy as np
from .selfmotion import Camera,Motion,spawn,project,render


def camera_for(width=80,height=80):
    # Wide-view domain check matches KITTI04 horizontal focal length; it also
    # changes aspect/view geometry, so is not called a pure resolution test.
    fov=90. if width==80 else float(np.degrees(2*np.arctan(width/(2*92.2794388254486))))
    return Camera(width=width,height=height,fov_x_deg=fov)


def fixed_world(camera,seed):
    rng=random.Random(seed)
    return [spawn(camera,Motion().pose(0),'cloud',rng) for _ in range(250)]


def plane_geometry(camera,scene,pose):
    y,x=np.indices((camera.height,camera.width),dtype=float)
    rx=(x-camera.cx)/camera.fx;ry=-(y-camera.cy)/camera.fx
    if scene=='plane':
        depth=np.full_like(x,30.-pose['z_m'])
        first=pose['x_m']+rx*depth;second=camera.height_m+ry*depth
    elif scene=='ground':
        depth=np.divide(-camera.height_m,ry,out=np.full_like(ry,1e6),where=ry<0)
        first=pose['x_m']+rx*depth;second=pose['z_m']+depth
    else:raise ValueError('plane or ground required')
    valid=(depth>=camera.near_m)&(depth<=camera.far_m)
    return first,second,depth,valid


def plane_image(camera,scene,pose,seed):
    first,second,depth,valid=plane_geometry(camera,scene,pose)
    # Seed-specific static world texture; analytic Gaussian footprint damping
    # suppresses high retinal frequencies rather than drawing aliased checks.
    rng=np.random.default_rng(seed);value=np.full(first.shape,127.5)
    ay,ax=np.gradient(first);by,bx=np.gradient(second)
    for _ in range(12):
        frequency=rng.uniform(.035,.55);theta=rng.uniform(0,2*np.pi)
        fa,fb=frequency*np.cos(theta),frequency*np.sin(theta);phase=rng.uniform(0,2*np.pi)
        gx,gy=2*np.pi*(fa*ax+fb*bx),2*np.pi*(fa*ay+fb*by)
        attenuation=np.exp(-.5*.4**2*(gx*gx+gy*gy))
        value+=15.*attenuation*np.sin(2*np.pi*(fa*first+fb*second)+phase)
    value=np.where(valid,value,16.)
    return np.clip(np.floor(value+.5),0,255).astype('u1')


def frame(camera,scene,motion,index,frame_ms,seed,world=None):
    pose=motion.pose(index*frame_ms/1000)
    if scene in ('plane','ground'):return plane_image(camera,scene,pose,seed)
    projected=[project(camera,p,pose) for p in world]
    return np.frombuffer(render(camera,[p for p in projected if p is not None]),dtype='u1').reshape(camera.height,camera.width)


def samples(camera,scene,motion,center,frame_ms,world=None):
    """Flow previous->center anchored at center. No predicted quantities used."""
    pose=motion.pose(center*frame_ms/1000);previous=motion.pose((center-1)*frame_ms/1000)
    w,h=camera.width,camera.height
    if scene=='cloud':
        now=[];before=[];depth=[]
        for point in world:
            a=project(camera,point,pose);b=project(camera,point,previous)
            if a is not None and b is not None:now.append(a[:2]);before.append(b[:2]);depth.append(a[2])
        xy=np.asarray(now).reshape(-1,2);flow=xy-np.asarray(before).reshape(-1,2)
        return xy,flow,np.asarray(depth)
    first,second,z,valid=plane_geometry(camera,scene,pose)
    yy,xx=np.indices(z.shape)
    worldx=first
    worldz=np.full_like(z,30.) if scene=='plane' else second
    worldy=second if scene=='plane' else np.zeros_like(z)
    zp=worldz-previous['z_m']
    up=camera.cx+camera.fx*(worldx-previous['x_m'])/zp
    vp=camera.cy-camera.fx*(worldy-camera.height_m)/zp
    valid&=(zp>=camera.near_m)&(zp<=camera.far_m)&(up>=0)&(up<w)&(vp>=0)&(vp<h)
    xy=np.column_stack((xx[valid],yy[valid]));flow=np.column_stack((xx[valid]-up[valid],yy[valid]-vp[valid]))
    return xy,flow,z[valid]


def cases(split,domain='base'):
    seeds={'train':[12001,12002],'calibration':[14001,14002],'test':[13001,13002,13003],'wide50':[13001],'wide104':[13001]}[split]
    headings=[-17,-12,-7,-3,0,3,7,12,17] if split=='test' else [-7,0,7] if split.startswith('wide') else [-15,-7,0,7,15]
    out=[]
    for seed in seeds:
        for scene in ('plane','ground','cloud'):
            for speed in (1.5,3.,6.):
                for heading in headings:
                    out.append(dict(seed=seed,scene=scene,speed_mps=speed,heading_deg=heading,static=False))
            out.append(dict(seed=seed,scene=scene,speed_mps=0.,heading_deg=None,static=True))
    for i,c in enumerate(out):c.update(index=i,name=f'c{i:04d}_{split}_{c["scene"]}',split=split)
    return out
