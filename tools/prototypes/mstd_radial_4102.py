"""Independent rate-population probe. No pose, labels or measured depth in yaw tuning."""
import numpy as np

YAW=np.linspace(-6.,6.,121)
HEAD=np.linspace(-8.,8.,33)
SIGMA=.05/.104  # px/s, on restored 160 grid

def geometry(points,k):
    f=np.array([k['fx_px'],k['fy_px']])
    xy=(points-[k['cx_px'],k['cy_px']])/f
    x,y=xy.T
    rot=-np.stack([1+x*x,x*y],-1)*f*np.pi/180
    radial=(xy[None]-np.stack([np.tan(np.deg2rad(HEAD)),np.zeros_like(HEAD)],1)[:,None])*f
    return rot,radial

def normalize(q):
    q=np.asarray(q,float)
    if not np.isfinite(q).all() or np.any(q<0) or np.any(q.sum(-1)<=0):
        raise ValueError('invalid support')
    return q/q.sum(-1,keepdims=True)

def populations(flow,q,points,k):
    rot,radial=geometry(points,k)
    unit=radial/np.maximum(np.linalg.norm(radial,axis=-1,keepdims=True),1e-9)
    if not np.isfinite(flow).all() or flow.shape!=(*q.shape,2):
        raise ValueError('flow')
    q=normalize(q)
    # Each heading pools excitation compatible with a nonnegative radial speed.
    # Tangential motion and inward motion suppress a site's response.
    d=flow[:,None]-YAW[None,:,None,None]*rot
    u,v=d[...,0],d[...,1]
    R=(np.exp(-.5*(u*u+v*v)/SIGMA**2)*q[:,None]).sum(-1)
    TR=np.empty((len(flow),len(HEAD),len(YAW)))
    for i,(x,y) in enumerate(unit.transpose(0,2,1)):
        tang=x*v-y*u
        inward=np.minimum(x*u+y*v,0.)
        loss=tang*tang+inward*inward
        deg=(x*x+y*y)<.5
        loss[...,deg]=(u*u+v*v)[...,deg]
        TR[:,i]=(np.exp(-.5*loss/SIGMA**2)*q[:,None]).sum(-1)
    return R,TR

def decode(curve):
    """Local continuous peak interpolation, no zero prior."""
    if not np.isfinite(curve).all() or np.any(np.ptp(curve,axis=1)<1e-12):
        raise ValueError('indeterminate tuning')
    i=curve.argmax(1)
    rows=np.arange(len(i))
    middle=curve[rows,i]
    left=curve[rows,np.maximum(i-1,0)]
    right=curve[rows,np.minimum(i+1,len(YAW)-1)]
    shift=.5*(right-left)/np.maximum(2*middle-left-right,1e-15)
    shift[(i==0)|(i==len(YAW)-1)]=0
    return YAW[i]+np.clip(shift,-.5,.5)*(YAW[1]-YAW[0])

def forward(flow,q,z,points,k,yaw,heading):
    """Auxiliary metric projection from short observations. No influence on yaw."""
    if not np.isfinite(z).all() or np.any(z<=0):
        raise ValueError('metric depth')
    rot,radial=geometry(points,k)
    a=radial[heading]/z[:,:,None]
    r=flow-yaw[:,None,None]*rot
    q=normalize(q)
    return (q*(a*r).sum(2)).sum(1)/np.maximum((q*(a*a).sum(2)).sum(1),1e-12)
