"""Quadrature V1 side branch. Image coordinates right/down. No pose or depth."""
import numpy as np
import cv2

WAVELENGTH = 4.2
SIGMA = 1.6
RADIUS = 5
ANGLES = np.arange(8)*np.pi/8
TIME = np.exp(-.5*((np.arange(8)-3.5)/2.)**2)
TIME /= TIME.sum()

def bank():
    """Correlation kernels for E+iO and its spatial derivatives."""
    y,x = np.mgrid[-RADIUS:RADIUS+1,-RADIUS:RADIUS+1]
    g = np.exp(-.5*(x*x+y*y)/SIGMA**2)
    g /= g.sum()
    filters = []
    for theta in ANGLES:
        a,b = (2*np.pi/WAVELENGTH)*np.array([np.cos(theta),np.sin(theta)])
        wave = np.exp(-1j*(a*x+b*y))
        kernel = g*(wave-(g*wave).sum())
        # Differentiate with respect to receptive-field center, not image offset.
        dx = (x/SIGMA**2)*kernel+1j*a*g*wave
        dy = (y/SIGMA**2)*kernel+1j*b*g*wave
        filters.append([p-g*p.sum() for p in (kernel,dx,dy)])
    return np.array(filters).reshape(24,-1).T

def response(images,coords):
    if images.ndim!=3 or coords.ndim!=3 or coords.shape[-1]!=2:
        raise ValueError('expected frames and field x sample x xy')
    x,y = coords.reshape(-1,2).T
    if (x<0).any() or (y<0).any() or (x>=images.shape[2]).any() or (y>=images.shape[1]).any():
        raise ValueError('coordinate')
    pad = np.pad(images,((0,0),(RADIUS,RADIUS),(RADIUS,RADIUS)),mode='reflect')
    width = 2*RADIUS+1
    views = np.lib.stride_tricks.sliding_window_view(pad,(width,width),axis=(1,2))
    samples = views[:,y,x].reshape(len(images)*len(x),-1).astype(float)
    return (samples@bank()).reshape(len(images),*coords.shape[:2],len(ANGLES),3)

def sample(gray,xy,step):
    if step not in (1,4) or gray.dtype!=np.uint8 or gray.shape[1:]!=(48,160):
        raise ValueError('AirSim gray or cadence')
    if step==1:
        return response(gray,xy)/255.
    blurred = np.array([cv2.GaussianBlur(im,(7,7),1.) for im in gray])
    out = np.empty((len(gray),32,9,len(ANGLES),3),complex)
    centers = xy[:,4]
    for row in range(2):
        for col in range(2):
            mask = (centers[:,0]%2==col)&(centers[:,1]%2==row)
            coords = xy[mask]-centers[mask,None]+centers[mask,None]//2
            out[:,mask] = response(blurred[:,row::2,col::2],coords)/255.
    return out

def phase(z0,z1):
    c = z1.real*z0.imag-z1.imag*z0.real
    d = z1.real*z0.real+z1.imag*z0.imag
    return np.arctan2(c,d)

def constraints(resp,step,centers):
    """Eight increments across nine frames yield per-site velocity constraints."""
    centers = np.asarray(centers)
    if min(centers)<4*step or max(centers)+4*step>=len(resp):
        raise ValueError('incomplete windows')
    z = resp[...,0]
    energy = abs(z)**2
    # Spatial phase gradient Im(conj(z) dz)/|z|^2 in radians per native pixel.
    grad = (z.conj()[...,None]*resp[...,1:]).imag/np.maximum(energy[...,None],1e-20)
    delta = phase(z[:-step],z[step:])
    a,b = np.moveaxis(.5*(grad[:-step]+grad[step:]),-1,0)
    strength = abs(z[:-step])*abs(z[step:])
    strength[strength<1e-12] = 0.
    # Amplitude-product weighting; no unwrapping, no pose mask.
    pair = np.stack([(strength*u*v).sum(-1) for u,v in
                     [(a,a),(a,b),(b,b),(a,delta),(b,delta),(delta,delta)]],-1)
    def window(x):
        return sum(w*x[centers+(i-4)*step] for i,w in enumerate(TIME))
    j = window(pair)
    trace = j[...,0]+j[...,2]+j[...,5]
    j /= np.maximum(trace[...,None],1e-20)
    power = window(strength.sum(-1))
    near_wrap = window((strength*(abs(delta)>.9*np.pi)).sum(-1))/np.maximum(power,1e-20)
    if not np.isfinite(j).all():
        raise ValueError('nonfinite constraints')
    return j,power,near_wrap
