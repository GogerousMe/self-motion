"""Local rate-code hypothesis for 3x3 patches. No scene or absolute coordinates."""
import numpy as np
from recover_mt_4103 import solve

SPEED = 2.**np.arange(-4,2)
THETA = np.arange(8)*np.pi/4
PREF = np.stack((np.cos(THETA),np.sin(THETA)),1)
GRID = np.array([(x,y) for y in range(-1,2) for x in range(-1,2)])
DIST2 = ((GRID[:,None]-GRID)**2).sum(2)
KERNEL = np.exp(-DIST2/2)*(1-np.eye(9))
KERNEL /= KERNEL.sum(1,keepdims=True)
SEED = 4103

def encode(v):
    """Six octave speeds x eight directions plus a slow/zero channel."""
    s = np.linalg.norm(v,axis=-1,keepdims=True)
    unit = v/np.maximum(s,1e-12)
    direction = np.exp(4*((unit@PREF.T)-1))
    direction /= direction.sum(-1,keepdims=True)
    speed = np.exp(-.5*(np.log2(np.maximum(s,SPEED[0])/SPEED)/.75)**2)
    speed /= np.maximum(speed.sum(-1,keepdims=True),1e-30)
    moving = s/(s+SPEED[0])
    rates = (moving*speed)[...,None]*direction[...,None,:]
    return np.concatenate((1-moving,rates.reshape(*v.shape[:-1],-1)),-1)

def signals(j):
    if j.shape[-2:]!=(9,6) or not np.isfinite(j).all():
        raise ValueError('expected nine local tensors')
    v,q,valid = solve(j)
    rates = encode(v)
    # Aperture-limited measurements retain their tensor constraints, but have
    # less influence on the direction and speed votes.
    evidence = rates*np.where(valid,q,.05)[...,None]
    near = KERNEL@evidence
    near /= np.maximum(near.sum(-1,keepdims=True),1e-12)
    agreement = np.sqrt(rates*near).sum(-1)
    direction = rates[...,1:].reshape(*v.shape[:-1],6,8).sum(-2)
    rivals = np.roll(near[...,1:].reshape(*v.shape[:-1],6,8).sum(-2),4,axis=-1)
    inhibition = (direction*rivals).sum(-1)
    # Rectified directional opponency with a tonic floor for weak responses.
    survival = np.maximum(direction-rivals,0).sum(-1)+rates[...,0]
    return dict(rates=rates,agreement=agreement,inhibition=inhibition,survival=survival,
                sub_q=q,sub_valid=valid,velocity=v)

def readout(j,s,pool=False,opponent=False,normalize=False,anchor=None):
    a = s['agreement']
    weights = np.ones_like(a)
    if pool:
        weights *= a
    if opponent:
        weights *= s['survival']
    if anchor is not None:
        weights *= np.exp(-DIST2[anchor]/2)
    weights = weights+.05
    weights /= weights.sum(-1,keepdims=True)
    velocity,q,valid = solve((j*weights[...,None]).sum(-2))
    if normalize:
        # Local population consensus and divisive normalization across fields.
        drive = q*(a*weights).sum(-1)
        q = drive/(drive+drive.mean(-1,keepdims=True)+1e-12)
    return velocity*2/.104,q*valid,weights

def variants(j,s):
    for b in range(8):
        name = ''.join(c for i,c in enumerate('pon') if b&(1<<i)) or 'base'
        yield name,readout(j,s,b&1,b&2,b&4)
    rng = np.random.default_rng(SEED)
    for name,anchor in [('center',4),('random',rng.integers(0,9,size=j.shape[1])),
                        ('winner',(s['agreement']*s['survival']*s['sub_q']).argmax(-1))]:
        yield name,readout(j,s,anchor=anchor)
