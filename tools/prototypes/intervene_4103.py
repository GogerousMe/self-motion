"""Offline oracle replacements. Only the long motion measurements are changed."""
from math import comb
import numpy as np
from prototypes.mstd_radial_4102 import geometry, YAW, SIGMA, decode, populations
from prototypes.mstd_speed_4102 import slow_support
from prototypes.mstd_support_4102 import integrate
from prototypes.mstd_compete_4102 import ZERO, competition, profile, pool

REGIONS = ('ul','ur','ll','lr')
AXES = ('x','y','xy')
PROBES = {'native':0, **{r+'_'+a:j << (2*i) for i,r in enumerate(REGIONS)
                         for j,a in enumerate(AXES,1)},
          'all_x':85,'all_y':170,'all_xy':255}

def labels(points,k):
    ids = (points[:,0]>k['cx_px']).astype(int)+2*(points[:,1]>k['cy_px'])
    if not np.array_equal(np.bincount(ids,minlength=4),[8]*4):
        raise ValueError('quadrants')
    return ids

def replace(flow,ideal,eligible,ids,bits):
    axes = ((bits >> (2*ids[:,None]+np.arange(2))) & 1).astype(bool)
    return np.where(eligible[:,:,None]&axes,ideal,flow)

def fixed_parts(flow,weight,points,k):
    rot,radial = geometry(points,k)
    unit = radial[ZERO]/np.linalg.norm(radial[ZERO],axis=1,keepdims=True)
    x,y = unit.T
    delta = flow[:,None]-YAW[None,:,None,None]*rot
    u,v = delta[...,0],delta[...,1]
    loss = (x*v-y*u)**2+np.minimum(x*u+y*v,0)**2
    return (np.exp(-.5*loss/SIGMA**2)*weight[:,None]).sum(-1)

def prepared(flow,ideal,q,points,k,eligible,held=False,multi=False):
    """Precompute unnormalized regional drives for none/x/y/xy replacement."""
    ids = labels(points,k)
    entries = []
    for i in range(4):
        mask = ids==i
        f = flow[:,mask]
        row = []
        for b in range(4):
            obs = replace(f,ideal[:,mask],eligible[:,mask],ids[mask],b<<(2*i))
            weight = slow_support(q[:,mask],f if held else obs)
            mass = weight.sum(1)
            if multi:
                r,tr = populations(obs,weight,points[mask],k)
                row.append((mass,r,tr))
            else:
                row.append((mass,fixed_parts(obs,weight,points[mask],k)))
        entries.append(row)
    return entries

def estimate(parts,bits,rows,multi=False):
    selected = [parts[i][(bits>>(2*i))&3] for i in range(4)]
    if not multi:
        m,drive = zip(*selected)
        return decode(integrate(sum(drive)/sum(m)[:,None],rows))
    mass,r,tr = [np.stack(x,axis=1) for x in zip(*selected)]
    mass /= mass.sum(1,keepdims=True)
    rot,x = pool(mass,r,tr,False)
    suppress = competition(mass,rot,tr,x)
    curve,_ = profile(integrate(x,rows),'select',integrate(suppress,rows))
    return decode(curve)

def attribution(loss,blocks):
    """Exact mean reduction over every order of a partition of 8 inputs."""
    n = len(blocks)
    subsets = [sum(b for i,b in enumerate(blocks) if s&(1<<i)) for s in range(1<<n)]
    result = []
    for i,b in enumerate(blocks):
        value = sum((loss[s]-loss[s+b])/(n*comb(n-1,j.bit_count()))
                    for j,s in enumerate(subsets) if not s&b)
        result.append(value)
    np.testing.assert_allclose(sum(result),loss[0]-loss[255],atol=1e-10)
    return np.stack(result)
