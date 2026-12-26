"""AirSim MT competition on paired, co-located rate codes. No labels or depth."""
import numpy as np
from prototypes.mt_local_4103 import encode
from prototypes.v1_phase_4103 import TIME,bank
from recover_mt_4103 import solve

POLICIES = ('q','peer','no_opponent','no_phase_guard','full')
NOISE = np.sum(abs(bank()[:,::3])**2)/(12*255**2)

def phase_guard(z,centers,step,power,wrap):
    """z is the complex quadrature response over frames, sites, subfields, orientations."""
    if z.ndim!=4 or z.shape[-1]!=8 or step not in (1,4):
        raise ValueError('phase sequence')
    centers = np.asarray(centers)
    if min(centers)<4*step or max(centers)+4*step>=len(z):
        raise ValueError('incomplete phase support')
    pairs = z[:-step]*z[step:].conj()
    resultant = sum(w*pairs[centers+(i-4)*step] for i,w in enumerate(TIME))
    total = power.sum(-1)
    coherence = np.clip(abs(resultant).sum((-2,-1))/np.maximum(total,1e-20),0,1)
    strength = power.mean(-1)/(power.mean(-1)+NOISE)
    risk = (power*wrap).sum(-1)/np.maximum(total,1e-20)
    return dict(coherence=coherence,strength=strength,risk=risk,
                guard=coherence*strength*np.clip(1-risk,0,1))

def population(j):
    """Nine subfields vote in a shared stationary + 6 speed x 8 direction space."""
    v,q,valid = solve(j)
    rates = encode(v)
    weight = q*valid
    return (rates*weight[...,None]).sum(-2)/np.maximum(weight.sum(-1,keepdims=True),1e-15)

def support(candidate,pop):
    tuning = encode(candidate)
    match = np.sqrt(tuning*pop).sum(-1)
    def directional(x):
        return x[...,1:].reshape(*x.shape[:-1],6,8).sum(-2)
    opponent = (directional(tuning)*np.roll(directional(pop),4,-1)).sum(-1)
    return match,opponent

def evidence(e,p,je,jp,guard):
    # Both hypotheses face the same pooled afferents, including opposing motion.
    votes = population(je)+population(jp)
    votes /= np.maximum(votes.sum(-1,keepdims=True),1e-15)
    em,eo = support(e,votes)
    pm,po = support(p,votes)
    return dict(**guard,em=em,eo=eo,pm=pm,po=po,
                disagreement=np.linalg.norm(e-p,axis=-1))

def compete(eq,pq,ev,policy='full'):
    if policy not in POLICIES:
        raise ValueError(policy)
    if eq.shape!=pq.shape or not all(x.shape==eq.shape and np.isfinite(x).all() for x in (eq,pq,*ev.values())):
        raise ValueError('misaligned or nonfinite evidence')
    if np.any(eq<0) or np.any(pq<0):
        raise ValueError('negative support')
    e,p = eq.copy(),pq.copy()
    if policy!='q':
        if policy=='peer':
            e,p = (eq>0).astype(float),(pq>0).astype(float)
        e = e*ev['em']
        p = p*ev['pm']
        if policy!='no_opponent':
            e = e*np.maximum(0.,1-ev['eo'])
            p = p*np.maximum(0.,1-ev['po'])
        if policy not in ('no_phase_guard','peer'):
            p = p*ev['guard']
    margin = (p-e)/np.maximum(e+p,1e-15)
    # Ties go to energy. An unavailable channel cannot veto the other.
    pick = (pq>0)&((eq==0)|(margin>0))
    return pick,margin

def route(energy,phase,pick,shared_q=False):
    """Select a whole motion vector. Preserve invalid sites as zero support."""
    e,eq = energy
    p,pq = phase
    if e.shape!=p.shape or e.shape!=(*pick.shape,2) or eq.shape!=pick.shape or pq.shape!=pick.shape:
        raise ValueError('misaligned candidates')
    if pick.dtype!=bool:
        raise ValueError('boolean selection required')
    q = np.where(pick,pq,eq)
    if shared_q:
        q = np.where((eq>0)&(q>0),eq,q)
    return np.where(pick[...,None],p,e),q

def split(long_energy,short_phase):
    """Long motion-energy yaw input, short quadrature speed input. No blending."""
    if long_energy[0].shape!=short_phase[0].shape:
        raise ValueError('unaligned dual windows')
    return long_energy,short_phase
