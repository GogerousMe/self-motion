"""Rate model. No ground truth, depth or road coordinates in the inference API."""
import numpy as np
from prototypes.mstd_radial_4102 import HEAD, YAW, populations, decode, normalize
from prototypes.mstd_speed_4102 import slow_support
from prototypes.mstd_support_4102 import integrate

ZERO = len(HEAD)//2
RADIUS = 3  # +/-0.3 deg/s, same scale as existing yaw decision
DECAY = np.exp(-26/104)

def regions(flow, q, points, k):
    """Independent regional templates, ordered UL, UR, LL, LR."""
    labels = (points[:,0]>k['cx_px']).astype(int)+2*(points[:,1]>k['cy_px'])
    if not np.array_equal(np.bincount(labels,minlength=4), [8]*4):
        raise ValueError('expected four eight-site pools')
    weight = normalize(slow_support(q,flow))
    masses, rotations, activity = [], [], []
    for i in range(4):
        mask = labels==i
        mass = weight[:,mask].sum(1)
        r,tr = populations(flow[:,mask],weight[:,mask],points[mask],k)
        masses.append(mass)
        rotations.append(r)
        activity.append(tr)
    return np.stack(masses,1),np.stack(rotations,1),np.stack(activity,1)

def pool(mass, rotation, tr, spatial):
    # Squared mean of square roots = mean minus variance in root activity.
    def combine(x):
        weights = mass.reshape(mass.shape+(1,)*(x.ndim-2))
        if spatial:
            return (weights*np.sqrt(x)).sum(1)**2
        return (weights*x).sum(1)
    return combine(rotation),combine(tr)

def competition(mass, rotation, tr, global_tr):
    """Off-axis pools compete against the best yaw at central heading.
    Regional deficits inhibit a displacement. Pure rotation removes its gain.
    """
    peaks = tr.max(-1)
    deficits = np.maximum(peaks[:,:,ZERO,None]-peaks,0)
    penalty = (mass[:,:,None]*deficits).sum(1)
    center = global_tr[:,ZERO].max(-1)
    improvement = np.maximum(global_tr.max(-1)-center[:,None],0)
    fraction = np.minimum(1,rotation.max(-1)/np.maximum(center,1e-15))
    return penalty + fraction[:,None]*improvement

def profile(tr, mode, inhibition):
    if mode=='fixed':
        return tr[:,ZERO],np.full((len(tr),len(YAW)),ZERO)
    if mode=='select':
        tr = np.maximum(0,tr-inhibition[:,:,None])
        # An equal peak at a different yaw cannot justify displacing heading.
        center = tr[:,ZERO].max(1)
        tied = tr.max((1,2)) <= center+1e-14
        if tied.any():
            limit = np.nextafter(center[tied,None,None],0.)
            tr[tied,:ZERO] = np.minimum(tr[tied,:ZERO],limit)
            tr[tied,ZERO+1:] = np.minimum(tr[tied,ZERO+1:],limit)
    elif mode!='max':
        raise ValueError(mode)
    h = tr.argmax(1)
    curve = tr.max(1)
    if mode=='select':
        h[tr[:,ZERO]==curve] = ZERO
    return curve,h

def confidence(curve, regional, heading):
    """Dimensionless evidence score, not a probability. Never drops a frame."""
    t = np.arange(len(curve))
    a = curve.argmax(1)
    h = heading[t,a]
    peak = curve[t,a]
    if (peak<=0).any() or not np.isfinite(curve).all():
        raise ValueError('invalid population')
    distance = np.arange(curve.shape[1])-a[:,None]
    inside = abs(distance)<=RADIUS
    total = curve.sum(1)
    local = (curve*inside).sum(1)/total
    low = curve<peak[:,None]*.5
    left = np.where(low & (distance<0),np.arange(curve.shape[1]),-1).max(1)
    right = np.where(low & (distance>0),np.arange(curve.shape[1]),curve.shape[1]).min(1)
    width = right-left-1
    support = regional[t,:,h,:]
    best = support.argmax(2)
    votes = (abs(best-a[:,None])<=RADIUS).sum(1)
    narrow = np.minimum(1,(2*RADIUS+1)/width)
    score = (peak*local*narrow*(votes/4))**.25
    rival = np.where(~inside,curve,0).max(1)
    return dict(peak=peak,mass=total,width_bins=width,local_mass=local,votes=votes,
                confidence=score,sufficient=(votes>=3)&(score>=.5),
                gap03plus=(peak-rival)/peak,runner_gap=peak-np.partition(curve,-2,axis=1)[:,-2],
                region_yaw=YAW[best],region_support=support[t,:,a])

def smooth(x, gain):
    """Normalize accumulated drive by accumulated gain, starting at clip onset."""
    out = x.copy()
    state = gain[0]
    for j in range(1,len(gain)):
        state = DECAY*state+(1-DECAY)*gain[j]
        alpha = (1-DECAY)*gain[j]/state
        out[j] = (1-alpha)*out[j-1]+alpha*x[j]
    return out

def run_clip(flow,q,points,k,rows):
    if len(rows)!=len(flow) or any(i!=rows[0][0] or j!=rows[0][1]+n for n,(i,j) in enumerate(rows)):
        raise ValueError('one contiguous clip required')
    mass,rot,tr = regions(flow,q,points,k)
    regional = integrate(mass[:,:,None,None]*tr,rows)/integrate(mass,rows)[:,:,None,None]
    raw = dict(mass=mass,rotation=rot,regional_TR=tr)
    outputs = {}
    for spatial in (False,True):
        r,x = pool(mass,rot,tr,spatial)
        inhib = competition(mass,r,tr,x)
        raw['inhibition_'+str(int(spatial))] = inhib
        for mode in ('fixed','max','select'):
            name = mode+('_space' if spatial else '')
            pre,pre_h = profile(x,mode,inhib)
            evidence = confidence(pre,tr,pre_h)
            for use_gain in (False,True):
                # A nonzero baseline drive keeps low-confidence observations active.
                gain = 1+evidence['confidence'] if use_gain else np.ones(len(rows))
                z = smooth(x,gain)
                curve,h = profile(z,mode,smooth(inhib,gain))
                a = curve.argmax(1)
                idx = np.arange(len(flow))
                info = confidence(curve,regional,h)
                info.update(yaw=decode(curve),heading=HEAD[h[idx,a]],gain=gain,
                            input_confidence=evidence['confidence'],input_curve=pre,curve=curve,
                            heading_curve=z[idx,:,a],heading_index=h)
                outputs[name+('_conf' if use_gain else '')] = info
    return raw,outputs
