"""Cross MT vector and response strength independently, using paired archived AirSim samples."""
from run_dual_4104 import (ROOT,Path,np,load,dump,sha,stamp,register,write,source,candidate,
    phase_run,pred,CASES,ROWS,CASE_INDEX,estimate,route,switches,xy)
from run_mt_local_4103 import normalize,slow_support,fixed_parts,decode,integrate

BASE = ROOT/'outputs/comparisons/airsim/20261226_205010_637966__road090__dual4104__v01'
METHODS = ('energy','full','peer')

def crossed(pairs,long):
    """Keep each donor's final MSTd mass fixed, including its own speed attenuation."""
    available = np.logical_and.reduce([pairs[key][1]>0 for key in METHODS])
    if not available.any(1).all():
        raise ValueError('empty common support')
    for v in METHODS:
        flow,q = pairs[v]
        for a in METHODS:
            f,w = pairs[a]
            w = w*available
            mass = normalize(slow_support(w,f)) if long else w
            yield v,a,flow,mass

def yaw(flow,mass,k):
    parts = np.concatenate([fixed_parts(flow[i:i+64],mass[i:i+64],xy[:,4],k)
                            for i in range(0,len(flow),64)])
    return decode(integrate(parts,ROWS))

def latency(w,gt):
    event = next(e for e in switches('test',w,gt) if e['frame']==101)
    j = ROWS.index((12,101))
    ok = abs(w[j:j+event['n']])<.3
    ids = np.flatnonzero(np.convolve(ok.astype(int),np.ones(5),'valid')==5)
    return int(ids[0])*26 if len(ids) else 'miss'

def groups():
    t = np.array(ROWS)[:,1]
    masks = dict(all=t>=0,mixed=np.isin(CASE_INDEX,[7,8,9,10]),pure=np.isin(CASE_INDEX,[5,6]))
    masks.update({case:CASE_INDEX==i for i,case in enumerate(CASES)})
    for label,lo,hi in [('before',16,40),('accelerate',40,140),('cruise',140,180),
                        ('decelerate',180,280),('after',280,305)]:
        masks[label] = (CASE_INDEX==11)&(t>=lo)&(t<hi)
    return masks

def main():
    files = [source/'samples.npz',candidate/'quality.npz',phase_run/'readouts.npz',
             BASE/'decisions.npz',pred/'full.npz',candidate/'config.json']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    def read(p):
        with np.load(p) as f:
            np.testing.assert_array_equal(f['frame'],ROWS)
            return dict(f)
    d,m,ph,b = map(read,files[:4])
    k = load(files[5])['k']
    points = xy[:,4]
    for pts in [b['points'],d['centers']]:
        np.testing.assert_array_equal(pts,points)
    with np.load(files[4]) as f:
        np.testing.assert_array_equal(f['rows'],ROWS)
        depth = f['depth'][:,points[:,1],points[:,0]]
    arrays = dict(frame=d['frame'],centers=points,omega_gt=d['omega_gt'],vz_gt=d['vz_gt'])
    table,local = [],[]
    masks = groups()
    for branch,scale,e,p in [('long',.052,(m['flow'],m['q']),(ph['phase_long'],ph['phase_q'])),
                            ('short',.026,(d['short_flow'],d['short_q']),(ph['phase_short'],ph['phase_short_q']))]:
        long = branch=='long'
        target = d['omega_gt' if long else 'vz_gt']
        suffix = '_yaw' if long else '_vz'
        pairs = dict(energy=e)
        for method in METHODS[1:]:
            pairs[method] = route(e,p,b[branch+'_'+method+'_pick'])
        common = (p[1]>0)&(e[1]>0)
        def error(f):
            return np.linalg.norm(f-d[branch+'_ideal'],axis=-1)*scale
        ee,pe = error(e[0]),error(p[0])
        for v,a,f,w in crossed(pairs,long):
            tag = v+'_'+a
            if long:
                y = yaw(f,w,k)
            else:
                r = estimate(f,w,points,k,depth,.026,meters_per_unit=1.)
                if not r['valid'].all():
                    raise ValueError(tag)
                y = r['vz_m_s']
            if not np.isfinite(y).all():
                raise ValueError(tag)
            if v==a:
                same = (w>0).all(1)
                np.testing.assert_allclose(y[same],b[v+suffix][same],atol=1e-9,rtol=0)
                if not long:
                    raw = estimate(*pairs[v],points,k,depth,.026,meters_per_unit=1.)
                    np.testing.assert_allclose(raw['vz_m_s'],b[v+suffix],atol=1e-9,rtol=0)
            arrays[tag+suffix] = y
            arrays[branch+'_'+a+'_support'] = w
            stable = latency(y,target) if long else ''
            for group,mask in masks.items():
                diff = (y-target)[mask]
                zero = mask&(abs(target)<.01)
                turn = mask&(abs(target)>=.01)
                table.append(dict(branch=branch,vector=v,strength=a,group=group,n=mask.sum(),
                    mae=abs(diff).mean(),bias=diff.mean(),p95=np.percentile(abs(diff),95),
                    zero_n=zero.sum() if long else '',alarms=(abs(y[zero])>=.3).sum() if long else '',
                    turn_n=turn.sum() if long else '',hits=(y[turn]*np.sign(target[turn])>=.3).sum() if long else '',
                    stable_ms=stable if group=='switch' else ''))
            err = error(f)
            for group,mask in dict(clean=d[branch+'_valid'],edge=d['edge']&d[branch+'_visible'],
                                   small=d[branch+'_valid']&(np.linalg.norm(d[branch+'_ideal'],axis=-1)*scale<=.25)).items():
                use = mask&common
                local.append(dict(branch=branch,vector=v,strength=a,group=group,n=use.sum(),
                    epe=err[use].mean(),weighted_epe=np.average(err[use],weights=normalize(w)[use]),
                    best=(err[use]<=np.minimum(ee,pe)[use]).mean(),oracle=np.minimum(ee,pe)[use].mean()))
        print(branch,'verified',flush=True)
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__separate4105__v01')
    out.mkdir()
    write(out,'scores.csv',table)
    write(out,'local.csv',local)
    np.savez_compressed(out/'readouts.npz',**arrays)
    dump(out/'config.json',dict(k=k,backend='CPU numpy '+np.__version__,seed=None,cases=CASES,
        step_ms=[104,26],center_interval_ms=26,wait_ms=416,units='deg/s, m/s, native px/step',
        strength='long normalized post-speed mass, short q before standard IRLS',
        bins='start_stop [16,40,140,180,280,305)'))
    parents = [p.parent.name for p in files[:5]]
    files += [Path(__file__)]+[ROOT/'tools'/name for name in ('run_dual_4104.py','run_mt_local_4103.py',
        'prototypes/mt_dual_4104.py','prototypes/intervene_4103.py','prototypes/mstd_speed_4102.py',
        'prototypes/mstd_radial_4102.py','prototypes/mstd_support_4102.py','prototypes/planar_motion_v01.py',
        'prototypes/yaw_axis_reliability_v01.py','collect_continuous_v01.py','stage48_v01.py')]
    register(out,'comparison',parents,{p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/run_separate_4105.py | paired 3x3 vectors x strengths')
    print(out)

if __name__=='__main__':
    main()
