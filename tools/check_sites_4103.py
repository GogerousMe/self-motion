"""Post-hoc single-site sensitivity and within-UR ablations. No model fitting."""
from airsim_depth_common_v01 import ROOT,Path,np,load,sha,stamp,dump,register
from run_radial_4102 import source,CASES,ROWS,CASE_INDEX,write
from run_compete_4102 import switches
from prototypes.intervene_4103 import labels,fixed_parts,slow_support,integrate,decode,PROBES

parent = ROOT/'outputs/comparisons/airsim/20261226_175555_947176__road090__intervene4103__v01'

def main():
    files = [source/'samples.npz',parent/'yaw.npz',parent/'config.json']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(files[0]) as f:
        d = dict(f)
    with np.load(files[1]) as f:
        np.testing.assert_array_equal(f['frame'],ROWS)
        ref = f['fixed']
    np.testing.assert_array_equal(d['frame'],ROWS)
    k = load(files[2])['k']
    points = d['centers']
    ids = labels(points,k)
    ur = np.flatnonzero(ids==1)
    flow,ideal,q = (d['long_'+a] for a in ('flow','ideal','q'))
    gt = d['omega_gt']
    fast = np.isin(CASE_INDEX,[3,4])
    mixed = np.isin(CASE_INDEX,[7,8,9,10])
    old = fast & (abs(ref[0])>=.3)
    offset = d['offset']
    region1 = fast&(offset>=31)&(offset<=34)
    region2 = fast&(offset>=36)&(offset<=41)
    cases = [('native','x',[])]
    for axis in ('x','y','xy'):
        cases.extend(('single',axis,[j]) for j in range(32))
        cases.extend(('ur_except',axis,ur[ur!=j]) for j in ur)
        cases.append(('ur',axis,ur))
    rows,events = [],[]
    values = []
    for i in range(len(CASES)):
        m = CASE_INDEX==i
        def parts(f,j):
            w = slow_support(q[m,j:j+1],f)
            return w,fixed_parts(f,w,points[j:j+1],k)
        original = [parts(flow[m,j:j+1],j) for j in range(32)]
        weight,drive = map(sum,zip(*original))
        changes = {}
        for axis in ('x','y','xy'):
            for j in range(32):
                f = flow[m,j:j+1].copy()
                for a,label in enumerate('xy'):
                    if label in axis:
                        f[:,:,a] = ideal[m,j:j+1,a]
                w,z = parts(f,j)
                changes[axis,j] = (w-original[j][0],z-original[j][1])
        clip = []
        for mode,axis,sites in cases:
            mass = weight+sum(changes[axis,j][0] for j in sites)
            curve = drive+sum(changes[axis,j][1] for j in sites)
            clip.append(decode(integrate(curve/mass,d['frame'][m])))
        values.append(np.stack(clip))
    values = np.concatenate(values,axis=1)
    for n,(mode,axis,sites) in enumerate(cases):
        w = values[n]
        if mode in ('native','ur'):
            np.testing.assert_allclose(w,ref[0 if mode=='native' else PROBES['ur_'+axis]],atol=1e-7)
        j = sites[0] if mode=='single' else (np.setdiff1d(ur,sites)[0] if mode=='ur_except' else None)
        alarm = fast&(abs(w)>=.3)
        rows.append(dict(index=n,mode=mode,axis=axis,site=j,x=points[j,0] if j is not None else '',
                         y=points[j,1] if j is not None else '',alarms=alarm.sum(),
                         removed=(old&~alarm).sum(),added=(~old&alarm).sum(),
                         band1=(alarm&region1).sum(),band2=(alarm&region2).sum(),
                         fast_mae=abs(w[fast]).mean(),mixed_mae=abs(w[mixed]-gt[mixed]).mean(),
                         hits=(w[mixed]*np.sign(gt[mixed])>=.3).sum(),
                         edge_old=(d['edge'][old,j]&d['long_visible'][old,j]).sum() if j is not None else '',
                         strict_old=d['long_valid'][old,j].sum() if j is not None else ''))
        events.extend(switches(n,w,gt))
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__sites4103__v01')
    out.mkdir(parents=True)
    write(out,'sites.csv',rows)
    write(out,'switch.csv',events)
    np.savez_compressed(out/'yaw.npz',frame=d['frame'],yaw=values,gt=gt,offset=offset)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,seed=None,cases=CASES,
        step_ms=26,wait_ms=416,tau_ms=104,points=points.tolist(),units='deg/s, grid 160x48, offset m',
        scope='post-hoc oracle only, zero-based single or omitted site in UR, yaw indexed by sites.csv'))
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in ('prototypes/intervene_4103.py',
        'prototypes/mstd_radial_4102.py','prototypes/mstd_speed_4102.py','prototypes/mstd_support_4102.py',
        'run_radial_4102.py','run_compete_4102.py','stage48_v01.py','localize_4101.py','score_stage48_v01.py')])
    register(out,'comparison',[source.name,parent.name],{p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/check_sites_4103.py | single and leave-one-out within UR')
    print(out)

if __name__=='__main__':
    main()
