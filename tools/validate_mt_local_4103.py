"""Predefined sensitivity checks for the winning subfield, not a seed search."""
from airsim_depth_common_v01 import ROOT,Path,np,csv,sha,load,stamp,dump,register
from run_mt_local_4103 import inputs,parent,source,reference,CASES,ROWS,CASE_INDEX,stats,write,fixed,select,switches
from prototypes.mt_local_4103 import signals,readout,SEED

study = ROOT/'outputs/comparisons/airsim/20261226_195554_358851__road090__mtlocal4103__v01'

def main():
    files = [inputs/'fields.npz',source/'samples.npz',parent/'centers.csv',study/'config.json',
             study/'centers.csv',study/'mt.npz']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(files[0]) as f:
        np.testing.assert_array_equal(f['frame'],ROWS)
        j = f['moments']
    with np.load(files[1]) as f:
        d = dict(f)
    np.testing.assert_array_equal(d['frame'],ROWS)
    with files[2].open() as f:
        ref = list(csv.DictReader(f))
    with files[4].open() as f:
        comparisons = {}
        for r in csv.DictReader(f):
            comparisons.setdefault(r['model'],[]).append(r)
    for rows in [ref,*comparisons.values()]:
        if [(r['sequence'],int(r['frame'])) for r in rows]!=[(CASES[i],j) for i,j in ROWS]:
            raise ValueError('order')
    v,w0,ws = [np.array([float(r[c]) for r in ref]) for c in ('vz','fixed_native','select_native')]
    ht = np.array([float(r['heading_gt']) for r in comparisons['select_base']])
    points = d['centers']
    gt = d['omega_gt']
    k = load(files[3])['k']
    fast = np.isin(CASE_INDEX,[3,4])
    groups = dict(all=CASE_INDEX>=0,fast=fast,straight=np.isin(CASE_INDEX,[1,2,3,4]),
                  pure=np.isin(CASE_INDEX,[5,6]),mixed=np.isin(CASE_INDEX,[7,8,9,10]))
    groups.update({name:CASE_INDEX==i for i,name in enumerate(CASES)})
    for lo,hi in ((31,34),(36,41)):
        groups[f'fast_{lo}_{hi}'] = fast&(d['offset']>=lo)&(d['offset']<=hi)
    table,gains,events = [],[],[]
    arrays = dict(frame=d['frame'],gt=gt)
    def score(name,w,h=None):
        if not np.isfinite(w).all():
            raise ValueError(name)
        arrays[name+'_yaw'] = w
        if h is not None:
            arrays[name+'_heading'] = h
        prev = w0 if h is None else ws
        for g,m in groups.items():
            r = stats(name,g,m,v,w,d['vz_gt'],gt,None)
            old = m&(abs(gt)<.01)&(abs(prev)>=.3)
            alarm = m&(abs(gt)<.01)&(abs(w)>=.3)
            valid = m&np.isfinite(ht)
            r.update(hits=int((m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)).sum()),
                     removed=int((old&~alarm).sum()),added=int((~old&alarm).sum()),
                     head_mae=abs(h[valid]-ht[valid]).mean() if h is not None and valid.any() else '')
            table.append(r)
        for speed,i in [(0,5),(10,7),(30,9)]:
            l,r = [w[CASE_INDEX==j].mean() for j in (i,i+1)]
            gains.append(dict(model=name,kmh=speed,left=l,right=r,gain=(r-l)/2))
        events.extend(switches(name,w,gt))

    s = signals(j)
    with np.load(files[5]) as f:
        for key,a in s.items():
            np.testing.assert_array_equal(a.astype('f4'),f[key])
    conditions = {}
    for b in range(1,8):
        drive = np.ones_like(s['sub_q'])
        name = ''
        for i,(c,key) in enumerate(zip('poq',('agreement','survival','sub_q'))):
            if b&(1<<i):
                drive *= s[key]
                name += c
        conditions[name] = drive.argmax(-1)
    for seed in range(SEED,SEED+20):
        conditions['seed'+str(seed)] = np.random.default_rng(seed).integers(0,9,size=32)
    for name,a in conditions.items():
        arrays[name+'_indices'] = a.astype('i1')
        flow,q,_ = readout(j,s,anchor=a)
        w,_ = fixed(flow,q,points,k)
        score(name,w)
        if name in ('poq','seed'+str(SEED)):
            key = 'fixed_winner' if name=='poq' else 'fixed_random'
            np.testing.assert_array_equal(w,[float(r['yaw']) for r in comparisons[key]])
        if name=='poq':
            best = (flow,q)
    for name,mask in [('only4',np.arange(32)==4),('except4',np.arange(32)!=4)]:
        flow = np.where(mask[None,:,None],best[0],d['long_flow'])
        q = np.where(mask,best[1],d['long_q'])
        score(name,fixed(flow,q,points,k)[0])
    print('fixed verified',flush=True)
    score('select_poq',*select(*best,points,k))
    out = ROOT/'experiments/validation'/(stamp()+'__road090__mtlocal4103__v01')
    out.mkdir(parents=True)
    for name,data in [('summary',table),('switch',events),('gains',gains)]:
        write(out,name+'.csv',data)
    np.savez_compressed(out/'checks.npz',**arrays)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,cases=CASES,
         step_ms=26,wait_ms=416,tau_ms=104,seed_range_inclusive=[SEED,SEED+19],units='yaw deg/s, heading deg',
         scope='p agreement o survival q subfield quality; site 4 mixed readouts are diagnostics only'))
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in ('run_mt_local_4103.py','prototypes/mt_local_4103.py',
        'recover_mt_4103.py','prototypes/intervene_4103.py','prototypes/mstd_compete_4102.py',
        'prototypes/mstd_radial_4102.py','prototypes/mstd_speed_4102.py','prototypes/mstd_support_4102.py',
        'run_compete_4102.py','score_stage48_v01.py','stage48_v01.py','localize_4101.py')])
    register(out,'validation',[study.name,inputs.name,source.name,parent.name],
             {p.relative_to(ROOT).as_posix():sha(p) for p in files},'python -B tools/validate_mt_local_4103.py')
    print(out)

if __name__=='__main__':
    main()
