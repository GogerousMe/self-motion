"""Re-score existing systems with 4.10.5 thresholds and per-road common coverage."""
import sys,csv,itertools
from check_transfer_4106 import BASE,LK
from transfer_4106 import (ROOT,Path,sha,stamp,dump,register,write,verify,np,groups,ROWS,CASES,
    CASE_INDEX,DEPTH,old_depth,NEW,load,DATA)

def collect(folder,angle,g,t,hashes):
    art = verify(folder,hashes)
    model = load(folder/'config.json')['model']
    data = NEW if angle==180 else ROOT/'exports'/DATA
    depth = DEPTH if angle==180 else old_depth
    for p,n in [(data,'capture.zip'),(data,'results.zip'),(depth,'full.npz')]:
        if model=='mapanything' and n=='full.npz':
            continue
        if art['input_sha256'][(p/n).relative_to(ROOT).as_posix()]!=load(p/'checksums.json')[n]:
            raise ValueError(folder)
    with (folder/'continuous.csv').open() as f:
        rows = list(csv.DictReader(f))
    if [(r['sequence'],int(r['frame']),int(r['center_ms'])) for r in rows]!=[(CASES[i],j,j*26) for i,j in ROWS]:
        raise ValueError(folder)
    def col(k):
        return np.array([float(r[k]) for r in rows])
    np.testing.assert_allclose(col('omega_gt'),g,atol=1e-8)
    np.testing.assert_allclose(col('vz_gt'),t,atol=1e-8)
    w,v = col('omega'),col('vz')
    good = np.array([r['valid']=='True' for r in rows])
    np.testing.assert_array_equal(good,np.isfinite(w)&np.isfinite(v))
    return model,(w,v,good)

def score(angle,name,scope,group,mask,model,g,t):
    w,v,good = model
    m = mask&good
    zero = m&(abs(g)<.01)
    turn = m&(abs(g)>=.01)
    alarm = zero&(abs(w)>=.3)
    longest = max((len(list(items)) for (case,yes),items in itertools.groupby(zip(CASE_INDEX,alarm)) if yes),default=0)
    row = dict(road=angle,model=name,scope=scope,group=group,total=mask.sum(),valid=m.sum(),
               zero_n=zero.sum(),alarms=alarm.sum(),longest_ms=longest*26,turn_n=turn.sum(),
               hits=(turn&(w*np.sign(g)>=.3)).sum(),opposite=(turn&(w*np.sign(g)<=-.3)).sum())
    for key,err in [('omega',(w-g)[m]),('vz',(v-t)[m])]:
        for stat,func in [('mae',lambda x:abs(x).mean()),('bias',np.mean),('p95',lambda x:np.percentile(abs(x),95))]:
            row[key+'_'+stat] = func(err) if len(err) else ''
        row[key+'_integral_error'] = .026*err.sum() if group in CASES and m.sum()==mask.sum() and scope=='native' else ''
    return row

def main(extra):
    hashes,report,details,inputs = {},[],[],[BASE,LK]
    verify(BASE,hashes)
    verify(LK,hashes)
    for angle in (90,180):
        prefix = str(angle)+'_'
        with np.load(BASE/'traces.npz') as f:
            g,t = f[prefix+'omega_gt'],f[prefix+'vz_gt']
            models = {name:(f[prefix+name+'_yaw'],f[prefix+name+'_metric'],np.ones(len(g),bool))
                      for name in ['energy','full','candidate']}
        if angle==180:
            with np.load(LK/'traces.npz') as f:
                np.testing.assert_array_equal(f['frame'],ROWS)
                np.testing.assert_allclose(f['omega_gt'],g,atol=1e-8)
                np.testing.assert_allclose(f['vz_gt'],t,atol=1e-8)
                models['lk'] = f['yaw'],f['vz'],np.ones(len(g),bool)
            folders = [Path(p).resolve() for p in extra]
        else:
            folders = sorted(p for p in (ROOT/'exports').glob('*__stage49_*_full__v01') if '_zero_' not in p.name)
        for folder in folders:
            name,data = collect(folder,angle,g,t,hashes)
            if name in models:
                if name!='lk':
                    raise ValueError('Choose one full return for '+name)
                name = 'lk_server'
            inputs.append(folder)
            models[name] = data
        common = np.logical_and.reduce([m[2] for m in models.values()])
        masks = groups()
        masks['straight'] = np.isin(CASE_INDEX,[1,2,3,4])
        masks['left8'] = (CASE_INDEX==9)&np.isin(np.array(ROWS)[:,1],[119,*range(121,128)])
        for start,end in [(101,140),(201,225)]:
            masks['zero_'+str(start)] = (CASE_INDEX==12)&(np.array(ROWS)[:,1]>=start)&(np.array(ROWS)[:,1]<end)
        for name,model in models.items():
            for speed,j in [(0,5),(10,7),(30,9)]:
                masks['paired_'+str(speed)] = np.isin(CASE_INDEX,[j,j+1])
            for group,mask in masks.items():
                if angle==90 and group=='left8':
                    continue
                for scope,sel in [('native',mask),('common',mask&common)]:
                    row = score(angle,name,scope,group,sel,model,g,t)
                    row['gain'] = ''
                    if group.startswith('paired_'):
                        m = sel&model[2]
                        left,right = (m&(g<0),m&(g>0))
                        if left.any() and right.any():
                            row['gain'] = (model[0][right].mean()-model[0][left].mean())/(g[right].mean()-g[left].mean())
                    report.append(row)
            for n,(i,j) in enumerate(ROWS):
                details.append(dict(road=angle,model=name,sequence=CASES[i],frame=j,center_ms=j*26,
                    valid=model[2][n],common=common[n],omega=model[0][n],vz=model[1][n],gt=g[n],vz_gt=t[n]))
        print(angle,list(models),common.sum())
    out = BASE.parent/(stamp()+'__road090_road180__benchreview4106__v01')
    out.mkdir()
    write(out,'summary.csv',report)
    write(out,'centers.csv',details)
    dump(out/'config.json',dict(backend='CPU numpy '+np.__version__,seed=None,units='deg/s, m/s, ms',
         step_ms=26,alarm=.3,common='within-road intersection; invalid rows never count as correct',
         left8='post-hoc road180 only',sources=[x.name for x in inputs]))
    for p in [Path(__file__),ROOT/'tools/transfer_4106.py',ROOT/'tools/check_transfer_4106.py',
              ROOT/'tools/run_separate_4105.py']:
        hashes[p.relative_to(ROOT).as_posix()] = sha(p)
    register(out,'comparison',[x.name for x in inputs],hashes,
             'python -B tools/review_bench_4106.py '+' '.join(Path(p).resolve().relative_to(ROOT).as_posix() for p in extra))
    print(out)

if __name__=='__main__':
    main(sys.argv[1:])
