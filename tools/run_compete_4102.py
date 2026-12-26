"""Paired MSTd ablations on road090. Run again with --repeat <comparison id>."""
import argparse
from airsim_depth_common_v01 import ROOT,Path,np,csv,sha,load,stamp,dump,register
from run_radial_4102 import source, CASES, ROWS, CASE_INDEX, stats, write
from prototypes.mstd_compete_4102 import run_clip, HEAD, YAW, RADIUS

previous = ROOT/'outputs/comparisons/airsim/20261226_172831_455748__road090__speed4102__v01'
folder = ROOT/'outputs/comparisons/airsim'

def auc(score, good):
    # Pairwise probability of ranking an accurate estimate above an error.
    a,b = score[good], np.sort(score[~good])
    if not len(a) or not len(b):
        return ''
    return (np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right')).mean()/(2*len(b))

def switches(name,w,gt):
    mask = np.flatnonzero(CASE_INDEX==12)
    target = np.rint(gt[mask]).astype(int)
    target[abs(gt[mask]-target)>.1] = 9
    pred = np.where(abs(w[mask])>=.3,np.sign(w[mask]),0)
    for seg in np.split(np.arange(len(mask)),np.flatnonzero(np.diff(target))+1):
        state = target[seg[0]]
        if state==9 or seg[0]==0:
            continue
        hits = seg[pred[seg]==state]
        yield dict(model=name,frame=ROWS[mask[seg[0]]][1],target=state,
                   first_ms=int(hits[0]-seg[0])*26 if len(hits) else 'miss',
                   correct=len(hits),n=len(seg))

def main(repeat=None):
    files = [source/'samples.npz',previous/'centers.csv',previous/'config.json']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    parents = [source.name,previous.name]
    if repeat:
        if Path(repeat).name!=repeat or not repeat.endswith('__road090__compete4102__v01'):
            raise ValueError('comparison id')
        parents.append(repeat)
        files.append(folder/repeat/'checksums.json')
        expected = load(files[-1])
    with np.load(files[0]) as f:
        d = dict(f)
    np.testing.assert_array_equal(d['frame'],ROWS)
    with files[1].open(encoding='utf-8-sig') as f:
        refs = {}
        for r in csv.DictReader(f):
            if '_slow_leaky_' in r['model']:
                refs.setdefault(r['model'],[]).append(r)
    for ref in refs.values():
        if [(r['sequence'],int(r['frame'])) for r in ref]!=[(CASES[i],j) for i,j in ROWS]:
            raise ValueError('reference order')
    v,ht,gt = (np.array([float(r[col]) for r in refs['flow_slow_leaky_fixed']])
               for col in ('vz','heading_gt','gt'))
    np.testing.assert_array_equal(gt,d['omega_gt'])
    k = load(files[2])['k']
    out = (ROOT/'experiments/validation' if repeat else folder)/(stamp()+'__road090__compete4102__v01')
    out.mkdir(parents=True)
    print(out,flush=True)
    groups = dict(all=CASE_INDEX>=0,straight=np.isin(CASE_INDEX,[1,2,3,4]),
                  fast=np.isin(CASE_INDEX,[3,4]),mixed=np.isin(CASE_INDEX,[7,8,9,10]),
                  pure=np.isin(CASE_INDEX,[5,6]),near33=np.isin(CASE_INDEX,[3,4,11])&(abs(d['offset']-33)<=1))
    groups.update({case:CASE_INDEX==i for i,case in enumerate(CASES)})
    table,gains,detail,events,quality = [],[],[],[],[]

    def score(name,w,h=None,info=None):
        if not np.isfinite(w).all() or not np.isfinite(v).all():
            raise ValueError(name)
        err = abs(w-gt)
        for group,m in groups.items():
            r = stats(name,group,m,v,w,d['vz_gt'],gt,None)
            valid = m & np.isfinite(ht)
            r.update(hits=int((m & (abs(gt)>=.01) & (w*np.sign(gt)>=.3)).sum()),
                     std=np.std(w[m]-gt[m]),left_alarms=int((m&(abs(gt)<.01)&(w<=-.3)).sum()),
                     head_n=int(valid.sum()) if h is not None else 0,
                     head_mae=abs(h[valid]-ht[valid]).mean() if h is not None and valid.any() else '',
                     head_edges=int((valid & (abs(h)==8)).sum()) if h is not None else '')
            table.append(r)
            if info is None:
                continue
            high = info['sufficient'] & m
            low = ~info['sufficient'] & m
            quality.append(dict(model=name,group=group,n=m.sum(),high=high.sum(),high_errors=(high&(err>=.3)).sum(),
                                low=low.sum(),low_errors=(low&(err>=.3)).sum(),
                                high_mae=err[high].mean() if high.any() else '',
                                low_mae=err[low].mean() if low.any() else '',
                                auc=auc(info['confidence'][m],err[m]<.3),
                                **{f+'_auc':auc(info[f][m]*(-1 if f=='width_bins' else 1),err[m]<.3)
                                   for f in ('peak','local_mass','width_bins','votes')}))
        for speed,i in [(0,5),(10,7),(30,9)]:
            l,r = [w[CASE_INDEX==j].mean() for j in (i,i+1)]
            gains.append(dict(model=name,kmh=speed,left=l,right=r,gain=(r-l)/2))
        events.extend(switches(name,w,gt))
        if info is None:
            return
        for n,(i,j) in enumerate(ROWS):
            detail.append(dict(model=name,sequence=CASES[i],frame=j,center_ms=j*26,ready_ms=j*26+416,
                               valid=1,reason='',gt=gt[n],heading_gt=ht[n],vz=v[n],vz_gt=d['vz_gt'][n],
                               offset=d['offset'][n],**{a:b[n] for a,b in info.items() if b.ndim==1},
                               **{a+'_'+label:b[n,t] for a,b in info.items() if a.startswith('region_')
                                  for t,label in enumerate(('ul','ur','ll','lr'))}))

    score('frozen',d['yaw_metric'])
    for key in ('flow','ideal'):
        chunks = {}
        for i,case in enumerate(CASES):
            m = CASE_INDEX==i
            raw,models = run_clip(d['long_'+key][m],d['long_q'][m],d['centers'],k,d['frame'][m])
            arrays = {a:b.astype('f4') for a,b in raw.items()}
            for model,info in models.items():
                for a,b in info.items():
                    if b.ndim==2 and not a.startswith('region_'):
                        arrays[model+'_'+a] = b.astype('i2' if a=='heading_index' else 'f4')
                    else:
                        chunks.setdefault(model,{}).setdefault(a,[]).append(b)
            np.savez(out/(key+'_'+case+'.npz'),frame=d['frame'][m],head=HEAD,yaw=YAW,**arrays)
        for model,parts in chunks.items():
            info = {a:np.concatenate(b) for a,b in parts.items()}
            if model in ('fixed','max'):
                ref = refs[key+'_slow_leaky_'+('joint' if model=='max' else 'fixed')]
                np.testing.assert_allclose(info['yaw'],[float(r['yaw']) for r in ref],atol=1e-6)
            score(key+'_'+model,info['yaw'],info['heading'],info)
        print(key,'paired',flush=True)
    for name,data in [('summary',table),('gains',gains),('centers',detail),('switch',events),('quality',quality)]:
        write(out,name+'.csv',data)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,seed=None,units='deg, deg/s, m/s',
         cases=CASES,centers=len(ROWS),regions=['UL','UR','LL','LR'],points=d['centers'].tolist(),
         axes='clip frame, quadrant, heading, yaw for regional_TR',step_ms=26,wait_ms=416,tau_ms=104,
         confidence_radius_bins=RADIUS,sufficient='votes>=3 and score>=0.5',confidence_gain='1+instant score',
         ideal='virtual static projection only',speed='frozen Metric3D',direction='right positive'))
    if repeat:
        matches = {}
        for p in out.iterdir():
            matches[p.name] = expected[p.name]==sha(p)==sha(folder/repeat/p.name)
        if set(matches)!=set(expected)-{'artifact.json'} or not all(matches.values()):
            raise ValueError(matches)
        dump(out/'repeat.json',matches)
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in (
        'prototypes/mstd_compete_4102.py','prototypes/mstd_radial_4102.py','prototypes/mstd_speed_4102.py',
        'prototypes/mstd_support_4102.py','run_radial_4102.py','score_stage48_v01.py','localize_4101.py',
        'stage48_v01.py','airsim_depth_common_v01.py')])
    register(out,'validation' if repeat else 'comparison',parents,
             {p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/run_compete_4102.py'+(' --repeat '+repeat if repeat else ''))
    print('registered',out.name,flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat')
    main(parser.parse_args().repeat)
