"""Paired decomposition of MT and pooling, plus disjoint small-motion checks."""
from itertools import permutations
from airsim_depth_common_v01 import ROOT,Path,np,csv,sha,load,stamp,dump,register
from run_time_split_4103 import (source,candidate,CASES,ROWS,CASE_INDEX,write,slow_support,
                                  normalize,fixed_parts,decode,switches)

parent = ROOT/'outputs/comparisons/airsim/20261226_201650_674529__road090__timesplit4103__v01'

def causal(curves,rows):
    """Independent replay without the production recurrence, using explicit lags."""
    decay = np.exp(-.25)
    output = np.empty_like(curves)
    for i in np.unique(rows[:,0]):
        sel = rows[:,0]==i
        t = rows[sel,1]
        lag = t[:,None]-t[None,:]
        weights = (1-decay)*np.where(lag>=0,decay**lag,0.)
        weights[:,0] /= 1-decay
        np.testing.assert_allclose(weights.sum(1),1)
        output[sel] = weights@curves[sel]
    return output

def credits(values):
    out = np.zeros((4,values.shape[1]))
    for perm in permutations(range(4)):
        prev = 0
        for i in perm:
            curr = prev|(1<<i)
            out[i] += (values[curr]-values[prev])/24
            prev = curr
    np.testing.assert_allclose(out.sum(0),values[-1]-values[0],atol=1e-10)
    return out

def main():
    files = [source/'samples.npz',candidate/'quality.npz',parent/'config.json',parent/'centers.csv']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(files[0]) as f,np.load(files[1]) as m:
        d,mt = dict(f),dict(m)
    with files[3].open() as f:
        rows = list(csv.DictReader(f))
    np.testing.assert_array_equal(mt['frame'],ROWS)
    np.testing.assert_array_equal(d['frame'],ROWS)
    if [(r['sequence'],int(r['frame'])) for r in rows]!=[(CASES[i],j) for i,j in ROWS]:
        raise ValueError('alignment')
    k = load(files[2])['k']
    orig,flow,ideal,gt = d['long_flow'],mt['flow'],d['long_ideal'],d['omega_gt']
    oldmass = normalize(slow_support(d['long_q'],orig))
    mass = mt['mass']
    def pair(f,m):
        c = np.concatenate([fixed_parts(f[t:t+64],m[t:t+64],d['centers'],k)
                            for t in range(0,len(gt),64)])
        return decode(c),decode(causal(c,d['frame']))
    factorial = np.empty((16,len(gt)))
    for i in range(8):
        a = np.where([bool(i&1),bool(i&2)],flow,orig)
        factorial[i],factorial[i+8] = pair(a,mass if i&4 else oldmass)
    for i,key in [(0,'base'),(3,'flow_only'),(4,'mass_only'),(7,'mt')]:
        for j,suffix in [(0,'now'),(8,'acc')]:
            np.testing.assert_allclose(factorial[i+j],[float(r[key+'_'+suffix]) for r in rows],rtol=0,atol=1e-7)
    t = d['frame'][:,1]
    groups = dict(left=CASE_INDEX==9,right=CASE_INDEX==10,mixed=np.isin(CASE_INDEX,[7,8,9,10]),
                  fast=np.isin(CASE_INDEX,[3,4]),switch=CASE_INDEX==12,
                  zero1=(CASE_INDEX==12)&(t>=101)&(t<=139),core=(CASE_INDEX==12)&(t>=117)&(t<=123))
    valid = d['long_valid']
    edge = d['long_visible']&d['edge']
    hidden = ~d['long_visible']
    other = ~(valid|edge|hidden)
    size = np.linalg.norm(ideal,axis=-1)*.052
    small = size<=.25
    masks = dict(all=np.ones_like(valid),small=small,small_clean=small&valid,small_edge=small&edge,
                 small_hidden=small&hidden,small_other=small&other,not_small=~small,
                 micro_clean=(size<=.1)&valid,moderate_clean=(size>.1)&small&valid)
    results,outputs,table,attribution = [],{},[],[]
    for name,mask in masks.items():
        for change,f in [('project',ideal),('revert',orig)]:
            x = flow.copy()
            x[:,:,0] = np.where(mask,f[:,:,0],flow[:,:,0])
            w = pair(x,mass)[1]
            model = change+'_'+name
            outputs[model] = w
            if model=='project_small':
                np.testing.assert_allclose(w,[float(r['ideal_small_x_acc']) for r in rows],atol=1e-7)
    for i,w in enumerate(factorial):
        outputs['bits'+str(i)] = w
    for name,w in outputs.items():
        for g,m in groups.items():
            table.append(dict(model=name,group=g,n=m.sum(),mae=abs(w[m]-gt[m]).mean(),
                              bias=(w[m]-gt[m]).mean(),alarms=(m&(abs(gt)<.01)&(abs(w)>=.3)).sum(),
                              hits=(m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)).sum()))
        results.extend(switches(name,w,gt))
    for metric,values in [('abs',abs(factorial-gt)),('alarm',((abs(factorial)>=.3)&(abs(gt)<.01)).astype(float))]:
        all_credits = credits(values)
        spatial = credits(np.concatenate([values[8:],values[8:]]))
        for g,m in groups.items():
            for mode,v in [('all',all_credits),('hold_accumulation',spatial)]:
                for i,label in enumerate(['x','y','mass','time']):
                    attribution.append(dict(group=g,mode=mode,metric=metric,factor=label,
                                            mean_delta=v[i,m].mean(),sum_delta=v[i,m].sum()))
    local = []
    for g,m in groups.items():
        for name,mask in masks.items():
            z = mask&m[:,None]
            if not z.any():
                continue
            for key,f in [('base',orig),('mt',flow)]:
                err = (f[:,:,0]-ideal[:,:,0])[z]*.052
                local.append(dict(group=g,mask=name,model=key,n=z.sum(),mass=mass[z].sum()/m.sum(),
                                  bias=err.mean(),mae=abs(err).mean(),weighted_mae=np.average(abs(err),weights=mass[z])))
    out = ROOT/'experiments/validation'/(stamp()+'__road090__timecheck4103__v01')
    out.mkdir(parents=True)
    for name,data in [('summary',table),('switch',results),('local',local),('attribution',attribution)]:
        write(out,name+'.csv',data)
    np.savez_compressed(out/'series.npz',frame=d['frame'],gt=gt,**outputs)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,seed=None,cases=CASES,
        step_ms=26,wait_ms=416,tau_ms=104,units='yaw deg/s, local native pixels/104 ms',
        bits=['MT horizontal','MT vertical','MT final mass','accumulation'],
        scope='offline only; project or revert x with MT mass; size masks use ideal motion'))
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in ('run_time_split_4103.py','run_compete_4102.py',
        'run_radial_4102.py','prototypes/intervene_4103.py','prototypes/mstd_radial_4102.py',
        'prototypes/mstd_speed_4102.py','stage48_v01.py','score_stage48_v01.py','localize_4101.py',
        'airsim_depth_common_v01.py')])
    register(out,'validation',[source.name,candidate.name,parent.name],
             {p.relative_to(ROOT).as_posix():sha(p) for p in files},'python -B tools/check_time_split_4103.py')
    print(out)

if __name__=='__main__':
    main()
