"""4.10.3 phase 1. Recompute complete clips before any segment selection."""
from airsim_depth_common_v01 import ROOT,Path,np,csv,sha,load,stamp,dump,register
from run_radial_4102 import source,CASES,ROWS,CASE_INDEX,stats,write
from run_compete_4102 import switches
from prototypes.intervene_4103 import prepared,estimate,attribution,PROBES,REGIONS,labels

parent = ROOT/'outputs/comparisons/airsim/20261226_174333_963417__road090__compete4102__v01'

def run(d,k):
    arrays = {}
    flow,ideal,q = (d['long_'+a] for a in ('flow','ideal','q'))
    for mode in ('fixed','strict','held','edge','hidden','select'):
        multi = mode=='select'
        eligible = {'strict':d['long_valid'],'edge':d['long_visible'] & d['edge'],
                    'hidden':~d['long_visible']}.get(mode,np.ones(q.shape,bool))
        bits = list(range(256)) if mode=='fixed' else list(PROBES.values())
        values = []
        for i in range(len(CASES)):
            m = CASE_INDEX==i
            parts = prepared(flow[m],ideal[m],q[m],d['centers'],k,eligible[m],mode=='held',multi)
            values.append(np.stack([estimate(parts,b,d['frame'][m],multi) for b in bits]))
        arrays[mode] = np.concatenate(values,axis=1)
        if not np.isfinite(arrays[mode]).all():
            raise ValueError(mode)
        print(mode,arrays[mode].shape,flush=True)
    return arrays

def main():
    files = [source/'samples.npz',parent/'config.json',parent/'centers.csv']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(files[0]) as f:
        d = dict(f)
    np.testing.assert_array_equal(d['frame'],ROWS)
    k = load(files[1])['k']
    ids = labels(d['centers'],k)
    refs = {}
    with files[2].open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['model'] in ('flow_fixed','ideal_fixed','flow_select','ideal_select'):
                refs.setdefault(r['model'],[]).append(r)
    for rows in refs.values():
        if [(r['sequence'],int(r['frame'])) for r in rows]!=[(CASES[i],j) for i,j in ROWS]:
            raise ValueError('pairing')
    v = np.array([float(r['vz']) for r in refs['flow_fixed']])
    gt = d['omega_gt']
    np.testing.assert_array_equal(gt,[float(r['gt']) for r in refs['flow_fixed']])
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__intervene4103__v01')
    print(out,flush=True)
    arrays = run(d,k)
    for mode,x in arrays.items():
        base = 'select' if mode=='select' else 'fixed'
        np.testing.assert_allclose(x[0],[float(r['yaw']) for r in refs['flow_'+base]],atol=1e-7)
        if mode in ('fixed','select'):
            np.testing.assert_allclose(x[-1],[float(r['yaw']) for r in refs['ideal_'+base]],atol=1e-7)
    fast = np.isin(CASE_INDEX,[3,4])
    baseline = arrays['fixed'][0]
    old = fast & (abs(baseline)>=.3)
    if old.sum()!=79 or not (baseline[old]<=-.3).all():
        raise ValueError('alarm reproduction')
    groups = dict(all=CASE_INDEX>=0,straight=np.isin(CASE_INDEX,[1,2,3,4]),fast=fast,
                  old79=old,other243=fast&~old,mixed=np.isin(CASE_INDEX,[7,8,9,10]),
                  pure=np.isin(CASE_INDEX,[5,6]))
    groups.update({case:CASE_INDEX==i for i,case in enumerate(CASES)})
    dist = d['offset']
    for a,b in [(31,34),(36,41)]:
        band = (dist>=a-1e-8)&(dist<=b+1e-8)
        for g in ('straight_20','straight_30','fast','start_stop','turn_30_left','turn_30_right','switch'):
            groups[f'{g}_{a}_{b}'] = groups[g]&band
    groups['fast_outside'] = fast&~(groups['fast_31_34']|groups['fast_36_41'])
    table,events,gains,details,local,credits = [],[],[],[],[],[]
    delta = (d['long_flow']-d['long_ideal'])*.104/2
    for g,m in groups.items():
        for i,r in enumerate(REGIONS):
            for title,valid in [('all',d['long_q']>0),('strict',d['long_valid']),
                                ('edge',d['edge']&d['long_visible']),('hidden',~d['long_visible'])]:
                vals = delta[m[:,None]&(ids==i)&valid]
                if len(vals):
                    local.append(dict(group=g,region=r,sites=title,n=len(vals),x_bias=vals[:,0].mean(),
                                      y_bias=vals[:,1].mean(),x_mae=abs(vals[:,0]).mean(),
                                      y_mae=abs(vals[:,1]).mean(),epe=np.linalg.norm(vals,axis=1).mean()))
    for mode,x in arrays.items():
        orig = x[0]
        for index,(probe,bits) in enumerate(PROBES.items()):
            name = mode+'_'+probe
            w = x[bits if mode=='fixed' else index]
            for g,m in groups.items():
                row = stats(name,g,m,v,w,d['vz_gt'],gt,None)
                z = m&(abs(gt)<.01)
                alarm = z&(abs(w)>=.3)
                before = z&(abs(orig)>=.3)
                hit = m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)
                row.update(hits=int(hit.sum()),removed=int((before&~alarm).sum()),added=int((~before&alarm).sum()),
                           left=int((alarm&(w<0)).sum()),std=np.std((w-gt)[m]),
                           min_m=dist[m].min(),max_m=dist[m].max())
                table.append(row)
            for speed,i in [(0,5),(10,7),(30,9)]:
                l,r = [w[CASE_INDEX==j].mean() for j in (i,i+1)]
                gains.append(dict(model=name,kmh=speed,left=l,right=r,gain=(r-l)/2))
            for event in switches(name,w,gt):
                start = ROWS.index((12,event['frame']))
                pred = w[start:start+event['n']]
                match = np.where(abs(pred)>=.3,np.sign(pred),0)==event['target']
                starts = np.flatnonzero(np.convolve(match.astype(int),np.ones(5),'valid')==5)
                event['five_ms'] = 26*int(starts[0]) if len(starts) else 'miss'
                events.append(event)
            details.append((name,w))
    for loss_name,loss in [('absolute',abs(arrays['fixed']-gt)),
                           ('alarm',((abs(arrays['fixed'])>=.3)&(abs(gt)<.01)).astype(float))]:
        for blocks,names in [([3,12,48,192],REGIONS),([85,170],['x','y']),
                             ([1<<i for i in range(8)],[r+'_'+a for r in REGIONS for a in ('x','y')])]:
            values = attribution(loss,blocks)
            for g,m in groups.items():
                for name,vec in zip(names,values):
                    credits.append(dict(group=g,loss=loss_name,factors=len(blocks),factor=name,
                                        reduction_sum=vec[m].sum(),reduction_mean=vec[m].mean()))
    rows = [dict(sequence=CASES[i],frame=j,center_ms=26*j,ready_ms=26*j+416,valid=1,reason='',
                 offset=dist[n],gt=gt[n],vz=v[n],vz_gt=d['vz_gt'][n],old79=int(old[n]),
                 **{name:w[n] for name,w in details}) for n,(i,j) in enumerate(ROWS)]
    out.mkdir(parents=True)
    for name,data in [('summary',table),('centers',rows),('alarms79',[r for r in rows if r['old79']]),
                      ('switch',events),('gains',gains),('local',local),('attribution',credits)]:
        write(out,name+'.csv',data)
    np.savez_compressed(out/'yaw.npz',frame=d['frame'],probes=list(PROBES),bits=list(PROBES.values()),**arrays)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,seed=None,cases=CASES,
        step_ms=26,wait_ms=416,interval_ms=104,tau_ms=104,probes=PROBES,points=d['centers'].tolist(),
        regions=REGIONS,units='yaw deg/s right positive, vz m/s, local native px/step, offset m',
        fixed='rows indexed by bitset 0..255',others='rows indexed by probes',
        weights='original q, recompute speed preference except held',speed='unchanged frozen Metric3D',
        scope='oracle only, full clip interventions before scoring, no deployment'))
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in (
        'prototypes/intervene_4103.py','prototypes/mstd_compete_4102.py','prototypes/mstd_radial_4102.py',
        'prototypes/mstd_speed_4102.py','prototypes/mstd_support_4102.py','run_compete_4102.py',
        'run_radial_4102.py','score_stage48_v01.py','localize_4101.py','stage48_v01.py','airsim_depth_common_v01.py')])
    register(out,'comparison',[source.name,parent.name],{p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/run_intervene_4103.py | regional oracle controls')
    print('registered',out.name)

if __name__=='__main__':
    main()
