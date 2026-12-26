"""Validate high-leverage site 4. Diagnostic interventions only."""
from airsim_depth_common_v01 import ROOT,Path,np,csv,load,sha,stamp,dump,register
from run_radial_4102 import source,CASES,ROWS,CASE_INDEX,write,stats
from run_compete_4102 import switches
from prototypes.intervene_4103 import fixed_parts,slow_support,integrate,decode
from prototypes.mstd_radial_4102 import normalize

parent = ROOT/'outputs/comparisons/airsim/20261226_180126_456847__road090__sites4103__v01'
ref = ROOT/'outputs/comparisons/airsim/20261226_175555_947176__road090__intervene4103__v01'

def main():
    files = [source/'samples.npz',parent/'yaw.npz',parent/'config.json',parent/'sites.csv',ref/'centers.csv']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(files[0]) as f:
        d = dict(f)
    with np.load(files[1]) as f:
        expected = f['yaw']
        np.testing.assert_array_equal(f['frame'],ROWS)
    with files[3].open() as f:
        idx = {r['axis']:int(r['index']) for r in csv.DictReader(f) if r['mode']=='single' and r['site']=='4'}
    with files[4].open() as f:
        rows = list(csv.DictReader(f))
    if [(r['sequence'],int(r['frame'])) for r in rows]!=[(CASES[i],j) for i,j in ROWS]:
        raise ValueError('pairing')
    np.testing.assert_array_equal(d['frame'],ROWS)
    np.testing.assert_array_equal(d['centers'][4],[89,10])
    v = np.array([float(r['vz']) for r in rows])
    flow,q,ideal = [d['long_'+a] for a in ('flow','q','ideal')]
    gt = d['omega_gt']
    k = load(files[2])['k']
    fast = np.isin(CASE_INDEX,[3,4])
    old = fast&(abs(expected[0])>=.3)
    groups = dict(fast=fast,old79=old,other243=fast&~old,mixed=np.isin(CASE_INDEX,[7,8,9,10]),
                  pure=np.isin(CASE_INDEX,[5,6]),all=CASE_INDEX>=0)
    groups.update({case:CASE_INDEX==i for i,case in enumerate(CASES)})
    for lo,hi in [(31,34),(36,41)]:
        groups[f'fast_{lo}_{hi}']=fast&(d['offset']>=lo)&(d['offset']<=hi)
    edge = d['edge'][:,4]&d['long_visible'][:,4]
    hidden = ~d['long_visible'][:,4]
    valid = d['long_valid'][:,4]
    table,events = [],[]
    values = dict(frame=d['frame'],offset=d['offset'],gt=gt,flow=flow[:,4],ideal=ideal[:,4],
                  valid=valid,edge=edge,hidden=hidden,old=old)
    for name in ('native','drop','x','y','xy','held_x','held_xy','valid_xy','edge_xy','hidden_xy','weight_only'):
        obs = flow.copy()
        sites = dict(valid_xy=valid,edge_xy=edge,hidden_xy=hidden).get(name,np.ones(len(flow),bool))
        axis = name.split('_')[-1]
        if axis in ('x','y','xy'):
            for i,c in enumerate('xy'):
                if c in axis:
                    obs[sites,4,i]=ideal[sites,4,i]
        weight = slow_support(q,flow if name.startswith('held') else obs)
        if name=='drop':
            weight[:,4]=0
        if name=='weight_only':
            weight[:,4]=slow_support(q,ideal)[:,4]
        weight = normalize(weight)
        curve = np.concatenate([fixed_parts(obs[i:i+64],weight[i:i+64],d['centers'],k) for i in range(0,len(flow),64)])
        w = decode(integrate(curve,d['frame']))
        if name in idx or name=='native':
            np.testing.assert_allclose(w,expected[idx.get(name,0)],atol=1e-7)
        values[name+'_yaw']=w
        values[name+'_weight']=weight[:,4]
        for group,m in groups.items():
            r = stats(name,group,m,v,w,d['vz_gt'],gt,None)
            r.update(hits=int((m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)).sum()),
                     weight50=np.median(weight[m,4]),n_edge=edge[m].sum(),n_hidden=hidden[m].sum(),n_clean=valid[m].sum())
            table.append(r)
        events.extend(switches(name,w,gt))
    out = ROOT/'experiments/validation'/(stamp()+'__road090__site4_4103__v01')
    out.mkdir(parents=True)
    write(out,'summary.csv',table)
    write(out,'switch.csv',events)
    np.savez_compressed(out/'series.npz',**values)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,seed=None,cases=CASES,
        step_ms=26,wait_ms=416,tau_ms=104,units='yaw deg/s, grid 160x48 px/s, offset m',site=4,
        scope='post-hoc diagnostic; drop renormalizes others, no deployment'))
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in ('prototypes/intervene_4103.py',
        'prototypes/mstd_radial_4102.py','prototypes/mstd_speed_4102.py','prototypes/mstd_support_4102.py',
        'run_radial_4102.py','run_compete_4102.py','stage48_v01.py','localize_4101.py','score_stage48_v01.py')])
    register(out,'validation',[source.name,parent.name,ref.name],{p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/validate_site4_4103.py | site 4 controls')
    print(out)

if __name__=='__main__':
    main()
