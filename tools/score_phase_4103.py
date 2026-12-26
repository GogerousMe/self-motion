"""Matched Motion Energy vs phase. Ground truth used only in scoring."""
from airsim_depth_common_v01 import ROOT,Path,np,csv,sha,load,stamp,dump,register
from run_radial_4102 import source,pred,CASES,ROWS,CASE_INDEX,stats,write
from run_time_split_4103 import candidate,fixed as drive,integrate,decode
from run_mt_local_4103 import fixed,select,inputs
from run_compete_4102 import switches
from check_mt_quality_4103 import quality_pool
from recover_mt_4103 import solve
from planar_motion_v01 import estimate
from score_cadence_v1_v01 import xy
import argparse

recording = ROOT/'outputs/recordings/airsim/20261226_203111_361956__road090_160x48_f002685__py_rate_cpu__r01'

def score_local(branch,groups,d,estimates,power,wrap):
    dt = .052 if branch=='long' else .026
    ideal = d[branch+'_ideal']
    mag = np.linalg.norm(ideal,axis=-1)*dt
    active = np.logical_and.reduce([q>0 for _,q in estimates.values()])
    visible = d[branch+'_visible']
    clean = d[branch+'_valid']
    edge = visible & d['edge']
    masks = dict(all=active,clean=clean,edge=edge,hidden=~visible,
                 small=mag<=.25,clean_small=clean&(mag<=.25),edge_small=edge&(mag<=.25),
                 hidden_small=~visible&(mag<=.25),clean_large=clean&(mag>=1),
                 weak=power<=np.quantile(power,.25),near_pi=wrap>.01)
    lo = 0.
    for hi in (.025,.05,.1,.25,.5,1.,3.,np.inf):
        masks['clean_'+str(lo)+'_'+str(hi)] = clean&(mag>lo)&(mag<=hi)
        lo = hi
    rows = []
    for name,(flow,q) in estimates.items():
        delta = (flow-ideal)*dt
        for group,m in groups.items():
            for label,sel in masks.items():
                z = (m[:,None]&sel) if label!='all' else np.broadcast_to(m[:,None],active.shape)
                mask = z&active
                if not mask.any():
                    continue
                e = delta[mask]
                epe = np.linalg.norm(e,axis=-1)
                rows.append(dict(branch=branch,model=name,group=group,subset=label,sites=z.sum(),
                    valid=(z&(q>0)).sum(),common=mask.sum(),x_mae=abs(e[:,0]).mean(),y_mae=abs(e[:,1]).mean(),
                    x_bias=e[:,0].mean(),y_bias=e[:,1].mean(),epe=epe.mean(),p95=np.percentile(epe,95),
                    power=power[mask].mean(),near_pi=wrap[mask].mean()))
    return rows

def main(rec):
    files = [source/'samples.npz',candidate/'quality.npz',candidate/'config.json',candidate/'centers.csv',
             inputs/'fields.npz',pred/'full.npz',rec/'model_config.json']+[rec/(case+'.npz') for case in CASES]
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(files[0]) as f,np.load(files[1]) as g:
        d,mt = dict(f),dict(g)
    with np.load(files[4]) as f:
        np.testing.assert_array_equal(f['frame'],ROWS)
        np.testing.assert_array_equal(f['coordinates'],xy)
        original = f['moments']
    points = d['centers']
    k = load(files[2])['k']
    np.testing.assert_array_equal(xy[:,4],points)
    np.testing.assert_array_equal(load(files[6])['coordinates'],xy)
    for a in (d,mt):
        np.testing.assert_array_equal(a['frame'],ROWS)
    with np.load(files[5]) as f:
        np.testing.assert_array_equal(f['rows'],ROWS)
        depth = f['depth'][:,points[:,1],points[:,0]]
    with files[3].open() as f:
        refs = {}
        for row in csv.DictReader(f):
            refs.setdefault(row['model'],[]).append(row)
    for rows in refs.values():
        if [(r['sequence'],int(r['frame'])) for r in rows]!=[(CASES[i],j) for i,j in ROWS]:
            raise ValueError('pairing')
    blocks = {}
    for i,p in enumerate(files[7:]):
        with np.load(p) as f:
            frames = np.array(ROWS)[CASE_INDEX==i,1]
            np.testing.assert_array_equal(f['center_index'],frames)
            for b,step in [('long',4),('short',1)]:
                np.testing.assert_array_equal(f['times_ms'][f[b+'_indices']],26*(frames[:,None]+step*np.arange(-4,5)))
                for key in ('moments','power','wrap'):
                    blocks.setdefault(b+'_'+key,[]).append(f[b+'_'+key])
    a = {k:np.concatenate(v) for k,v in blocks.items()}
    e,eq,ea,ew = quality_pool(original)
    np.testing.assert_array_equal(e,mt['flow'])
    np.testing.assert_array_equal(eq,mt['q'])
    p,pq,pa,pw = quality_pool(a['long_moments'])
    u,uq,ok = solve(a['short_moments'].mean(2))
    short = dict(energy=(d['short_flow'],d['short_q']),phase=(u/.026,uq*ok))
    long = dict(energy=(e,eq),phase=(p,pq))
    gt = d['omega_gt']
    ht = np.array([float(r['heading_gt']) for r in refs['fixed']])
    fast = np.isin(CASE_INDEX,[3,4])
    groups = dict(all=CASE_INDEX>=0,fast=fast,straight=np.isin(CASE_INDEX,[1,2,3,4]),
                  mixed=np.isin(CASE_INDEX,[7,8,9,10]),pure=np.isin(CASE_INDEX,[5,6]),
                  zero1=(CASE_INDEX==12)&(d['frame'][:,1]>=101)&(d['frame'][:,1]<=139))
    groups.update({name:CASE_INDEX==i for i,name in enumerate(CASES)})
    for lo,hi in [(31,34),(36,41)]:
        for name in ['fast','turn_30_left']:
            groups[f'{name}_{lo}_{hi}'] = groups[name]&(d['offset']>=lo)&(d['offset']<=hi)
    local,events,detail,gains,table,criteria = [],[],[],[],[],[]
    result = dict(frame=d['frame'],points=points,phase_long=p,phase_q=pq,phase_anchor=pa,
                  phase_weights=pw,energy_anchor=ea,phase_short=short['phase'][0],phase_short_q=short['phase'][1])
    for b,obs in [('long',long),('short',short)]:
        local.extend(score_local(b,groups,d,obs,a[b+'_power'].mean(-1),a[b+'_wrap'].mean(-1)))
    def velocity(obs):
        result = estimate(*obs,points,k,depth,.026,meters_per_unit=1.)
        if not result['valid'].all():
            raise ValueError('invalid short readout')
        return result['vz_m_s']
    v0,vp = velocity(short['energy']),velocity(short['phase'])
    np.testing.assert_allclose(v0,[float(r['vz']) for r in refs['fixed']],atol=1e-7,rtol=0)
    def evaluate(name,w,v,h=None):
        if not np.isfinite(w).all() or not np.isfinite(v).all():
            raise ValueError(name)
        result[name+'_yaw'] = w
        result[name+'_vz'] = v
        values = {}
        for g,m in groups.items():
            r = stats(name,g,m,v,w,d['vz_gt'],gt,None)
            good = m&np.isfinite(ht)
            r.update(hits=int((m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)).sum()),
                     left=int((m&(abs(gt)<.01)&(w<=-.3)).sum()),std=np.std((w-gt)[m]),
                     head_mae=abs(h[good]-ht[good]).mean() if h is not None and good.any() else '')
            table.append(r)
            values[g] = r
        for speed,i in [(0,5),(10,7),(30,9)]:
            l,r = [w[CASE_INDEX==j].mean() for j in (i,i+1)]
            gains.append(dict(model=name,kmh=speed,left=l,right=r,gain=(r-l)/2))
        for event in switches(name,w,gt):
            start = ROWS.index((12,event['frame']))
            b = w[start:start+event['n']]
            match = np.where(abs(b)>=.3,np.sign(b),0)==event['target']
            starts = np.flatnonzero(np.convolve(match.astype(int),np.ones(5),'valid')==5)
            event['five_ms'] = int(starts[0])*26 if len(starts) else 'miss'
            if event['frame']==101:
                stable = event['five_ms']
            events.append(event)
        for n,(i,t) in enumerate(ROWS):
            detail.append(dict(model=name,sequence=CASES[i],frame=t,center_ms=t*26,ready_ms=t*26+416,
                               valid=1,reason='',yaw=w[n],gt=gt[n],heading=h[n] if h is not None else 0,
                               heading_gt=ht[n],offset=d['offset'][n],vz=v[n],vz_gt=d['vz_gt'][n]))
        metrics = [values['straight_'+str(i)]['alarms']/values['straight_'+str(i)]['n'] for i in (20,30)]
        metrics += [values['mixed']['hits']/values['mixed']['turn_n'],values['turn_30_left']['omega_mae'],
                    stable,values['pure']['omega_mae']]
        for label,x,limit in zip(('alarm20','alarm30','detection','left30','stable_ms','pure'),metrics,
                                 (.15,.15,1.,.25,200,.1)):
            criteria.append(dict(model=name,metric=label,value=x,limit=limit,
                                 passed=x!='miss' and (x==limit if label=='detection' else x<=limit)))
    for name,(flow,q) in long.items():
        w,mass = fixed(flow,q,points,k)
        result[name+'_mass'] = mass
        if name=='energy':
            np.testing.assert_allclose(w,[float(r['yaw']) for r in refs['fixed']],atol=1e-7,rtol=0)
        evaluate(name,w,v0 if name=='energy' else vp)
    # Matched evidence controls. Do not select by GT amplitude or by road location.
    for axis in ('x','y','xy'):
        x = e.copy()
        for i,c in enumerate('xy'):
            if c in axis:
                x[:,:,i] = p[:,:,i]
        curve = np.concatenate([drive(x[i:i+64],mt['mass'][i:i+64],points,k) for i in range(0,len(x),64)])
        evaluate('held_'+axis,decode(integrate(curve,ROWS)),v0)
    print('fixed paired',flush=True)
    for name,(flow,q) in long.items():
        w,h = select(flow,q,points,k)
        if name=='energy':
            np.testing.assert_allclose(w,[float(r['yaw']) for r in refs['select']],atol=1e-7,rtol=0)
        evaluate(name+'_select',w,v0 if name=='energy' else vp,h)
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__phase4103__v01')
    out.mkdir(parents=True)
    for name,data in [('summary',table),('centers',detail),('local',local),('switch',events),
                      ('gains',gains),('criteria',criteria)]:
        write(out,name+'.csv',data)
    np.savez_compressed(out/'readouts.npz',**result)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,seed=None,cases=CASES,
        step_ms=26,wait_ms=416,tau_ms=104,units='yaw deg/s, heading deg, vz m/s, local errors native px/step',
        mt='both long quality_pool, both short uniform',speed='Metric3D common, held controls use energy short',
        scope='no GT in readouts; local scores on common active sites; stable = start of five correct centers'))
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in ('run_mt_local_4103.py','check_mt_quality_4103.py',
        'recover_mt_4103.py','prototypes/intervene_4103.py','prototypes/mstd_compete_4102.py',
        'prototypes/mstd_radial_4102.py','prototypes/mstd_speed_4102.py','prototypes/mstd_support_4102.py',
        'run_compete_4102.py','run_time_split_4103.py','run_radial_4102.py','score_stage48_v01.py',
        'stage48_v01.py','localize_4101.py','prototypes/planar_motion_v01.py','airsim_depth_common_v01.py')])
    register(out,'comparison',[source.name,candidate.name,inputs.name,pred.name,rec.name],
             {p.relative_to(ROOT).as_posix():sha(p) for p in files},'python -B tools/score_phase_4103.py --recording '+rec.name)
    print(out)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--recording',default=recording.name)
    args = parser.parse_args()
    if Path(args.recording).name!=args.recording:
        parser.error('recording ID required')
    main(recording.parent/args.recording)
