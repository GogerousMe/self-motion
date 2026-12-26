"""Road090 route comparison. Select whole vectors before frozen MSTd / Metric3D."""
import argparse
from score_phase_4103 import (ROOT,Path,np,csv,sha,load,stamp,dump,register,source,candidate,inputs,
    pred,recording,CASES,ROWS,CASE_INDEX,write,stats,switches,estimate,fixed,select,xy)
from prototypes.mt_dual_4104 import POLICIES,NOISE,evidence,phase_guard,compete,route,split

short_archive = ROOT/'experiments/validation/20261226_204727_963544__road090__mtshort4104__v01'
phase_run = ROOT/'outputs/comparisons/airsim/20261226_203350_186373__road090__phase4103__v01'

def prepare(files):
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(files[0]) as d,np.load(files[1]) as e,np.load(files[2]) as p:
        data,mt,ph = dict(d),dict(e),dict(p)
    for a in [data,mt,ph]:
        np.testing.assert_array_equal(a['frame'],ROWS)
    points = data['centers']
    np.testing.assert_array_equal(points,xy[:,4])
    np.testing.assert_array_equal(load(files[7])['coordinates'],xy)
    with np.load(files[3]) as f:
        np.testing.assert_array_equal(f['rows'],ROWS)
        depth = f['depth'][:,points[:,1],points[:,0]]
    observations = dict(long=((mt['flow'],mt['q']),(ph['phase_long'],ph['phase_q'])),
                        short=((data['short_flow'],data['short_q']),(ph['phase_short'],ph['phase_short_q'])))
    ev = {}
    for b,path,step,scale in [('long',files[5],4,.052),('short',files[6],1,.026)]:
        with np.load(path) as f:
            np.testing.assert_array_equal(f['frame'],ROWS)
            np.testing.assert_array_equal(f['coordinates'],xy)
            j = f['moments']
        (u,_),(v,_) = observations[b]
        parts = {}
        for i,p in enumerate(files[8:]):
            m = CASE_INDEX==i
            with np.load(p) as f:
                t = f['center_index']
                np.testing.assert_array_equal(t,np.asarray(ROWS)[m,1])
                np.testing.assert_array_equal(f[b+'_indices'],t[:,None]+step*np.arange(-4,5))
                z = f[b+'_response'][...,0].astype(complex)
                guard = phase_guard(z,t,step,f[b+'_power'].astype(float),f[b+'_wrap'].astype(float))
                measures = evidence(u[m]*scale,v[m]*scale,j[m],f[b+'_moments'],guard)
            for key,x in measures.items():
                parts.setdefault(key,[]).append(x)
        ev[b] = {key:np.concatenate(xs) for key,xs in parts.items()}
    return data,ph,depth,observations,ev

def decisions(observations,ev):
    paths,arrays = {},{}
    for b,(e,p) in observations.items():
        paths[b] = dict(energy=e,phase=p)
        arrays.update({b+'_'+key:x for key,x in ev[b].items()})
        for tag in POLICIES:
            pick,margin = compete(e[1],p[1],ev[b],tag)
            arrays[b+'_'+tag+'_pick'] = pick
            arrays[b+'_'+tag+'_margin'] = margin
            paths[b][tag] = route(e,p,pick)
            if tag=='full':
                paths[b]['shared'] = route(e,p,pick,True)
    return paths,arrays

def main(short,repeat):
    files = [source/'samples.npz',candidate/'quality.npz',phase_run/'readouts.npz',pred/'full.npz',
             candidate/'config.json',inputs/'fields.npz',short/'fields.npz',recording/'model_config.json']
    files.extend(recording/(case+'.npz') for case in CASES)
    parents = [source.name,candidate.name,phase_run.name,pred.name,inputs.name,short.name,recording.name]
    data,ph,z,obs,ev = prepare(files)
    paths,arrays = decisions(obs,ev)
    points,gt = data['centers'],data['omega_gt']
    arrays.update(frame=data['frame'],points=points)
    k = load(files[4])['k']
    print('evidence complete',flush=True)
    outputs = {}
    # These independent windows can be crossed without changing either estimate.
    def velocity(pair):
        r = estimate(*pair,points,k,z,.026,meters_per_unit=1.)
        if not r['valid'].all():
            raise ValueError('invalid short solve')
        return r['vz_m_s']
    for tag in paths['long']:
        w,_ = fixed(*paths['long'][tag],points,k)
        v = velocity(paths['short'][tag])
        outputs[tag] = (w,v)
        if tag in ('energy','phase'):
            np.testing.assert_allclose(w,ph[tag+'_yaw'],atol=1e-7,rtol=0)
            np.testing.assert_allclose(v,ph[tag+'_vz'],atol=1e-7,rtol=0)
    long,short_phase = split(obs['long'][0],obs['short'][1])
    outputs['split'] = fixed(*long,points,k)[0],velocity(short_phase)
    np.testing.assert_array_equal(outputs['split'][0],outputs['energy'][0])
    np.testing.assert_array_equal(outputs['split'][1],outputs['phase'][1])
    outputs['reverse'] = outputs['phase'][0],outputs['energy'][1]
    outputs['energy_mt'] = outputs['energy'][0],outputs['full'][1]
    outputs['mt_phase'] = outputs['full'][0],outputs['phase'][1]
    outputs['select_split'] = ph['energy_select_yaw'],outputs['phase'][1]
    print('fixed verified',flush=True)
    w,h = select(*paths['long']['full'],points,k)
    outputs['select_full'] = w,outputs['full'][1]
    arrays['select_full_heading'] = h
    groups = dict(all=CASE_INDEX>=0,fast=np.isin(CASE_INDEX,[3,4]),straight=np.isin(CASE_INDEX,[1,2,3,4]),
                  mixed=np.isin(CASE_INDEX,[7,8,9,10]),pure=np.isin(CASE_INDEX,[5,6]),
                  zero1=(CASE_INDEX==12)&(np.asarray(ROWS)[:,1]>=101)&(np.asarray(ROWS)[:,1]<=139))
    groups.update({case:CASE_INDEX==i for i,case in enumerate(CASES)})
    for lo,hi in ((31,34),(36,41)):
        for g in ('fast','turn_30_left'):
            groups[f'{g}_{lo}_{hi}'] = groups[g]&(data['offset']>=lo)&(data['offset']<=hi)
    table,events,gains,detail,local,criteria = [],[],[],[],[],[]
    for name,(w,v) in outputs.items():
        if not np.isfinite(w).all() or not np.isfinite(v).all():
            raise ValueError(name)
        vals = {}
        arrays[name+'_yaw'] = w
        arrays[name+'_vz'] = v
        for g,m in groups.items():
            r = stats(name,g,m,v,w,data['vz_gt'],gt,None)
            r.update(hits=int((m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)).sum()),
                     left=int((m&(abs(gt)<.01)&(w<=-.3)).sum()),std=np.std((w-gt)[m]))
            table.append(r)
            vals[g] = r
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
        metrics = [vals['straight_'+str(i)]['alarms']/vals['straight_'+str(i)]['n'] for i in (20,30)]
        metrics += [vals['mixed']['hits']/vals['mixed']['turn_n'],vals['turn_30_left']['omega_mae'],
                    stable,vals['pure']['omega_mae'],vals['all']['vz_mae']]
        for label,x,limit in zip(('alarm20','alarm30','detection','left30','stable_ms','pure','speed'),
                                 metrics,(.15,.15,1.,.25,200,.1,float(abs(outputs['energy'][1]-data['vz_gt']).mean()))):
            criteria.append(dict(model=name,metric=label,value=x,limit=limit,
                                 passed=x!='miss' and (x==limit if label=='detection' else x<=limit)))
        for n,(i,t) in enumerate(ROWS):
            detail.append(dict(model=name,sequence=CASES[i],frame=t,center_ms=t*26,ready_ms=t*26+416,
                               valid=1,reason='',yaw=w[n],gt=gt[n],offset=data['offset'][n],
                               vz=v[n],vz_gt=data['vz_gt'][n]))
    for branch,scale in [('long',.052),('short',.026)]:
        e,p = obs[branch]
        ideal = data[branch+'_ideal']
        valid = data[branch+'_valid']
        edge = data[branch+'_visible']&data['edge']
        small = np.linalg.norm(ideal,axis=-1)*scale<=.25
        common = (e[1]>0)&(p[1]>0)
        ee,pe = [np.linalg.norm(pair[0]-ideal,axis=-1)*scale for pair in (e,p)]
        for tag in POLICIES:
            pick = arrays[branch+'_'+tag+'_pick']
            err = np.where(pick,pe,ee)
            for g,m in groups.items():
                for subset,mask in dict(all=common,clean=valid,clean_small=valid&small,edge_small=edge&small,
                                        edge=edge,hidden=~data[branch+'_visible'],clean_large=valid&~small).items():
                    use = mask&m[:,None]&common
                    if not use.any():
                        continue
                    flips = use[1:]&use[:-1]&(CASE_INDEX[1:] == CASE_INDEX[:-1])[:,None]
                    local.append(dict(branch=branch,model=tag,group=g,subset=subset,n=use.sum(),
                        phase_n=pick[use].sum(),phase_rate=pick[use].mean(),
                        phase_better=(pe[use]<ee[use]).mean(),
                        chosen_better=(err[use]<=np.minimum(ee[use],pe[use])).mean(),
                        epe=err[use].mean(),energy_epe=ee[use].mean(),phase_epe=pe[use].mean(),
                        flips=(pick[1:]!=pick[:-1])[flips].mean() if flips.any() else '',
                        disagreement=ev[branch]['disagreement'][use].mean()))
    root = ROOT/'outputs/comparisons/airsim'
    out = (ROOT/'experiments/validation' if repeat else root)/(stamp()+'__road090__dual4104__v01')
    out.mkdir(parents=True)
    for name,rows in [('summary',table),('criteria',criteria),('switch',events),('local',local),
                      ('gains',gains),('centers',detail)]:
        write(out,name+'.csv',rows)
    np.savez_compressed(out/'decisions.npz',**arrays)
    dump(out/'config.json',dict(k=k,cases=CASES,numpy=np.__version__,backend='numpy CPU',seed=None,
        interval_ms=[26,104],wait_ms=416,tau_ms=104,noise=NOISE,policies=POLICIES,
        units='yaw deg/s, heading deg, vz m/s, local native px/step',
        pick='True=phase, False=energy, ties energy; invalid sites have zero support',
        margin='positive favors phase; evidence suffix em/pm match, eo/po opponent',
        scope='local masks scoring only; both windows use paired archived outputs'))
    cmd = 'python -B tools/run_dual_4104.py --short '+short.name
    if repeat:
        prev = root/repeat
        names = [x.name for x in out.iterdir()]
        checks = load(prev/'checksums.json')
        if set(names)!=set(checks)-{'artifact.json'}:
            raise ValueError('inconsistent file list')
        for n in names:
            if sha(out/n)!=checks[n] or sha(prev/n)!=checks[n]:
                raise ValueError(n)
        dump(out/'repeat.json',dict(identical=names,source=repeat))
        parents.append(repeat)
        files.append(prev/'checksums.json')
        cmd += ' --repeat '+repeat
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in (
        'prototypes/mt_dual_4104.py','prototypes/mt_local_4103.py','prototypes/v1_phase_4103.py',
        'recover_mt_4103.py','run_mt_local_4103.py','score_phase_4103.py','run_compete_4102.py',
        'prototypes/intervene_4103.py','prototypes/mstd_radial_4102.py','prototypes/mstd_support_4102.py',
        'prototypes/mstd_speed_4102.py','prototypes/mstd_compete_4102.py','prototypes/planar_motion_v01.py',
        'stage48_v01.py','score_stage48_v01.py','localize_4101.py','airsim_depth_common_v01.py')])
    register(out,'validation' if repeat else 'comparison',parents,
             {p.relative_to(ROOT).as_posix():sha(p) for p in files},cmd)
    print(out)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--short',default=short_archive.name)
    parser.add_argument('--repeat')
    args = parser.parse_args()
    if any(Path(x).name!=x for x in (args.short,args.repeat) if x):
        parser.error('expected plain IDs')
    main(short_archive.parent/args.short,args.repeat)
