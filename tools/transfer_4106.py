"""Frozen paired transfer evaluation. No road-specific fitting."""
from run_separate_4105 import (ROOT,np,Path,load,dump,sha,stamp,register,write,CASES,ROWS,CASE_INDEX,
    pred as old_depth,estimate,route,xy,crossed,yaw,groups)
from diagnose_4106 import REF,delays,STARTS
from recover_mt_4103 import solve,solver,moments
from check_mt_quality_4103 import quality_pool
from prototypes.v1_phase_4103 import sample,constraints
from prototypes.mt_dual_4104 import phase_guard,evidence,compete
from stage48_v01 import DATA,MODELS,SMOKE,FX
from collect_continuous_v01 import plan
from replay_continuous_v01 import truth
import csv,json,io,zipfile,hashlib

NEW = ROOT/'exports/20261227_200949_034763__road180_continuous__v01'
DEPTH = ROOT/'exports/20261227_201651_998039__road180_stage4106_metric3d_full__v01'
POINTS = xy[:,4]
def verify(folder,hashes):
    for name,h in load(folder/'checksums.json').items():
        path = folder/name
        if sha(path)!=h:
            raise ValueError(path)
        hashes[path.relative_to(ROOT).as_posix()] = h
    a = load(folder/'artifact.json')
    if a['id']!=folder.name or a['status']!='completed':
        raise ValueError(folder)
    return a

def depth(folder,h):
    with np.load(folder/'full.npz') as f,np.load(folder/'smoke.npz') as s:
        for a,order in [(f,ROWS),(s,SMOKE)]:
            np.testing.assert_array_equal(a['rows'],order)
            np.testing.assert_array_equal(a['cases'],CASES)
            if (str(a['capture_sha256'])!=h or str(a['state_sha256'])!=MODELS['metric3d']
                    or str(a['unit'])!='m' or float(a['fx_px'])!=FX):
                raise ValueError('metric identity')
        z = f['depth']
        if z.shape!=(2269,48,160) or not (np.isfinite(z)&(z>0)).all():
            raise ValueError('depth data')
        check = z[[ROWS.index(r) for r in SMOKE]]
        np.testing.assert_allclose(check,s['depth'],atol=1e-5,rtol=1e-4)
        return z[:,POINTS[:,1],POINTS[:,0]],float(abs(check-s['depth']).max())

def measures(gray,t,f,branch):
    long = branch=='long'
    step,scale = (4,.052) if long else (1,.026)
    z = sample(gray,xy,step)
    jp,power,wrap = constraints(z,step,t)
    je = np.stack([moments(x,solver())[0] for x in f[branch+'_rates']])
    if long:
        e,p = quality_pool(je)[:2],quality_pool(jp)[:2]
    else:
        e = f['short_flow'],f['short_q']
        u,q,ok = solve(jp.mean(2))
        p = u/.026,q*ok
    g = phase_guard(z[...,0].astype('c8').astype(complex),t,step,
                    power.astype('f4').astype(float),wrap.astype('f4').astype(float))
    ev = evidence(e[0]*scale,p[0]*scale,je,jp,g)
    pairs = dict(energy=e)
    for tag in ('full','peer'):
        pick,_ = compete(e[1],p[1],ev,tag)
        pairs[tag] = route(e,p,pick)
    return pairs

def run(angle,folder,metric,hashes):
    art = verify(folder,hashes)
    ma = verify(metric,hashes)
    c,r = art['parent_run_ids']
    if ma['parent_run_ids']!=[c,r]:
        raise ValueError('metric parents')
    z,delta = depth(metric,load(folder/'checksums.json')['capture.zip'])
    values,refs,targets = {},[],[]
    with zipfile.ZipFile(folder/'capture.zip') as a,zipfile.ZipFile(folder/'results.zip') as b:
        def read(archive,key):
            return json.loads(archive.read(key))
        for arc,parent in [(a,c),(b,r)]:
            if hashlib.sha256(arc.read(parent+'/checksums.json')).hexdigest()!=art['input_sha256'][
                    'experiments/validation/'+parent+'/checksums.json']:
                raise ValueError(parent)
        if (read(a,c+'/road.json')['route']['road_yaw_deg']!=angle or read(a,c+'/plan.json')!=plan()
                or not read(a,c+'/restore.json')['ok']):
            raise ValueError('trajectory')
        cfg = read(b,r+'/config.json')
        k = cfg['intrinsics']
        np.testing.assert_allclose([k['fx_px'],k['fy_px'],k['cx_px'],k['cy_px']],[FX/4,FX/4,79.5,23.5])
        log = list(csv.DictReader(io.StringIO(b.read(r+'/continuous.csv').decode('utf-8-sig'))))
        if [(row['sequence'],int(row['center_ms'])) for row in log]!=[(CASES[i],26*t) for i,t in ROWS]:
            raise ValueError('center alignment')
        for i,case in enumerate(CASES):
            ts = np.asarray(ROWS)[CASE_INDEX==i,1]
            rows = read(a,c+'/'+case+'/rows.json')
            np.testing.assert_allclose([row['sequence_time_s'] for row in rows],np.arange(len(ts)+32)*.026)
            targets.extend(truth(rows,t) for t in ts)
            with np.load(io.BytesIO(b.read(r+'/'+case+'_input.npz'))) as d,np.load(io.BytesIO(b.read(r+'/'+case+'.npz'))) as f:
                np.testing.assert_array_equal(d['times_ms'],np.arange(len(rows))*26)
                np.testing.assert_array_equal(f['center_index'],ts)
                refs.append(d['depth_m'][ts[:,None],POINTS[:,1],POINTS[:,0]])
                for branch in ['short','long']:
                    pairs = measures(d['gray'],ts,f,branch)
                    for name,(v,w) in pairs.items():
                        values.setdefault((branch,name),[]).append((v,w))
            print(angle,case,flush=True)
    np.testing.assert_allclose(targets,[[float(row['omega_gt']),float(row['vz_gt'])] for row in log],atol=1e-8)
    gt,vgt = np.array(targets).T
    outputs = dict(frame=np.array(ROWS),omega_gt=gt,vz_gt=vgt,metric_depth=z,reference_depth=np.concatenate(refs))
    for branch in ('long','short'):
        long = branch=='long'
        pairs = {n:tuple(map(np.concatenate,zip(*parts))) for (key,n),parts in values.items() if key==branch}
        for v,q,flow,w in crossed(pairs,long):
            name = {(x,x):x for x in ('energy','full')}
            name['peer','energy' if long else 'full'] = 'candidate'
            if (v,q) not in name:
                continue
            tag = name[v,q]
            outputs[tag+'_'+branch+'_flow'] = flow
            outputs[tag+'_'+branch+'_support'] = w
            if long:
                outputs[tag+'_yaw'] = yaw(flow,w,k)
            else:
                for src in ('metric','reference'):
                    result = estimate(flow,w,POINTS,k,outputs[src+'_depth'],.026,meters_per_unit=1.)
                    if not result['valid'].all():
                        raise ValueError('invalid center')
                    outputs[tag+'_'+src] = result['vz_m_s']
    if angle==90:
        with np.load(REF/'readouts.npz') as f:
            for tag in ('energy','full','candidate'):
                for axis,ref in [('yaw','peer_energy_yaw'),('metric','peer_full_vz')]:
                    np.testing.assert_allclose(outputs[tag+'_'+axis],f[ref if tag=='candidate' else
                        tag+'_'+tag+'_'+ref.split('_')[-1]],rtol=0,atol=1e-8)
    return outputs,delta

def main():
    hashes,meta,signals,table,events = {},{}, {},[],[]
    verify(REF,hashes)
    for angle,folder,metric in [(180,NEW,DEPTH),(90,ROOT/'exports'/DATA,old_depth)]:
        data,delta = run(angle,folder,metric,hashes)
        signals.update({str(angle)+'_'+n:v for n,v in data.items()})
        meta[angle] = dict(smoke_max_m=delta,missing_sites=int((data['candidate_short_support']==0).sum()))
        gt = data['omega_gt']
        for tag in ('energy','full','candidate'):
            w = data[tag+'_yaw']
            for start,end,target in zip(STARTS,[100,140,200,225],[-1,0,1,0]):
                i = ROWS.index((12,start))
                np.testing.assert_allclose(gt[i:i+end-start],target,atol=.01)
                first,stable,hits = delays(w[i:i+end-start],target)
                events.append(dict(road=angle,model=tag,start=start,n=end-start,first=first,stable=stable,hits=hits))
            for group,m in groups().items():
                row = dict(road=angle,model=tag,group=group,n=m.sum(),
                    alarms=(m&(abs(gt)<.01)&(abs(w)>=.3)).sum(),turn_n=(m&(abs(gt)>=.01)).sum(),
                    hits=(m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)).sum())
                for key in ('yaw','metric','reference'):
                    err = (data[tag+'_'+key]-(gt if key=='yaw' else data['vz_gt']))[m]
                    if not np.isfinite(err).all():
                        raise ValueError(key)
                    row[key+'_mae'],row[key+'_bias'],row[key+'_p95'] = abs(err).mean(),err.mean(),np.percentile(abs(err),95)
                table.append(row)
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090_road180__transfer4106__v01')
    out.mkdir()
    write(out,'summary.csv',table)
    write(out,'events.csv',events)
    np.savez_compressed(out/'traces.npz',**signals)
    dump(out/'config.json',dict(backend='numpy CPU '+np.__version__,seed=None,cases=CASES,info=meta,
        units='yaw deg/s, Vz m/s, depth m, latency ms',step_ms=[104,26],wait_ms=416,
        candidate='peer/energy yaw, peer/full speed',grid=POINTS.tolist(),comparison='same protocol different roads'))
    for name in ['transfer_4106.py','diagnose_4106.py','run_separate_4105.py','check_mt_quality_4103.py',
                 'recover_mt_4103.py','stage48_v01.py','replay_continuous_v01.py','collect_continuous_v01.py',
                 'prototypes/mt_dual_4104.py','prototypes/v1_phase_4103.py','prototypes/planar_motion_v01.py',
                 'prototypes/intervene_4103.py','prototypes/mstd_support_4102.py','prototypes/mstd_speed_4102.py',
                 'prototypes/mstd_radial_4102.py','prototypes/mt_local_4103.py']:
        hashes['tools/'+name] = sha(ROOT/'tools'/name)
    register(out,'comparison',[NEW.name,DEPTH.name,DATA,old_depth.name,REF.name],hashes,
             'python -B tools/transfer_4106.py | frozen 4.10.5; paired reference and Metric3D')
    print(out,meta)

if __name__=='__main__':
    main()
