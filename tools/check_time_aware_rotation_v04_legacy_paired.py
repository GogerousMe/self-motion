"""V04 development-only legacy regression; adapted unchanged v02 harness; no independent acceptance."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from prototypes.time_aware_rotation_v04 import estimate_at,symmetric_rotation_pixels
from prototypes.time_aware_rotation_v02 import estimate_at as estimate_v02
from diagnostic_rotation_adapter import compensate,filtered_observation,image_displacement
from run_rotation_constrained_mt import mst_model,step
from run_airsim_rotation_baseline import load,read_rows,score
from analyze_airsim_baseline import array
from run_mt_spatial_controls import register_run
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
from check_yaw_timing_factorial import RUN,OBS,PARENT

def controls(cfg,oldcfg):
    results=[];dt=.104;n=180
    functions={'steady':lambda t:np.zeros_like(t)+1.,'acceleration':lambda t:.15*t-1.,'smooth_reversal':lambda t:2*np.sin(t*1.3),'start_stop':lambda t:np.where((t>=4)&(t<10),1.5,0.)}
    for seed in [81011,81012,81013]:
        for name,fn in functions.items():
            for mode in ['clean','noise_missing_outlier']:
                rng=np.random.default_rng(seed);rows=[]
                for i in range(n):
                    samples=np.linspace((i-4)*dt,i*dt,101);value=float(np.trapezoid(fn(samples),samples)/(4*dt))
                    valid=i>=4
                    if mode!='clean':
                        value+=rng.normal(0,.08)
                        if rng.random()<.04:value+=rng.choice([-1,1])*.7
                        valid=valid and rng.random()>=.1
                    rows.append(dict(frame=i,valid=valid,yaw_rate_deg_s=value,duration_s=4*dt,jackknife_span_deg=.04,method='essential'))
                for method in ['frozen_median','time_aware']:
                    errors=[];predictions=[]
                    for p in range(20,n):
                        r=filtered_observation(rows,p-2,oldcfg) if method=='frozen_median' else estimate_at(rows,p,p-4,cfg)
                        pred=r['yaw_rate_deg_s'] if r is not None and r['valid'] else None;predictions.append(pred)
                        if pred is not None:errors.append(abs(pred-float(fn(np.array((p-4)*dt)))))
                    results.append(dict(seed=seed,trajectory=name,condition=mode,method=method,mae_deg_s=float(np.mean(errors)),p95_deg_s=float(np.percentile(errors,95)),valid=len(errors),total=n-20,predictions=predictions))
    return results

def main():
    import cv2;cv2.setNumThreads(1)
    cfg=load(ROOT/'configs/prototypes/time_aware_rotation_v04.json');oldcfg=load(ROOT/'configs/prototypes/rotation_constrained_mt_v02.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__time_aware_rotation_v04_legacy_paired__numpy_cpu__r01');out.mkdir(parents=True,exist_ok=False)
    synthetic=controls(cfg,oldcfg);dump_json(out/'trajectory_controls.json',synthetic)
    print('TRAJECTORY_CONTROLS',[(name,method,round(np.mean([r['mae_deg_s'] for r in synthetic if r['trajectory']==name and r['method']==method and r['condition']=='noise_missing_outlier']),4)) for name in ['steady','acceleration','smooth_reversal','start_stop'] for method in ['frozen_median','time_aware']],flush=True)
    run=ROOT/RUN;plan=load(run/'plan.json');bundle=ROOT/plan['bundle'];k=plan['intrinsics'];contract=load(bundle/'manifest.json')['frozen_contract']
    for group in ['neural_files','neural_source_sha256','observer_adapter_sha256']:assert all(file_sha256(ROOT/f)==h for f,h in contract[group].items())
    dump_json(out/'plan.json',dict(candidate_config=cfg,frozen_config=oldcfg,neural_run=RUN,observer_run=OBS,parent_compensation=PARENT,GT_for_scoring_only=True,not_independent_acceptance=True,target_frame='p-4',last_available_observer='p-1',control_seeds=[81011,81012,81013],parameters_selected_before_regression=True,reference_variant='frozen label now means time_aware_v02; not the old median reference',legacy_median_reference_replay_verified=False))
    results=[];phases=[];replays=[]
    yy,xx=np.indices((96,320));x=(xx-k['cx_px'])/k['fx_px'];y=(yy-k['cy_px'])/k['fy_px']
    for c in plan['cases']:
        name=c['name'];v=array(run/name,'mt_vectors');prob=array(run/name,'heading_weighting_confidence');old=read_rows(run/name/'estimates.jsonl');truth=read_rows(bundle/c['truth']);rows=[{key:r[key] for key in ['frame','valid','yaw_rate_deg_s','duration_s','jackknife_span_deg','method'] if key in r} for r in load(ROOT/OBS/(name+'__observations.json'))];images=np.memmap(bundle/c['dat'],dtype='u1',offset=25,mode='r',shape=(100,96,320));config=load(run/name/'model_config.json');models={key:mst_model(320,96,k,config) for key in ['frozen','time_aware']};records={key:[] for key in models};diagnostics={key:[] for key in models};observations=[];cache={}
        for p in range(100):
            center=max(0,p-4)
            if center not in cache:
                f,valid=image_displacement(np.array(images[center]),np.array(images[center+1]),oldcfg)
                if center>0:b,bvalid=image_displacement(np.array(images[center]),np.array(images[center-1]),oldcfg)
                else:b,bvalid=-f,valid
                cache[center]=(f,valid,(f-b)/2,valid&bvalid)
            f,valid,symmetric,svalid=cache[center]
            for key in models:
                obs=estimate_v02(rows,p,center,cfg) if key=='frozen' else estimate_at(rows,p,center,cfg)
                flow,mask=symmetric,svalid;rot=symmetric_rotation_pixels(320,96,k,obs,104) if obs['valid'] else None
                if key=='time_aware':
                    observations.append(obs)
                    if obs['valid']:
                        rot=symmetric_rotation_pixels(320,96,k,obs,104)
                corrected,d=compensate(v[p],prob[p],flow,mask,k,obs,oldcfg,rotation_pixels=rot)
                state=step(models[key],corrected,prob[p],old[p]['mt_evidence'],v[p],p,d['rotation_dominant']);records[key].append(state);diagnostics[key].append(d)
        # Direct v02/v04 pairing in this runtime; not a claim of old median-reference replay equivalence.
        assert all(r['frame']==i for i,r in enumerate(records['frozen']))
        replays.append(dict(case=name,comparison='v02 vs v04 in same runtime; old frozen-median replay NOT verified'))
        for key,rr in records.items():
            metrics=score(rr,truth,c['phase']);results.append(dict(case=name,variant=key,metrics=metrics,applied=sum(d['applied'] for d in diagnostics[key][20:])))
            for label,lo,hi in [('start',20,30),('reverse',50,60),('after_reverse',61,64),('stop',80,90)]:
                ids=list(range(lo,hi+1));moving=metrics['translation_heading_defined'];phases.append(dict(case=name,variant=key,window=label,center_mae=float(np.mean([abs(rr[i]['candidate_alpha_x_deg']-truth[max(0,i-4)]['expected_heading_deg']) for i in ids])) if moving else None,published=sum(rr[i]['bearing_valid'] for i in ids),frames=len(ids)))
            dump_json(out/(name+'__'+key+'.json'),rr);dump_json(out/(name+'__'+key+'__diagnostics.json'),diagnostics[key])
        dump_json(out/(name+'__time_aware_observations.json'),observations)
        v._mmap.close();prob._mmap.close();images._mmap.close();print('CASE',name,[(r['variant'],r['metrics']['center_candidate_mae_deg']) for r in results if r['case']==name],flush=True)
    dump_json(out/'per_condition.json',results);dump_json(out/'phase_metrics.json',phases);dump_json(out/'replay_verification.json',replays)
    for path in [Path(__file__),ROOT/'tools/prototypes/time_aware_rotation_v04.py',ROOT/'configs/prototypes/time_aware_rotation_v04.json']:shutil.copy2(path,out/path.name)
    dump_json(out/'completion.json',dict(complete=True,production_changed=False,independent_heading_acceptance=False))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(RUN).name,Path(OBS).name,Path(PARENT).name],stimulus_ids=[],input_paths=[RUN,OBS,PARENT],input_sha256=file_sha256(run/'plan.json'),notes='Development only: same-runtime v02/v04 pairing on nine legacy conditions; frozen label means v02. Does not verify old median-reference replay. No changed neural weights or publication gates.'));print('OUTPUT',out,flush=True)
if __name__=='__main__':main()

