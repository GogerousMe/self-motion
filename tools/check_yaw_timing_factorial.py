"""Predefined2x2x2 timing diagnosis on failed holdout, not model acceptance."""
import sys,itertools,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from diagnostic_rotation_adapter import compensate,filtered_observation,image_displacement,rotational_displacement
from prototypes.rotation_constrained_mt_v02 import compensate as frozen_compensate
from run_rotation_constrained_mt import mst_model,step
from run_airsim_rotation_baseline import load,read_rows,score
from analyze_airsim_baseline import array
from run_mt_spatial_controls import register_run
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
from mstd.readout import heading_readout
RUN='experiments/validation/20261128_205641_354__airsim_road090_yaw_holdout_baseline_320x96_f000900__py_rate_cuda__r01'
OBS='experiments/validation/20261129_140522__holdout_image_yaw4_v03__opencv_cpu__r01'
PARENT='experiments/validation/20261129_140752__holdout_estimated_rotation_mt_scale_v02__numpy_cpu__r01'

def observation(rows,q,history,interval,cfg):
    def get(j):
        if j<0:return None
        return filtered_observation(rows,j,cfg) if history else rows[j]
    a=get(q)
    if not interval or a is None or not a['valid']:return a
    b=get(q+1)
    if b is None or not b['valid']:return a
    result=dict(a,yaw_rate_deg_s=(a['yaw_rate_deg_s']+b['yaw_rate_deg_s'])/2,method='rotation_only' if a.get('method')==b.get('method')=='rotation_only' else 'essential')
    spans=[x.get('jackknife_span_deg') for x in [a,b] if x.get('jackknife_span_deg') is not None]
    if spans:result['jackknife_span_deg']=max(spans)
    return result

def main():
    import cv2;cv2.setNumThreads(1)
    run=ROOT/RUN;plan=load(run/'plan.json');bundle=ROOT/plan['bundle'];k=plan['intrinsics'];cfg=load(ROOT/'configs/prototypes/rotation_constrained_mt_v02.json');contract=load(bundle/'manifest.json')['frozen_contract']
    for group in ['neural_files','neural_source_sha256','observer_adapter_sha256']:assert all(file_sha256(ROOT/f)==h for f,h in contract[group].items())
    variants={f'h{h}_r{r}_s{s}':(h,r,s) for h,r,s in itertools.product([0,1],repeat=3)}
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__yaw_timing_factorial__numpy_cpu__r01');out.mkdir(parents=True,exist_ok=False);dump_json(out/'plan.json',dict(variants=variants,factors=dict(h='0 raw /1 existing median',r='0 center rate /1 average estimated rate for c..c+1',s='0 forward c->c+1 /1 symmetric(c->c+1 minus c->c-1)/2 at c'),causal=True,max_observer_index='p-1 <=p',GT_for_scoring_only=True,not_independent_acceptance=True));results=[];phases=[];replay=[]
    for c in plan['cases']:
        name=c['name'];v=array(run/name,'mt_vectors');prob=array(run/name,'heading_weighting_confidence');old=read_rows(run/name/'estimates.jsonl');truth=read_rows(bundle/c['truth']);rows=[{key:r[key] for key in ['frame','valid','yaw_rate_deg_s','duration_s','jackknife_span_deg','method'] if key in r} for r in load(ROOT/OBS/(name+'__observations.json'))];images=np.memmap(bundle/c['dat'],dtype='u1',offset=25,mode='r',shape=(100,96,320));config=load(run/name/'model_config.json');models={key:mst_model(320,96,k,config) for key in variants};records={key:[] for key in variants};instants={key:[] for key in variants};diagnostics={key:[] for key in variants};cache={}
        for p in range(100):
            center=max(0,p-4);q=p-2
            if center not in cache:
                f,valid=image_displacement(np.array(images[center]),np.array(images[center+1]),cfg)
                if center>0:b,bvalid=image_displacement(np.array(images[center]),np.array(images[center-1]),cfg)
                else:b,bvalid=-f,valid
                cache[center]=(f,valid,(f-b)/2,valid&bvalid)
            f,valid,symmetric,svalid=cache[center]
            for key,(history,interval,scale) in variants.items():
                obs=observation(rows,q,history,interval,cfg);flow,mask=(symmetric,svalid) if scale else (f,valid);rot=None
                if scale and obs is not None and obs['valid']:
                    yy,xx=np.indices((96,320));x=(xx-k['cx_px'])/k['fx_px'];y=(yy-k['cy_px'])/k['fy_px'];w=np.deg2rad(obs['yaw_rate_deg_s'])*.104;rot=np.stack((-k['fx_px']*(1+x*x)*w,-k['fy_px']*x*y*w)).astype('f4')
                corrected,d=compensate(v[p],prob[p],flow,mask,k,obs,cfg,rotation_pixels=rot)
                if key=='h1_r0_s0':
                    check,dd=frozen_compensate(v[p],prob[p],flow,mask,k,obs,cfg);assert np.array_equal(check,corrected) and dd==d
                state=step(models[key],corrected,prob[p],old[p]['mt_evidence'],v[p],p,d['rotation_dominant']);records[key].append(state);diagnostics[key].append(d)
                instant=heading_readout(state['template_scores'],models[key].centers,models[key].spec,int(np.argmax(state['template_scores'])),True,models[key].readout_config)['alpha_x_deg'];instants[key].append(instant)
        expected=load(ROOT/PARENT/(name+'__mt_compensated.json'));error=max(abs(a['candidate_alpha_x_deg']-b['candidate_alpha_x_deg']) for a,b in zip(records['h1_r0_s0'],expected));assert error<1e-6;replay.append(dict(case=name,max_candidate_error=error))
        for key,rr in records.items():
            metrics=score(rr,truth,c['phase']);results.append(dict(case=name,variant=key,metrics=metrics,applied=sum(d['applied'] for d in diagnostics[key][20:])))
            for label,lo,hi in [('start',20,30),('reverse',50,60),('after_reverse',61,64),('stop',80,90)]:
                ids=list(range(lo,hi+1));moving=metrics['translation_heading_defined'];gt=np.array([truth[max(0,i-4)]['expected_heading_deg'] for i in ids],float) if moving else None
                phases.append(dict(case=name,variant=key,window=label,center_mae=float(np.mean([abs(rr[i]['candidate_alpha_x_deg']-truth[max(0,i-4)]['expected_heading_deg']) for i in ids])) if moving else None,instant_mae=float(np.abs(np.array(instants[key])[ids]-gt).mean()) if moving else None,published=sum(rr[i]['bearing_valid'] for i in ids),frames=len(ids)))
            dump_json(out/(name+'__'+key+'.json'),rr)
        v._mmap.close();prob._mmap.close();images._mmap.close();print('CASE',name,[(x['variant'],x['metrics']['center_candidate_mae_deg']) for x in results if x['case']==name],flush=True)
    dump_json(out/'per_condition.json',results);dump_json(out/'phase_metrics.json',phases);dump_json(out/'replay_verification.json',replay);shutil.copy2(__file__,out/'runner_snapshot.py');shutil.copy2(Path(__file__).with_name('diagnostic_rotation_adapter.py'),out/'adapter_snapshot.py');dump_json(out/'completion.json',dict(complete=True,model_changed=False,holdout_reclassified_as_development=True))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(RUN).name,Path(OBS).name,Path(PARENT).name],stimulus_ids=[],input_paths=[RUN,OBS,PARENT],input_sha256=file_sha256(run/'plan.json'),notes='Fixed2x2x2 timing diagnosis, no weight/threshold change, no optimal-delay GT search; failed holdout now development diagnostic, not new acceptance.'));print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
