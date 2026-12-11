"""Development paired replay: change only saved image observer, keep timing v02."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import Counter
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from time_interface_acceptance import load,verify_freeze,paired_case,PROTOCOL
from prototypes.time_aware_rotation_v02 import estimate_at,symmetric_rotation_pixels
from prototypes.rotation_constrained_mt_v02 import image_displacement
from diagnostic_rotation_adapter import compensate
from run_rotation_constrained_mt import mst_model,step
from run_airsim_rotation_baseline import read_rows
from analyze_airsim_baseline import array
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def main():
    cv2.setNumThreads(1);verify_freeze();parent=Path(sys.argv[1]).resolve();observer=Path(sys.argv[2]).resolve();parent.relative_to(ROOT);observer.relative_to(ROOT)
    assert load(observer/'completion.json')['complete'];op=load(observer/'plan.json')
    for f,h in op['files_sha256'].items():assert file_sha256(ROOT/f)==h,('Changed observer source',f)
    pp=load(parent/'plan.json');run=ROOT/pp['neural_run'];plan=load(run/'plan.json');bundle=ROOT/plan['bundle'];manifest=load(bundle/'manifest.json');assert file_sha256(bundle/'manifest.json')==plan['manifest_sha256'];assert op['source_capture']==pp['source_capture'];specs={c['name']:c for c in manifest['motion_config']['cases']};cfg=load(ROOT/'configs/prototypes/time_aware_rotation_v02.json');base=load(ROOT/'configs/prototypes/rotation_constrained_mt_v02.json');protocol=load(ROOT/PROTOCOL)
    for f,h in {**plan['source_hashes'],**plan['frozen_weights']}.items():assert file_sha256(ROOT/f)==h,f
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__chain_observer_v02_development__numpy_cpu__r01');out.mkdir(exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[parent.name,observer.name,run.name],stimulus_ids=[c['stimulus_id'] for c in plan['cases']],input_paths=[parent.relative_to(ROOT).as_posix(),observer.relative_to(ROOT).as_posix(),run.relative_to(ROOT).as_posix()],input_sha256=file_sha256(observer/'summary.json'),notes='Development only: saved chain observer plus unchanged v02 timing; same native neural response, flow, weights, magnitude/reliability, MSTd and gates. Fallback included. No independent acceptance.')
    (out/'plan.json').write_text(json.dumps(dict(development_only=True,neural_run=pp['neural_run'],parent_baseline=parent.relative_to(ROOT).as_posix(),observer_run=observer.relative_to(ROOT).as_posix(),timing_config=cfg,adapter_config=base,protocol=protocol,GT_inference=False,normal_entry_integrated=False,files_sha256={f:file_sha256(ROOT/f) for f in ['tools/replay_chain_observer_v02.py','tools/prototypes/image_relative_yaw_chain_v01.py','tools/prototypes/time_aware_rotation_v02.py']}),indent=2),encoding='utf-8');shutil.copy2(__file__,out/'runner_snapshot.py');results=[];original=[];replays=[]
    try:
        for c in plan['cases']:
            name=c['name'];obs=load(observer/(name+'__observations.json'));assert len(obs)==100 and [r['frame'] for r in obs]==list(range(100));whitelist=[{k:r[k] for k in ['frame','valid','yaw_rate_deg_s','duration_s','jackknife_span_deg','method'] if k in r} for r in obs];folder=run/name;mc=load(folder/'model_config.json');report=load(folder/'model_report.json');assert report['complete'] and report['frames']==100 and report['input']['stimulus_sha256']==c['sha256'];assert file_sha256(bundle/c['dat'])==c['sha256'] and file_sha256(bundle/c['truth'])==c['truth_sha256'];old=read_rows(folder/'estimates.jsonl');assert [r['frame'] for r in old]==list(range(100));truth=read_rows(bundle/c['truth']);v=array(folder,'mt_vectors');prob=array(folder,'heading_weighting_confidence');dat=np.memmap(bundle/c['dat'],dtype='u1',offset=25,mode='r',shape=(100,96,320));model=mst_model(320,96,plan['intrinsics'],mc);uncomp=mst_model(320,96,plan['intrinsics'],mc);rows=[];unrows=[];diags=[];cache={}
            try:
                for i in range(100):
                    center=max(0,i-4)
                    if center not in cache:
                        f,fm=image_displacement(np.array(dat[center]),np.array(dat[center+1]),base);b,bm=image_displacement(np.array(dat[center]),np.array(dat[center-1]),base) if center else (-f,fm);cache[center]=((f-b)/2,fm&bm)
                    flow,mask=cache[center];o=estimate_at(whitelist,i,center,cfg);rot=symmetric_rotation_pixels(320,96,plan['intrinsics'],o,104) if o['valid'] else None;vec,d=compensate(v[i],prob[i],flow,mask,plan['intrinsics'],o,base,rotation_pixels=rot);rows.append(step(model,vec,prob[i],old[i]['mt_evidence'],v[i],i,d['rotation_dominant']));unrows.append(step(uncomp,v[i],prob[i],old[i]['mt_evidence'],v[i],i,False));diags.append(dict(frame=i,center_frame=center,candidate_observation=o,candidate=d))
                diff=max(abs(a['candidate_alpha_x_deg']-b['candidate_alpha_x_deg']) for a,b in zip(unrows,old));assert diff<.001 and all(a['bearing_valid']==b['bearing_valid'] for a,b in zip(unrows,old));replays.append(dict(case=name,uncompensated_max_difference_deg=diff,validity_identical=True))
            finally:v._mmap.close();prob._mmap.close();dat._mmap.close()
            for suffix,value in [('candidate',rows),('diagnostics',diags)]: (out/(name+'__'+suffix+'.json')).write_text(json.dumps(value,indent=2),encoding='utf-8')
            r=paired_case(load(parent/(name+'__candidate.json')),rows,truth,specs[name],protocol);r['rotation_unavailable_scored']=sum(not d['candidate_observation']['valid'] for d in diags[20:]);r['adapter_reasons_scored']=dict(Counter(d['candidate']['reason'] for d in diags[20:]));results.append(r);original.append(paired_case(load(parent/(name+'__reference.json')),rows,truth,specs[name],protocol))
            for fn,value in [('per_condition.json',results),('original_reference_checks.json',original),('replay_verification.json',replays)]: (out/fn).write_text(json.dumps(value,indent=2),encoding='utf-8')
            print('DEVELOPMENT',name,r['passed'],r['checks'],flush=True)
        varied=[r for r in original if specs[r['case']]['profile']=='waveform' and r['moving']];a=np.mean([r['versions']['reference']['whole']['current_candidate_mae_deg'] for r in varied]);b=np.mean([r['versions']['candidate']['whole']['current_candidate_mae_deg'] for r in varied]);ratio=float(b/a);observer_summary=load(observer/'summary.json');observer_ok=all(r['chain']['valid']>=76 and r['chain']['mae']<=.2 and r['chain']['p95']<=.5 and (r['chain']['sign_correct'] is None or r['chain']['sign_correct']>=.95) for r in observer_summary)
        decision=dict(development_only=True,independent_acceptance=False,all_v02_paired_checks=all(r['passed'] for r in results),all_original_reference_checks=all(r['passed'] for r in original),observer_checks=observer_ok,dynamic_current_ratio_to_original_reference=ratio,dynamic_improvement=ratio<=protocol['paired_dynamic_current_mae_ratio_max'],normal_entry_integrated=False)
        (out/'development_decision.json').write_text(json.dumps(decision,indent=2),encoding='utf-8');verify_freeze();artifact['status']='completed';(out/'completion.json').write_text(json.dumps(dict(complete=True,development_only=True,independent_acceptance=False)),encoding='utf-8')
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
