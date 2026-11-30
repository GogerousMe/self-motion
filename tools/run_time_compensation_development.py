"""V02 development baseline replay; frozen reference versus v02; GT strictly for scoring."""
import argparse,sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from time_interface_acceptance import load,verify_freeze,paired_case,PROTOCOL,FREEZE
from prototypes.time_aware_rotation_v02 import estimate_at,symmetric_rotation_pixels
from prototypes.rotation_constrained_mt_v02 import compensate as reference_compensate,filtered_observation,image_displacement
from diagnostic_rotation_adapter import compensate as candidate_compensate
from prototypes.image_relative_yaw_v03 import estimate
from run_holdout_yaw_observer import truth_delta
from run_rotation_constrained_mt import mst_model,step
from run_airsim_rotation_baseline import read_rows
from prepare_airsim_heading_stimuli import intrinsics_from_projection,verify_checksums
from analyze_airsim_baseline import array
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',choices=['v02'],default='v02');p.add_argument('--run',type=Path,required=True);p.add_argument('--capture',type=Path,required=True);p.add_argument('--plan-only',action='store_true');args=p.parse_args()
    import cv2;cv2.setNumThreads(1)
    contract=verify_freeze();protocol=load(ROOT/PROTOCOL);run=args.run.resolve();capture=args.capture.resolve();run.relative_to(ROOT);capture.relative_to(ROOT)
    plan=load(run/'plan.json');bundle=ROOT/plan['bundle'];manifest=load(bundle/'manifest.json')
    if file_sha256(capture/'frozen_time_interface.json')!=file_sha256(ROOT/FREEZE):raise ValueError('Capture freeze mismatch')
    if not load(run/'completion.json')['complete'] or not load(capture/'completion.json')['complete'] or not load(capture/'restore.json')['ok']:raise ValueError('Require complete recording and restored capture')
    if (ROOT/manifest['source_capture']).resolve()!=capture or manifest['schema']!='airsim-time-acceptance-stimulus-suite-v1':raise ValueError('Wrong capture/bundle pairing')
    if file_sha256(bundle/'manifest.json')!=plan['manifest_sha256']:raise ValueError('Manifest checksum mismatch')
    if [c['name'] for c in plan['cases']]!=[c['name'] for c in manifest['conditions']]:raise ValueError('All eleven conditions required; no subset acceptance')
    for f,h in {**plan['source_hashes'],**plan['frozen_weights']}.items():
        if file_sha256(ROOT/f)!=h:raise ValueError('Neural source/weight changed: '+f)
    audit=dict(neural_run=run.relative_to(ROOT).as_posix(),source_capture=capture.relative_to(ROOT).as_posix(),cases=len(plan['cases']),protocol_sha256=file_sha256(ROOT/PROTOCOL),freeze_sha256=file_sha256(ROOT/FREEZE),GT_inference=False,source_files_verified=None,normal_entry_integrated=False,acceptance=False,development_only=True)
    if args.plan_only:print(json.dumps(audit,indent=2));return
    audit['source_files_verified']=verify_checksums(capture)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__time_interface_v02_development_replay__numpy_cpu__r01');out.mkdir(parents=True,exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[run.name,capture.name],stimulus_ids=[c['stimulus_id'] for c in plan['cases']],input_paths=[audit['neural_run'],audit['source_capture'],PROTOCOL,FREEZE],input_sha256=file_sha256(run/'plan.json'),notes='Development baseline replay using predeclared timing-interface criteria; not independent acceptance; no adaptation; center/current short phases and spikes; geometry-aided compensation, not neural-only yaw.')
    dump_json(out/'artifact.json',artifact);dump_json(out/'completion.json',dict(complete=False));dump_json(out/'plan.json',dict(audit,protocol=protocol,frozen_contract=contract));shutil.copy2(__file__,out/'runner_snapshot.py')
    basecfg=load(ROOT/'configs/prototypes/rotation_constrained_mt_v02.json');timecfg=load(ROOT/'configs/prototypes/time_aware_rotation_v02.json');obscfg=load(ROOT/'configs/prototypes/image_relative_yaw_v03.json');k=plan['intrinsics'];native_k=intrinsics_from_projection(load(capture/'camera_info.json')['scene_projection_matrix'],640,192);casespec={c['name']:c for c in manifest['motion_config']['cases']};results=[];observer_metrics=[];frozen_model=load(ROOT/plan['profile'])
    yy,xx=np.indices((96,320));x=(xx-k['cx_px'])/k['fx_px'];y=(yy-k['cy_px'])/k['fy_px']
    try:
        for c in plan['cases']:
            name=c['name'];raw=read_rows(capture/name/'frames.jsonl');images=[cv2.imread(str(capture/name/r['scene_path']),0) for r in raw]
            if len(images)!=100 or any(im is None or im.shape!=(192,640) for im in images):raise ValueError('Missing native observer image')
            observations=[]
            for i in range(100):
                r=dict(valid=False,reason='observer_warmup') if i<4 else estimate(images[i-4],images[i],native_k,obscfg)
                observations.append(dict(frame=i,**r))
                if (i+1)%20==0:print('OBSERVE',name,i+1,flush=True)
            dump_json(out/(name+'__estimated_observations.json'),observations)
            obsrows=[{key:r[key] for key in ['frame','valid','yaw_rate_deg_s','duration_s','jackknife_span_deg','method'] if key in r} for r in observations]
            folder=run/name;modelcfg=load(folder/'model_config.json');report=load(folder/'model_report.json')
            if not report['complete'] or report['frames']!=100 or report['input']['stimulus_sha256']!=c['sha256']:raise ValueError('Incomplete/mismatched neural report')
            if any(modelcfg[key]!=frozen_model[key] for key in ['mstd_dynamics','mstd_validity','mstd_readout']):raise ValueError('MSTd configuration changed')
            v=array(folder,'mt_vectors');prob=array(folder,'heading_weighting_confidence');old=read_rows(folder/'estimates.jsonl');dat=np.memmap(bundle/c['dat'],dtype='u1',offset=25,mode='r',shape=(100,96,320))
            if file_sha256(bundle/c['dat'])!=c['sha256'] or file_sha256(bundle/c['truth'])!=c['truth_sha256']:raise ValueError('DAT/truth checksum mismatch')
            models={key:mst_model(320,96,k,modelcfg) for key in ['reference','candidate','uncompensated']};records={key:[] for key in models};diagnostics=[];cache={}
            try:
                for i in range(100):
                    center=max(0,i-4)
                    if center not in cache:
                        f,mask=image_displacement(np.array(dat[center]),np.array(dat[center+1]),basecfg)
                        b,bmask=image_displacement(np.array(dat[center]),np.array(dat[center-1]),basecfg) if center else (-f,mask)
                        cache[center]=(f,mask,(f-b)/2,mask&bmask)
                    f,mask,sym,smask=cache[center];observed=estimate_at(obsrows,i,center,timecfg);refobs=filtered_observation(obsrows,i-2,basecfg);rot=None
                    if observed['valid']:
                        rot=symmetric_rotation_pixels(320,96,k,observed,104)
                    ref,dref=reference_compensate(v[i],prob[i],f,mask,k,refobs,basecfg);new,dnew=candidate_compensate(v[i],prob[i],sym,smask,k,observed,basecfg,rotation_pixels=rot)
                    diagnostics.append(dict(frame=i,center_frame=center,candidate_observation=observed,reference_observation=refobs,reference=dref,candidate=dnew))
                    for key,vector,diag in [('reference',ref,dref),('candidate',new,dnew),('uncompensated',v[i],dict(rotation_dominant=False))]:records[key].append(step(models[key],vector,prob[i],old[i]['mt_evidence'],v[i],i,diag['rotation_dominant']))
                if max(abs(a['candidate_alpha_x_deg']-b['candidate_alpha_x_deg']) for a,b in zip(records['uncompensated'],old))>=.001 or any(a['bearing_valid']!=b['bearing_valid'] for a,b in zip(records['uncompensated'],old)):raise ValueError('Frozen MSTd replay differs from saved recording')
            finally:v._mmap.close();prob._mmap.close();dat._mmap.close()
            for key,rr in records.items():dump_json(out/(name+'__'+key+'.json'),rr)
            dump_json(out/(name+'__diagnostics.json'),diagnostics)
            # GT and motion labels enter scoring only, after every inference output is saved.
            truth=read_rows(bundle/c['truth']);result=paired_case(records['reference'],records['candidate'],truth,casespec[name],protocol);results.append(result)
            good=[];signs=[]
            for i in range(20,100):
                if observations[i]['valid']:
                    gt=truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose'])/.416;good.append(abs(observations[i]['yaw_rate_deg_s']-gt))
                    if abs(gt)>=.3:signs.append(observations[i]['yaw_rate_deg_s']*gt>0)
            om=dict(case=name,valid=len(good),mae_deg_s=float(np.mean(good)) if good else None,p95_deg_s=float(np.percentile(good,95)) if good else None,nonzero_sign_correct_fraction=float(np.mean(signs)) if signs else None);criteria=protocol['rotation_observer'];om['passed']=len(good)>=76 and om['mae_deg_s']<=criteria['mae_max_deg_s'] and om['p95_deg_s']<=criteria['p95_max_deg_s'] and (not signs or om['nonzero_sign_correct_fraction']>=criteria['nonzero_sign_correct_fraction_min']);observer_metrics.append(om)
            dump_json(out/'per_condition.json',results);dump_json(out/'observer_metrics.json',observer_metrics);print('SCORED',name,'PASS' if result['passed'] else 'FAIL',result['checks'],flush=True)
        varied=[r for r in results if r['moving'] and casespec[r['case']]['profile']=='waveform'];a=np.mean([r['versions']['reference']['whole']['current_candidate_mae_deg'] for r in varied]);b=np.mean([r['versions']['candidate']['whole']['current_candidate_mae_deg'] for r in varied]);ratio=float(b/a) if a>1e-12 else (0. if b<1e-12 else None)
        dynamic_improvement=ratio is not None and ratio<=protocol['paired_dynamic_current_mae_ratio_max'];passed=all(r['passed'] for r in results) and all(r['passed'] for r in observer_metrics) and dynamic_improvement
        verify_freeze();dump_json(out/'acceptance.json',dict(development_only=True,independent_acceptance=False,passed=passed,all_case_checks=all(r['passed'] for r in results),observer_passed=all(r['passed'] for r in observer_metrics),dynamic_current_mae_ratio=ratio,dynamic_improvement_passed=dynamic_improvement,normal_entry_integrated=False));dump_json(out/'completion.json',dict(complete=True,development_only=True,criteria_passed=passed,independent_acceptance=False));artifact['status']='completed'
        print('OUTPUT',out,'ACCEPTANCE',passed,flush=True)
    except BaseException as exc:artifact['status']='failed';dump_json(out/'error.json',dict(type=type(exc).__name__,message=str(exc)));raise
    finally:register_run(out,artifact)
if __name__=='__main__':main()
