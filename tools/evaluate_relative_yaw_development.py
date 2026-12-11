"""Standalone relative yaw interval evaluation; frozen saved observer, no heading replay."""
import json,sys,csv,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.relative_yaw import intervals,nonoverlapping,compose_segments
from time_interface_acceptance import load,verify_freeze
from run_holdout_yaw_observer import truth_delta
from run_airsim_rotation_baseline import read_rows
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def metrics(rows,raw,ids,rate_line):
    valid=[i for i in ids if rows[i]['valid']];errors=[abs(rows[i]['yaw_delta_deg']-truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose'])) for i in valid];signs=[];gt_rates={i:truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose'])/.416 for i in valid}
    for i in valid:
        if abs(gt_rates[i])>=rate_line:signs.append(rows[i]['yaw_rate_deg_s']*gt_rates[i]>0)
    return dict(total=len(ids),valid=len(valid),valid_fraction=len(valid)/len(ids),angle_mae_deg=float(np.mean(errors)) if errors else None,angle_p95_deg=float(np.percentile(errors,95)) if errors else None,angle_max_deg=max(errors) if errors else None,rate_mae_deg_s=float(np.mean(errors)/.416) if errors else None,rate_p95_deg_s=float(np.percentile(errors,95)/.416) if errors else None,nonzero_sign_correct=float(np.mean(signs)) if signs else None,rate_line_crossings=sum(abs(rows[i]['yaw_rate_deg_s'])>=rate_line for i in valid))

def main():
    verify_freeze();parent=Path(sys.argv[1]).resolve();parent.relative_to(ROOT);p=load(parent/'plan.json');capture=ROOT/p['source_capture'];neural=load(ROOT/p['neural_run']/'plan.json');cfg=load(ROOT/'configs/prototypes/relative_yaw_development_v01.json');cases=load(ROOT/'configs/airsim/airsimnh_road090_time_acceptance_v01.json')['cases'];specs={c['name']:c for c in cases};stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__relative_yaw_standalone_development__numpy_cpu__r01');out.mkdir(exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[parent.name,capture.name],stimulus_ids=[],input_paths=[parent.relative_to(ROOT).as_posix(),capture.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'observer_metrics.json'),notes='Standalone relative yaw development using saved direct v03 observer; explicit overlapping intervals, fixed nonoverlap blocks, gap-safe yaw-only composition. Not independent acceptance or full attitude.')
    files=['src/mstd/relative_yaw.py','tools/evaluate_relative_yaw_development.py','configs/prototypes/relative_yaw_development_v01.json','tests/test_relative_yaw_interface.py'];(out/'plan.json').write_text(json.dumps(dict(config=cfg,observer_parent=parent.relative_to(ROOT).as_posix(),source_capture=p['source_capture'],development_only=True,files_sha256={f:file_sha256(ROOT/f) for f in files}),indent=2),encoding='utf-8')
    for f in files:shutil.copy2(ROOT/f,out/Path(f).name)
    results=[]
    try:
        for c in neural['cases']:
            name=c['name'];observations=load(parent/(name+'__estimated_observations.json'));raw=read_rows(capture/name/'frames.jsonl');rr=intervals(observations,window_frames=4,frame_ms=104);blocks=nonoverlapping(rr,window_frames=4);segments=compose_segments(blocks['blocks']);assert len(rr)==100 and len(raw)==100
            whole=metrics(rr,raw,list(range(20,100)),cfg['false_rotation_rate_line_deg_s']);whole['zero_rotation_control']=specs[name]['phase'] in ['static','translation']
            if not whole['zero_rotation_control']:whole['rate_line_crossings']=None
            additional=metrics(rr,raw,list(range(4,100)),cfg['false_rotation_rate_line_deg_s']);windows=[]
            for event in specs[name].get('acceptance_events',[]):
                for anchor in ['start_frame','end_frame']:
                    start=event[anchor];m=metrics(rr,raw,list(range(start,start+8)),cfg['false_rotation_rate_line_deg_s']);windows.append(dict(event=event['name'],anchor=anchor,frames=[start,start+7],metrics=m))
            segment_errors=[]
            for s in segments:
                gt=truth_delta(raw[s['start_frame']]['scene_pose'],raw[s['end_frame']]['scene_pose']);segment_errors.append(dict(s,gt_yaw_delta_deg=gt,signed_error_deg=s['yaw_delta_deg']-gt))
            block_rows=[]
            for b in blocks['blocks']:
                truth=truth_delta(raw[b['start_frame']]['scene_pose'],raw[b['end_frame']]['scene_pose']);block_rows.append(dict(b,gt_yaw_delta_deg=truth,error_deg=None if not b['valid'] else b['yaw_delta_deg']-truth))
            for suffix,value in [('intervals',rr),('nonoverlap_blocks',blocks),('block_scores',block_rows),('valid_segments_scores',segment_errors)]: (out/(name+'__'+suffix+'.json')).write_text(json.dumps(value,indent=2),encoding='utf-8')
            result=dict(case=name,phase=specs[name]['phase'],whole=whole,all_complete_windows=additional,short=windows,nonoverlap_blocks=len(block_rows),nonoverlap_valid=sum(b['valid'] for b in block_rows),unestimated_tail=blocks['unestimated_tail'],valid_segments=segment_errors,observer_sha256=file_sha256(parent/(name+'__estimated_observations.json')));results.append(result)
        (out/'per_condition.json').write_text(json.dumps(results,indent=2),encoding='utf-8');verify_freeze();artifact['status']='completed';(out/'completion.json').write_text(json.dumps(dict(complete=True,development_only=True,independent_acceptance=False,absolute_heading=False,full_rotation=False)),encoding='utf-8')
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
