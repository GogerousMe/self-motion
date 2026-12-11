"""Frozen standalone yaw acceptance on NEW raw capture, without DAT/neural inference."""
import argparse,sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from relative_yaw_acceptance import load,sha,verify_freeze,score,FREEZE,PROTOCOL
from mstd.relative_yaw import intervals
from prototypes.image_relative_yaw_v03 import estimate
from run_holdout_yaw_observer import truth_delta
from prepare_airsim_heading_stimuli import intrinsics_from_projection,verify_checksums
from run_airsim_rotation_baseline import read_rows
from run_mt_spatial_controls import register_run

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--capture',type=Path,required=True);parser.add_argument('--plan-only',action='store_true');args=parser.parse_args();verify_freeze(runtime=not args.plan_only);capture=args.capture.resolve();capture.relative_to(ROOT/'experiments/validation');cfg=load(ROOT/'configs/airsim/airsimnh_road090_relative_yaw_acceptance_v01.json');protocol=load(ROOT/PROTOCOL);plan=load(capture/'plan.json');summary=load(capture/'summary.json')
    if plan.get('stage')!='relative_yaw_independent_acceptance' or summary.get('mode')!='relative_yaw_acceptance_capture':raise ValueError('Requires NEW standalone yaw capture, not old development data')
    if plan['config_sha256']!=sha(ROOT/'configs/airsim/airsimnh_road090_relative_yaw_acceptance_v01.json') or sha(capture/'frozen_relative_yaw.json')!=sha(ROOT/FREEZE):raise ValueError('Capture config/freeze mismatch')
    if not load(capture/'completion.json')['complete'] or not load(capture/'restore.json')['ok']:raise ValueError('Incomplete capture/restoration')
    if summary['total_frames']!=1100 or [c['name'] for c in summary['cases']]!=[c['name'] for c in cfg['cases']]:raise ValueError('All eleven complete conditions required')
    if args.plan_only:print(json.dumps(dict(capture=str(capture),cases=11,frames=1100,observer='direct_v03',window_frames=4,frame_ms=104,GT_inference=False,neural_model=False)));return
    import cv2;cv2.setNumThreads(1);verified=verify_checksums(capture);k=intrinsics_from_projection(load(capture/'camera_info.json')['scene_projection_matrix'],640,192);obscfg=load(ROOT/'configs/prototypes/image_relative_yaw_v03.json');stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__relative_yaw_independent_acceptance__opencv_cpu__r01');out.mkdir(exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[capture.name],stimulus_ids=[],input_paths=[capture.relative_to(ROOT).as_posix(),PROTOCOL,FREEZE],input_sha256=sha(capture/'checksums.json'),notes='New standalone relative-yaw acceptance; no GT in inference, no neural model, no adaptation. Not full attitude/SLAM.')
    (out/'plan.json').write_text(json.dumps(dict(source_capture=capture.relative_to(ROOT).as_posix(),source_files_verified=verified,protocol=protocol,freeze_sha256=sha(ROOT/FREEZE),native_intrinsics=k,GT_inference=False),indent=2),encoding='utf-8');shutil.copy2(__file__,out/'runner_snapshot.py');results=[]
    try:
        for case in cfg['cases']:
            name=case['name'];raw=read_rows(capture/name/'frames.jsonl')
            if len(raw)!=100 or [r['index'] for r in raw]!=list(range(100)):raise ValueError('Frame order mismatch')
            images=[cv2.imread(str(capture/name/r['scene_path']),0) for r in raw]
            if any(im is None or im.shape!=(192,640) for im in images):raise ValueError('Missing native image')
            observations=[]
            for i in range(100):
                r=dict(valid=False,reason='observer_warmup') if i<4 else estimate(images[i-4],images[i],k,obscfg);observations.append(dict(frame=i,**r))
            rr=intervals(observations,window_frames=4,frame_ms=104)
            for suffix,value in [('observations',observations),('intervals',rr)]: (out/(name+'__'+suffix+'.json')).write_text(json.dumps(value,indent=2),encoding='utf-8')
            # Actual pose truth becomes accessible for scoring only after outputs saved.
            gt=[None if i<4 else truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose']) for i in range(100)];result=score(rr,gt,case,k['fx_px'],protocol);results.append(result);(out/'per_condition.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print(name,result['passed'],result['checks'],flush=True)
        verify_freeze(runtime=True);passed=all(r['passed'] for r in results);(out/'acceptance.json').write_text(json.dumps(dict(passed=passed,relative_yaw_only=True,absolute_heading=False,full_attitude=False,normal_entry_integrated=False),indent=2),encoding='utf-8');(out/'completion.json').write_text(json.dumps(dict(complete=True,acceptance_passed=passed)),encoding='utf-8')
        lines=['# 相对偏航独立验收','',f'总判定：{passed}。全部冻结要求同时判断；不代表完整姿态或SLAM。','','| 条件 | 通过 | 未通过项目 |','|---|---|---|']+[f"| {r['case']} | {r['passed']} | {', '.join(k for k,v in r['checks'].items() if not v)} |" for r in results];(out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');artifact['status']='completed'
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
