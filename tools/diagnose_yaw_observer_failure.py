"""Trace frozen image-yaw failures and separate window/time errors; GT diagnostic only."""
import sys,json,csv,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from prototypes import image_relative_yaw_v03 as observer
from prototypes.time_aware_rotation_v02 import estimate_at
from run_holdout_yaw_observer import truth_delta
from time_interface_acceptance import load,verify_freeze
from prepare_airsim_heading_stimuli import intrinsics_from_projection
from run_airsim_rotation_baseline import read_rows
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def trace(previous,current,k,cfg):
    a=observer.balanced_features(previous,cfg)
    b,status,_=cv2.calcOpticalFlowPyrLK(previous,current,a,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    back,sb,_=cv2.calcOpticalFlowPyrLK(current,previous,b,None,winSize=(21,21),maxLevel=3)
    aa=a.reshape(-1,2);bb=b.reshape(-1,2);fb=np.linalg.norm(back.reshape(-1,2)-aa,axis=1);h,w=current.shape
    keep=(status.ravel()!=0)&(sb.ravel()!=0)&(fb<=cfg['forward_backward_px'])&(bb[:,0]>=2)&(bb[:,0]<w-2)&(bb[:,1]>=2)&(bb[:,1]<h-2)
    a,b=aa[keep],bb[keep];K=observer.camera_matrix(k)
    cv2.setRNGSeed(cfg['seed']);e,mask=cv2.findEssentialMat(a,b,K,method=cv2.RANSAC,prob=.999,threshold=cfg['essential_ransac_px'],maxIters=2000)
    data=dict(detected=len(aa),forward_kept=int((status.ravel()!=0).sum()),backward_kept=int(((status.ravel()!=0)&(sb.ravel()!=0)).sum()),fb_kept=int(keep.sum()),flow_median_px=float(np.median(np.linalg.norm(b-a,axis=1))),essential_found=e is not None,blocks=[])
    chosen=None
    if e is not None and mask is not None:
        for block in np.asarray(e).reshape(-1,3,3):
            count,r,t,positive=cv2.recoverPose(block,a,b,K,mask=mask.copy());info=dict(positive_count=int(count),inliers=int(mask.sum()),positive_fraction=int(count)/max(1,int(mask.sum())),yaw_before_refine_deg=observer.yaw_from_relative_rotation(r),passes_count=count>=30,passes_fraction=count/max(1,int(mask.sum()))>=cfg['essential_min_positive_fraction'])
            data['blocks'].append(info)
            if chosen is None or count>chosen[0]:chosen=(count,positive.ravel()!=0)
        data['best']=max(data['blocks'],key=lambda x:x['positive_count'])
    colors=np.zeros(len(a),dtype=int) if chosen is None else chosen[1].astype(int)
    canvas=np.zeros((260,1280,3),dtype='u1');canvas[:192,:640]=cv2.cvtColor(previous,cv2.COLOR_GRAY2BGR);canvas[:192,640:]=cv2.cvtColor(current,cv2.COLOR_GRAY2BGR)
    for x,y,ok in zip(a,b,colors):
        color=(80,220,80) if ok else (70,70,230);p=tuple(np.rint(x).astype(int));q=tuple(np.rint(y).astype(int));cv2.circle(canvas,p,2,color,1);cv2.circle(canvas,(q[0]+640,q[1]),2,color,1)
    text=f"tracks={len(a)}; best={data.get('best')}"
    cv2.putText(canvas,text[:175],(8,218),cv2.FONT_HERSHEY_SIMPLEX,.42,(230,230,230),1,cv2.LINE_AA)
    cv2.putText(canvas,'Green: recoverPose positive-depth accepted; red: rejected. Geometry diagnostic only.',(8,245),cv2.FONT_HERSHEY_SIMPLEX,.5,(230,230,230),1,cv2.LINE_AA)
    return data,canvas

def main():
    cv2.setNumThreads(1);verify_freeze();parent=Path(sys.argv[1]).resolve();parent.relative_to(ROOT);plan=load(parent/'plan.json');capture=ROOT/plan['source_capture'];cfg=load(ROOT/'configs/prototypes/image_relative_yaw_v03.json');tcfg=load(ROOT/'configs/prototypes/time_aware_rotation_v02.json');k=intrinsics_from_projection(load(capture/'camera_info.json')['scene_projection_matrix'],640,192)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__yaw_observer_failure_trace__opencv_cpu__r01');out.mkdir(exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[parent.name,'20261130_183018__time_interface_recovery_diagnosis__numpy_cpu__r01'],stimulus_ids=[],input_paths=[parent.relative_to(ROOT).as_posix(),capture.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'per_condition.json'),notes='Frozen observer tracing and GT-window timing controls; diagnostic only, no changed thresholds, no candidate or independent acceptance.')
    rows=[];traces=[]
    try:
        shutil.copy2(__file__,out/'runner_snapshot.py')
        for name in ['mixed_smooth_hp003_left','mixed_smooth_hm003_right']:
            raw=read_rows(capture/name/'frames.jsonl');saved=load(parent/(name+'__estimated_observations.json'));diag=load(parent/(name+'__diagnostics.json'))
            masked=[];full=[]
            for i in range(100):
                gt=None if i<4 else truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose'])/.416
                base=dict(frame=i,valid=i>=4,yaw_rate_deg_s=0 if gt is None else gt,jackknife_span_deg=saved[i].get('jackknife_span_deg'),method=saved[i].get('method','essential'))
                full.append(base);masked.append(dict(base,valid=base['valid'] and saved[i]['valid']))
            for i in range(24,54):
                a=cv2.imread(str(capture/name/raw[i-4]['scene_path']),0);b=cv2.imread(str(capture/name/raw[i]['scene_path']),0);current=observer.estimate(a,b,k,cfg)
                assert current['valid']==saved[i]['valid'] and current.get('reason')==saved[i].get('reason'),(name,i)
                if current['valid']:assert abs(current['yaw_rate_deg_s']-saved[i]['yaw_rate_deg_s'])<1e-9
                details,canvas=trace(a,b,k,cfg);traces.append(dict(case=name,frame=i,saved=current,geometry=details))
                if i in [37,38,39,40]:cv2.imwrite(str(out/(name+f'__f{i:06d}_tracks.png')),canvas)
                c=i-4;target=truth_delta(raw[c-1]['scene_pose'],raw[c+1]['scene_pose'])/.208
                observed=diag[i]['candidate_observation'];ideal_masked=estimate_at(masked,i,c,tcfg);ideal_full=estimate_at(full,i,c,tcfg)
                rows.append(dict(case=name,frame=i,raw_valid=current['valid'],raw_reason=current.get('reason',''),tracks=current['tracks'],grid_cells=current.get('grid_cells'),raw_window_gt=full[i]['yaw_rate_deg_s'],raw_window_estimate=current.get('yaw_rate_deg_s'),raw_window_error=None if not current['valid'] else current['yaw_rate_deg_s']-full[i]['yaw_rate_deg_s'],target_interval_gt=target,processed_estimate=observed.get('yaw_rate_deg_s'),processed_error=None if not observed['valid'] else observed['yaw_rate_deg_s']-target,processed_mode=observed.get('filter_mode'),gt_windows_masked_estimate=ideal_masked.get('yaw_rate_deg_s'),gt_windows_masked_error=None if not ideal_masked['valid'] else ideal_masked['yaw_rate_deg_s']-target,gt_windows_complete_error=None if not ideal_full['valid'] else ideal_full['yaw_rate_deg_s']-target))
            print('TRACED',name,flush=True)
        with (out/'per_frame.csv').open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
        (out/'geometry_trace.json').write_text(json.dumps(traces,indent=2),encoding='utf-8');summaries=[]
        for name in dict.fromkeys(r['case'] for r in rows):
            selected=[r for r in rows if r['case']==name and 37<=r['frame']<=51];s=dict(case=name,frames=[37,51],raw_valid=sum(r['raw_valid'] for r in selected),invalid_frames=[r['frame'] for r in selected if not r['raw_valid']])
            for key in ['raw_window_error','processed_error','gt_windows_masked_error','gt_windows_complete_error']:vals=[abs(r[key]) for r in selected if r[key] is not None];s[key+'_mae']=float(np.mean(vals)) if vals else None
            summaries.append(s)
        (out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8');verify_freeze();artifact['status']='completed';(out/'completion.json').write_text(json.dumps(dict(complete=True,diagnostic_only=True,frozen_observer_replay_verified=True)),encoding='utf-8')
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
