"""Post-acceptance diagnostic: pure-translation bias, geometry stages, mixed checks."""
import sys,json,csv,shutil,math
from pathlib import Path
from datetime import datetime,timezone,timedelta
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from relative_yaw_acceptance import load,verify_freeze
from prototypes import image_relative_yaw_v03 as obs
from prepare_airsim_heading_stimuli import intrinsics_from_projection,verify_checksums
from run_holdout_yaw_observer import truth_delta
from run_airsim_rotation_baseline import read_rows
from validate_airsim_capture import rotation
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def sampson(a,b,k,r,t):
    ki=np.linalg.inv(k);x=np.c_[a,np.ones(len(a))]@ki.T;y=np.c_[b,np.ones(len(b))]@ki.T;t=np.asarray(t).ravel();t=t/np.linalg.norm(t);tx=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]]);e=tx@r;ex=x@e.T;ety=y@e
    return np.sum(y*ex,axis=1)/np.sqrt(np.maximum(ex[:,0]**2+ex[:,1]**2+ety[:,0]**2+ety[:,1]**2,1e-15))*(k[0,0]+k[1,1])/2

def trace(previous,current,k,cfg,pose_a,pose_b):
    a=obs.balanced_features(previous,cfg);b,s,_=cv2.calcOpticalFlowPyrLK(previous,current,a,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01));back,sb,_=cv2.calcOpticalFlowPyrLK(current,previous,b,None,winSize=(21,21),maxLevel=3)
    aa=a.reshape(-1,2);bb=b.reshape(-1,2);fb=np.linalg.norm(back.reshape(-1,2)-aa,axis=1);keep=(s.ravel()!=0)&(sb.ravel()!=0)&(fb<=cfg['forward_backward_px'])&(bb[:,0]>=2)&(bb[:,0]<638)&(bb[:,1]>=2)&(bb[:,1]<190);a,b=aa[keep],bb[keep];cells=np.minimum((a[:,0]/640*4).astype(int),3)+4*np.minimum((a[:,1]/192*3).astype(int),2);K=obs.camera_matrix(k);result=dict(detected=len(aa),tracks=len(a),grid_cells=len(np.unique(cells)),method='unavailable',yaw_initial_deg=None,yaw_final_deg=None)
    if len(a)<cfg['min_tracks'] or result['grid_cells']<cfg['min_grid_cells']:return result
    motion=np.linalg.norm(b-a,axis=1)
    if np.median(motion)<=cfg['static_median_flow_px'] and np.percentile(motion,90)<=cfg['static_p90_flow_px']:return dict(result,method='near_static',yaw_initial_deg=0.,yaw_final_deg=0.)
    rot,error=obs.wahba(a,b,K);fraction=float((error<=cfg['rotation_residual_px']).mean());result.update(rotation_only_fraction=fraction)
    if fraction>=cfg['rotation_inlier_fraction']:return dict(result,method='rotation_only',yaw_initial_deg=obs.yaw_from_relative_rotation(rot),yaw_final_deg=obs.yaw_from_relative_rotation(rot))
    cv2.setRNGSeed(cfg['seed']);e,mask=cv2.findEssentialMat(a,b,K,method=cv2.RANSAC,prob=.999,threshold=cfg['essential_ransac_px'],maxIters=2000)
    if e is None or mask is None:return result
    best=None
    for block in np.asarray(e).reshape(-1,3,3):
        count,r,t,_=cv2.recoverPose(block,a,b,K,mask=mask.copy())
        if best is None or count>best[0]:best=(count,r,t)
    count,r,t=best;inliers=int(mask.sum());result.update(essential_inliers=inliers,positive_count=int(count))
    if count<30 or count/max(1,inliers)<cfg['essential_min_positive_fraction']:return result
    selected=mask.ravel()!=0;initial_r=r.copy();initial_t=t.copy();result.update(method='essential',yaw_initial_deg=obs.yaw_from_relative_rotation(r),initial_sampson_median_px=float(np.median(abs(sampson(a[selected],b[selected],K,r,t)))))
    info={}
    if cfg.get('refine_essential',True) and selected.sum()>=30:
        refined,tt,info=obs.refine_pose(a[selected],b[selected],K,r,t);points=cv2.triangulatePoints(K@np.c_[np.eye(3),np.zeros(3)],K@np.c_[refined,tt],a[selected].T,b[selected].T);xyz=points[:3]/points[3:];z2=(refined@xyz+tt[:,None])[2];positive=int((np.isfinite(xyz).all(axis=0)&(xyz[2]>0)&(z2>0)).sum());used=positive/max(1,inliers)>=cfg['essential_min_positive_fraction'];result['refine_used']=bool(used)
        if used:r,t=refined,tt
    result.update(yaw_final_deg=obs.yaw_from_relative_rotation(r),final_sampson_median_px=float(np.median(abs(sampson(a[selected],b[selected],K,r,t)))),**info)
    # Pose-only GT is introduced here for a geometric residual DIAGNOSTIC, never inference.
    S=np.array([[0,1,0],[0,0,1],[1,0,0]],float);ra=rotation(pose_a['orientation_xyzw']);rb=rotation(pose_b['orientation_xyzw']);gt_r=S@rb.T@ra@S.T;gt_t=S@rb.T@(np.array(pose_a['position_ned_m'])-pose_b['position_ned_m'])
    if np.linalg.norm(gt_t)>1e-8:
        residual=abs(sampson(a,b,K,gt_r,gt_t));result.update(pose_gt_sampson_median_all_px=float(np.median(residual)),pose_gt_sampson_median_inliers_px=float(np.median(residual[selected])),pose_gt_inliers_over_ransac_line_fraction=float((residual[selected]>cfg['essential_ransac_px']).mean()))
    return result

def main():
    cv2.setNumThreads(1);verify_freeze(runtime=True);parent=Path(sys.argv[1]).resolve();parent.relative_to(ROOT);plan=load(parent/'plan.json');capture=ROOT/plan['source_capture'];verified=verify_checksums(capture);cfg=load(ROOT/'configs/prototypes/image_relative_yaw_v03.json');k=plan['native_intrinsics'];scores=load(parent/'per_condition.json');stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__translation_false_yaw_diagnosis__opencv_cpu__r01');out.mkdir(exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[parent.name,capture.name],stimulus_ids=[],input_paths=[parent.relative_to(ROOT).as_posix(),capture.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'per_condition.json'),notes='Post-failure DEVELOPMENT diagnosis: pure translations all complete windows, then mixed common endpoints and worst3 valid windows. Frozen observer replay before/after refinement; pose GT residual diagnostic only, no inference changes or label-zeroing.')
    rows=[];accum=[];source_hashes={}
    try:
        shutil.copy2(__file__,out/'runner_snapshot.py');(out/'plan.json').write_text(json.dumps(dict(parent=parent.relative_to(ROOT).as_posix(),source_capture=plan['source_capture'],source_files_verified=verified,scope='Pure translation endpoints4..99; mixed endpoints6,21,23 and top3 valid errors (exploratory selected after failure)',GT_inference=False,GT_diagnostic_only=True,source_sha256=file_sha256(__file__)),indent=2),encoding='utf-8')
        for case in scores:
            name=case['case'];pure=name.startswith('translation_');mixed=name.startswith('mixed_')
            if not (pure or mixed):continue
            raw=read_rows(capture/name/'frames.jsonl');saved=load(parent/(name+'__observations.json'));truth={i:truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose']) for i in range(4,100)};source_hashes[name]=file_sha256(parent/(name+'__observations.json'))
            ids=list(range(4,100)) if pure else sorted(set([6,21,23]+sorted([i for i in range(20,100) if saved[i]['valid']],key=lambda i:abs(saved[i]['yaw_delta_deg']-truth[i]),reverse=True)[:3]))
            for i in ids:
                a=cv2.imread(str(capture/name/raw[i-4]['scene_path']),0);b=cv2.imread(str(capture/name/raw[i]['scene_path']),0);t=trace(a,b,k,cfg,raw[i-4]['scene_pose'],raw[i]['scene_pose']);assert (t['yaw_final_deg'] is not None)==saved[i]['valid'],(name,i)
                if saved[i]['valid']:assert t['method']==saved[i]['method'] and abs(t['yaw_final_deg']-saved[i]['yaw_delta_deg'])<1e-9,(name,i)
                rows.append(dict(case=name,endpoint=i,pure_translation=pure,gt_angle_deg=truth[i],gt_rate_deg_s=truth[i]/.416,signed_error_initial_deg=None if t['yaw_initial_deg'] is None else t['yaw_initial_deg']-truth[i],signed_error_final_deg=None if t['yaw_final_deg'] is None else t['yaw_final_deg']-truth[i],**t))
            for anchor in range(4):
                endpoints=list(range(anchor+4,100,4));valid=all(saved[i]['valid'] for i in endpoints);errors=[saved[i]['yaw_delta_deg']-truth[i] for i in endpoints] if valid else [];gt_sum=sum(truth[i] for i in endpoints);gt_direct=truth_delta(raw[anchor]['scene_pose'],raw[endpoints[-1]]['scene_pose']);assert abs(gt_sum-gt_direct)<1e-6
                if valid:
                    ordered=sorted(errors,key=abs,reverse=True);accum.append(dict(case=name,anchor=anchor,complete=True,blocks=24,end_error_deg=sum(errors),sum_abs_error_deg=sum(abs(e) for e in errors),same_sign_fraction=max(sum(e>0 for e in errors),sum(e<0 for e in errors))/24,cancellation_ratio=abs(sum(errors))/max(sum(abs(e) for e in errors),1e-12),largest_window_error_deg=ordered[0],sum_without_largest_one_DIAGNOSTIC_deg=sum(errors)-ordered[0],sum_without_largest_three_DIAGNOSTIC_deg=sum(errors)-sum(ordered[:3]),gt_composition_difference_deg=gt_sum-gt_direct))
                else:accum.append(dict(case=name,anchor=anchor,complete=False,blocks=sum(saved[i]['valid'] for i in endpoints),end_error_deg=None))
            print('DIAGNOSED',name,'windows',len(ids),flush=True)
        (out/'geometry_stages.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');(out/'accumulation.json').write_text(json.dumps(accum,indent=2),encoding='utf-8');(out/'observer_source_hashes.json').write_text(json.dumps(source_hashes,indent=2),encoding='utf-8');verify_freeze(runtime=True);artifact['status']='completed';(out/'completion.json').write_text(json.dumps(dict(complete=True,all_final_estimates_reproduced=True,original_acceptance_modified=False)),encoding='utf-8')
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
