"""Development diagnostic only: homography support/pose ambiguity, not model selection."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from relative_yaw_acceptance import load,verify_freeze
from prototypes import image_relative_yaw_v03 as obs
from run_airsim_rotation_baseline import read_rows
from run_holdout_yaw_observer import truth_delta
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def homography_diagnostic(a,b,K,threshold=.75,seed=32001):
    cv2.setRNGSeed(seed);H,mask=cv2.findHomography(a,b,cv2.RANSAC,threshold,maxIters=2000,confidence=.999)
    if H is None or mask is None:return dict(available=False)
    keep=mask.ravel()!=0;project=np.c_[a,np.ones(len(a))]@H.T;project=project[:,:2]/project[:,2:];error=np.linalg.norm(project-b,axis=1);count,rotations,translations,normals=cv2.decomposeHomographyMat(H,K);candidates=[]
    for r,t in zip(rotations,translations):
        t=np.asarray(t).ravel();entry=dict(yaw_delta_deg=obs.yaw_from_relative_rotation(r),translation_norm=float(np.linalg.norm(t)),positive_fraction=None,positive_count=None,passes_depth_diagnostic=False)
        if np.linalg.norm(t)<1e-8:entry['passes_depth_diagnostic']=True
        else:
            points=cv2.triangulatePoints(K@np.c_[np.eye(3),np.zeros(3)],K@np.c_[r,t],a[keep].T,b[keep].T)
            with np.errstate(divide='ignore',invalid='ignore'):xyz=points[:3]/points[3:]
            z2=(r@xyz+t[:,None])[2];positive=int((np.isfinite(xyz).all(axis=0)&(xyz[2]>0)&(z2>0)).sum());fraction=positive/max(1,int(keep.sum()));entry.update(positive_count=positive,positive_fraction=fraction,passes_depth_diagnostic=positive>=30 and fraction>=.5)
        candidates.append(entry)
    yaw=[c['yaw_delta_deg'] for c in candidates if c['passes_depth_diagnostic']]
    return dict(available=True,tracks=len(a),inliers=int(keep.sum()),inlier_fraction=float(keep.mean()),median_transfer_all_px=float(np.median(error)),median_transfer_inliers_px=float(np.median(error[keep])),candidates=candidates,positive_candidate_count=len(yaw),positive_candidate_yaw_spread_deg=None if not yaw else max(yaw)-min(yaw))

def tracks(previous,current,cfg):
    a=obs.balanced_features(previous,cfg);b,s,_=cv2.calcOpticalFlowPyrLK(previous,current,a,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01));back,sb,_=cv2.calcOpticalFlowPyrLK(current,previous,b,None,winSize=(21,21),maxLevel=3);aa=a.reshape(-1,2);bb=b.reshape(-1,2);fb=np.linalg.norm(back.reshape(-1,2)-aa,axis=1);keep=(s.ravel()!=0)&(sb.ravel()!=0)&(fb<=cfg['forward_backward_px'])&(bb[:,0]>=2)&(bb[:,0]<638)&(bb[:,1]>=2)&(bb[:,1]<190)
    return aa[keep].astype(float),bb[keep].astype(float)

def main():
    cv2.setNumThreads(1);verify_freeze(runtime=True);parent=Path(sys.argv[1]).resolve();parent.relative_to(ROOT);plan=load(parent/'plan.json');capture=ROOT/plan['source_capture'];k=plan['native_intrinsics'];K=obs.camera_matrix(k);cfg=load(ROOT/'configs/prototypes/image_relative_yaw_v03.json');scores=load(parent/'per_condition.json');stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__yaw_homography_essential_subset_diagnosis__opencv_cpu__r01');out.mkdir(exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[parent.name,'20261201_105851__translation_false_yaw_diagnosis__opencv_cpu__r01'],stimulus_ids=[],input_paths=[parent.relative_to(ROOT).as_posix(),capture.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'per_condition.json'),notes='Development H support including original essential inliers and pose-decomposition ambiguity diagnostics. Pure translations all96 windows; others fixed endpoints20:4:100, no GT-based selection. H fit is not a zero-yaw rule or deployed candidate.')
    rows=[]
    try:
        shutil.copy2(__file__,out/'runner_snapshot.py');(out/'plan.json').write_text(json.dumps(dict(parent=parent.relative_to(ROOT).as_posix(),source_capture=plan['source_capture'],scope='Pure translations: endpoints4..99; all9 other conditions:20,24,...96',homography_pixel_threshold=.75,homography_confidence=.999,maximum_iterations=2000,seed=32001,source_sha256=file_sha256(__file__),GT_diagnostic_only=True,notes='Homography 2D transfer threshold shares pixel scale with E threshold, not statistical equivalence; no H/E model-selection rule.'),indent=2),encoding='utf-8')
        for case in scores:
            name=case['case'];raw=read_rows(capture/name/'frames.jsonl');saved=load(parent/(name+'__observations.json'));ids=range(4,100) if name.startswith('translation_') else range(20,100,4)
            for i in ids:
                a,b=tracks(cv2.imread(str(capture/name/raw[i-4]['scene_path']),0),cv2.imread(str(capture/name/raw[i]['scene_path']),0),cfg);assert len(a)==saved[i]['tracks'],(name,i);d=homography_diagnostic(a,b,K,cfg['essential_ransac_px'],cfg['seed']) if len(a)>=8 else dict(available=False)
                if saved[i]['method']=='essential':
                    cv2.setRNGSeed(cfg['seed'])
                    _,emask=cv2.findEssentialMat(a,b,K,method=cv2.RANSAC,prob=.999,threshold=cfg['essential_ransac_px'],maxIters=2000)
                    assert emask is not None and int(emask.sum())==saved[i]['essential_inliers']
                    selected=emask.ravel()!=0
                    d['essential_subset_homography']=homography_diagnostic(a[selected],b[selected],K,cfg['essential_ransac_px'],cfg['seed']) if selected.sum()>=8 else dict(available=False)
                truth=truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose']);rows.append(dict(case=name,endpoint=i,observer_valid=saved[i]['valid'],observer_method=saved[i]['method'],observer_yaw_delta_deg=saved[i].get('yaw_delta_deg'),gt_yaw_delta_deg=truth,angle_error_deg=None if not saved[i]['valid'] else abs(saved[i]['yaw_delta_deg']-truth),essential_inliers=saved[i].get('essential_inliers'),grid_cells=saved[i].get('grid_cells'),homography=d))
            print('DIAGNOSED',name,flush=True)
        (out/'per_window.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');verify_freeze(runtime=True);artifact['status']='completed';(out/'completion.json').write_text(json.dumps(dict(complete=True,diagnostic_only=True,inference_changed=False)),encoding='utf-8')
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
