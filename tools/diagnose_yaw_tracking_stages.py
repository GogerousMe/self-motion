"""Trace cumulative LK rejection by source-image cell; frozen thresholds unchanged."""
import sys,json,csv,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from time_interface_acceptance import load,verify_freeze
from prototypes.image_relative_yaw_v03 import balanced_features
from run_airsim_rotation_baseline import read_rows
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def main():
    cv2.setNumThreads(1);verify_freeze();parent=Path(sys.argv[1]).resolve();parent.relative_to(ROOT);capture=ROOT/load(parent/'plan.json')['source_capture'];cfg=load(ROOT/'configs/prototypes/image_relative_yaw_v03.json');stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__yaw_tracking_stage_audit__opencv_cpu__r01');out.mkdir(exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[parent.name,'20261130_201440__yaw_observer_failure_trace__opencv_cpu__r01'],stimulus_ids=[],input_paths=[capture.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'per_condition.json'),notes='Frozen LK stage audit: cumulative/first-failure counts by source cell, diagnostics only; no changed gates or tracker.')
    summaries=[];cells=[]
    try:
        shutil.copy2(__file__,out/'runner_snapshot.py')
        for name in ['mixed_smooth_hp003_left','mixed_smooth_hm003_right']:
            raw=read_rows(capture/name/'frames.jsonl');saved=load(parent/(name+'__estimated_observations.json'))
            for i in range(24,54):
                previous=cv2.imread(str(capture/name/raw[i-4]['scene_path']),0);current=cv2.imread(str(capture/name/raw[i]['scene_path']),0);a=balanced_features(previous,cfg)
                b,s,err=cv2.calcOpticalFlowPyrLK(previous,current,a,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
                back,sb,berr=cv2.calcOpticalFlowPyrLK(current,previous,b,None,winSize=(21,21),maxLevel=3)
                aa=a.reshape(-1,2);bb=b.reshape(-1,2);fb=np.linalg.norm(back.reshape(-1,2)-aa,axis=1);f=s.ravel()!=0;both=f&(sb.ravel()!=0);consistent=both&(fb<=cfg['forward_backward_px']);inside=(bb[:,0]>=2)&(bb[:,0]<638)&(bb[:,1]>=2)&(bb[:,1]<190);kept=consistent&inside
                stages=dict(detected=np.ones(len(a),dtype=bool),forward=f,backward=both,fb_consistent=consistent,kept=kept)
                source_cell=np.minimum((aa[:,0]/640*4).astype(int),3)+4*np.minimum((aa[:,1]/192*3).astype(int),2)
                counts={k:int(v.sum()) for k,v in stages.items()};counts['covered_cells']=len(np.unique(source_cell[kept]));assert counts['kept']==saved[i]['forward_backward_kept'] and counts['covered_cells']==saved[i]['grid_cells'],(name,i)
                first_failure=np.where(~f,0,np.where(~both,1,np.where(~consistent,2,np.where(~kept,3,4))))
                unique=np.bincount(first_failure,minlength=5);assert int(unique.sum())==len(a)
                item=dict(case=name,frame=i,**counts,forward_rejected=int(unique[0]),backward_rejected=int(unique[1]),fb_rejected=int(unique[2]),boundary_rejected=int(unique[3]),fb_median_after_status=float(np.median(fb[both])) if both.any() else None,forward_displacement_median_after_status=float(np.median(np.linalg.norm(bb[f]-aa[f],axis=1))) if f.any() else None)
                summaries.append(item)
                for cell in range(12):
                    mask=source_cell==cell;counts_cell={k:int((v&mask).sum()) for k,v in stages.items()};cc=np.bincount(first_failure[mask],minlength=5)
                    cells.append(dict(case=name,frame=i,row=cell//4,col=cell%4,**counts_cell,forward_rejected=int(cc[0]),backward_rejected=int(cc[1]),fb_rejected=int(cc[2]),boundary_rejected=int(cc[3])))
                if i in [37,38,39,40]:
                    np.savez_compressed(out/(name+f'__f{i:06d}_points.npz'),source_xy=aa,target_xy=bb,fb_error_px=fb,first_failure=first_failure,source_cell=source_cell)
                    panel=np.full((696,1280,3),20,dtype='u1');titles=['detected','forward rejected','backward rejected','FB rejected','boundary rejected','kept'];masks=[np.ones(len(a),bool)]+[first_failure==j for j in [0,1,2,3,4]];colors=[(210,210,210),(50,50,240),(40,150,240),(20,220,240),(220,60,220),(80,220,80)]
                    for j,(title,mask,color) in enumerate(zip(titles,masks,colors)):
                        x=(j%2)*640;y=(j//2)*232;im=cv2.cvtColor(previous,cv2.COLOR_GRAY2BGR)
                        for pt in aa[mask]:cv2.circle(im,tuple(np.rint(pt).astype(int)),2,color,1)
                        for gx in [160,320,480]:cv2.line(im,(gx,0),(gx,191),(110,110,110),1)
                        for gy in [64,128]:cv2.line(im,(0,gy),(639,gy),(110,110,110),1)
                        panel[y+32:y+224,x:x+640]=im;cv2.putText(panel,f'{title}: {int(mask.sum())}',(x+8,y+23),cv2.FONT_HERSHEY_SIMPLEX,.6,color,1,cv2.LINE_AA)
                    cv2.imwrite(str(out/(name+f'__f{i:06d}_stages.png')),panel)
            print('AUDITED',name,flush=True)
        for file,rows in [('per_frame.csv',summaries),('per_cell.csv',cells)]:
            with (out/file).open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
        (out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8');verify_freeze();artifact['status']='completed';(out/'completion.json').write_text(json.dumps(dict(complete=True,reproduced_all_saved_counts=True,diagnostic_only=True)),encoding='utf-8')
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
