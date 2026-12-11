"""Full 11-case development observer comparison; geometry gates and window frozen."""
import json,sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from prototypes.image_relative_yaw_chain_v01 import estimate
from run_holdout_yaw_observer import truth_delta
from run_airsim_rotation_baseline import read_rows
from time_interface_acceptance import load,verify_freeze
from prepare_airsim_heading_stimuli import intrinsics_from_projection,verify_checksums
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def metrics(rows,raw):
    ids=[i for i in range(20,100) if rows[i]['valid']];errors=[abs(rows[i]['yaw_rate_deg_s']-truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose'])/.416) for i in ids];signs=[]
    for i in ids:
        gt=truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose'])/.416
        if abs(gt)>=.3:signs.append(rows[i]['yaw_rate_deg_s']*gt>0)
    return dict(valid=len(ids),total=80,mae=float(np.mean(errors)) if errors else None,p95=float(np.percentile(errors,95)) if errors else None,sign_correct=float(np.mean(signs)) if signs else None)

def main():
    cv2.setNumThreads(1);verify_freeze();parent=Path(sys.argv[1]).resolve();parent.relative_to(ROOT);p=load(parent/'plan.json');capture=ROOT/p['source_capture'];neural=load(ROOT/p['neural_run']/'plan.json');cfg=load(ROOT/'configs/prototypes/image_relative_yaw_v03.json');k=intrinsics_from_projection(load(capture/'camera_info.json')['scene_projection_matrix'],640,192);verified=verify_checksums(capture)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__yaw_tracking_chain_development__opencv_cpu__r01');out.mkdir(exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[parent.name,capture.name],stimulus_ids=[],input_paths=[parent.relative_to(ROOT).as_posix(),capture.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'plan.json'),notes='Development direct 4-frame vs four 1-frame hops. Same endpoint geometry/FB/coverage/rotation gates. No neural or heading acceptance claimed.')
    files=['tools/prototypes/image_relative_yaw_chain_v01.py','tools/check_yaw_tracking_chain.py','tests/test_image_relative_yaw_chain.py'];(out/'plan.json').write_text(json.dumps(dict(cfg=cfg,source_capture=p['source_capture'],parent=p,source_files_verified=verified,development_only=True,files_sha256={f:file_sha256(ROOT/f) for f in files},comparison='Same initial balanced points, no replenishment; per-hop status required and final full-interval FB<=.5px; geometry still estimates endpoints over .416s'),indent=2),encoding='utf-8')
    for f in files:shutil.copy2(ROOT/f,out/Path(f).name)
    summaries=[]
    try:
        for c in neural['cases']:
            name=c['name'];raw=read_rows(capture/name/'frames.jsonl');images=[cv2.imread(str(capture/name/r['scene_path']),0) for r in raw];assert len(images)==100 and all(im is not None and im.shape==(192,640) for im in images);old=load(parent/(name+'__estimated_observations.json'));new=[]
            for i in range(100):
                r=dict(valid=False,reason='observer_warmup',method='unavailable') if i<4 else estimate(images[i-4:i+1],k,cfg);new.append(dict(frame=i,**r))
                if (i+1)%25==0:print('CHAIN',name,i+1,flush=True)
            (out/(name+'__observations.json')).write_text(json.dumps(new,indent=2),encoding='utf-8');m=dict(case=name,direct=metrics(old,raw),chain=metrics(new,raw),old_invalid_new_valid=sum(not old[i]['valid'] and new[i]['valid'] for i in range(20,100)),old_valid_new_invalid=sum(old[i]['valid'] and not new[i]['valid'] for i in range(20,100)))
            pair=[i for i in range(20,100) if old[i]['valid'] and new[i]['valid']]
            m['paired_valid']=len(pair)
            for label,rows in [('direct',old),('chain',new)]:m[label]['paired_mae']=float(np.mean([abs(rows[i]['yaw_rate_deg_s']-truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose'])/.416) for i in pair])) if pair else None
            m['focus']=[dict(frame=i,direct_valid=old[i]['valid'],direct_cells=old[i].get('grid_cells'),direct_tracks=old[i].get('tracks'),chain_valid=new[i]['valid'],chain_cells=new[i].get('grid_cells'),chain_tracks=new[i].get('tracks'),chain_reason=new[i].get('reason'),chain_rate=new[i].get('yaw_rate_deg_s'),truth_rate=truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose'])/.416) for i in [38,39]]
            summaries.append(m);(out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8');print('RESULT',json.dumps(m),flush=True)
        verify_freeze();artifact['status']='completed';(out/'completion.json').write_text(json.dumps(dict(complete=True,development_only=True,heading_evaluated=False)),encoding='utf-8')
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
