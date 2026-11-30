"""Post-acceptance diagnostic only: saved replay and explicitly GT-assisted controls."""
import sys,json,csv,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from time_interface_acceptance import load,verify_freeze
from prototypes.time_aware_rotation_v02 import symmetric_rotation_pixels
from prototypes.rotation_constrained_mt_v02 import image_displacement,rotational_displacement
from diagnostic_rotation_adapter import compensate
from run_rotation_constrained_mt import mst_model,step
from run_holdout_yaw_observer import truth_delta
from run_airsim_rotation_baseline import read_rows
from analyze_airsim_baseline import array
from mstd.readout import heading_readout
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def recovery(rows,gt):
    for i in range(37,98):
        if all(rows[j]['bearing_valid'] and abs(rows[j]['candidate_alpha_x_deg']-gt[j]['expected_heading_deg'])<=2 for j in range(i,i+3)):return i-37
    return None

def main():
    import cv2;cv2.setNumThreads(1)
    verify_freeze();parent=Path(sys.argv[1]).resolve();parent.relative_to(ROOT);p=load(parent/'plan.json');run=ROOT/p['neural_run'];capture=ROOT/p['source_capture'];plan=load(run/'plan.json');bundle=ROOT/plan['bundle'];k=plan['intrinsics'];cfg=load(ROOT/'configs/prototypes/rotation_constrained_mt_v02.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__time_interface_recovery_diagnosis__numpy_cpu__r01');out.mkdir(exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[parent.name,run.name],stimulus_ids=[],input_paths=[parent.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'per_condition.json'),notes='Post-acceptance diagnosis on now-development data; GT rotation and image-direction branches are diagnostic controls, never acceptance or deployable candidates; no parameter changes.')
    summaries=[];tables={}
    try:
        shutil.copy2(__file__,out/'diagnostic_snapshot.py')
        for name in ['mixed_smooth_hp003_left','mixed_smooth_hm003_right']:
            c=next(c for c in plan['cases'] if c['name']==name);truth=read_rows(bundle/c['truth']);raw=read_rows(capture/name/'frames.jsonl');saved=load(parent/(name+'__candidate.json'));diags=load(parent/(name+'__diagnostics.json'));obs=load(parent/(name+'__estimated_observations.json'));mc=load(run/name/'model_config.json');old=read_rows(run/name/'estimates.jsonl')
            variants=['replay','gt_rotation_only','image_direction_only','gt_rotation_and_image_direction'];models={v:mst_model(320,96,k,mc) for v in variants};records={v:[] for v in variants};v=array(run/name,'mt_vectors');prob=array(run/name,'heading_weighting_confidence');dat=np.memmap(bundle/c['dat'],dtype='u1',offset=25,mode='r',shape=(100,96,320));table=[];cache={}
            try:
                for i in range(100):
                    center=max(0,i-4)
                    if center not in cache:
                        f,fm=image_displacement(np.array(dat[center]),np.array(dat[center+1]),cfg);b,bm=image_displacement(np.array(dat[center]),np.array(dat[center-1]),cfg) if center else (-f,fm);cache[center]=((f-b)/2,fm&bm)
                    flow,mask=cache[center];o=diags[i]['candidate_observation'];rot=symmetric_rotation_pixels(320,96,k,o,104) if o['valid'] else None
                    forward=truth_delta(raw[center]['scene_pose'],raw[center+1]['scene_pose']);backward=truth_delta(raw[center]['scene_pose'],raw[center-1]['scene_pose']) if center else -forward
                    exact=(rotational_displacement(320,96,k,forward/.104,104)-rotational_displacement(320,96,k,backward/.104,104))/2;rate=(forward-backward)/(.208)
                    for version in variants:
                        oracle='gt_rotation' in version;image='image_direction' in version
                        observed=dict(o,yaw_rate_deg_s=rate) if oracle and o['valid'] else o
                        vec,d=compensate(v[i],prob[i],flow,mask,k,observed,cfg,reference_direction=image,rotation_pixels=exact if oracle else rot)
                        records[version].append(step(models[version],vec,prob[i],old[i]['mt_evidence'],v[i],i,d['rotation_dominant']))
                    scores=saved[i]['template_scores'];model=models['replay'];instant=heading_readout(scores,model.centers,model.spec,int(np.argmax(scores)),True,model.readout_config)['alpha_x_deg']
                    row=dict(frame=i,center_frame=center,gt_current=truth[i]['expected_heading_deg'],gt_center=truth[center]['expected_heading_deg'],raw_window_rate=obs[i].get('yaw_rate_deg_s'),raw_window_gt=None if i<4 else truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose'])/.416,fitted_rate=o.get('yaw_rate_deg_s'),target_symmetric_gt_rate=rate,filter_mode=o.get('filter_mode','invalid'),applied=diags[i]['candidate']['applied'],reason=diags[i]['candidate']['reason'],scale_weight_fraction=diags[i]['candidate']['scale_weight_fraction'],instant_heading=instant,instant_current_error=abs(instant-truth[i]['expected_heading_deg']))
                    for version in variants:row[version+'_error']=abs(records[version][-1]['candidate_alpha_x_deg']-truth[i]['expected_heading_deg'])
                    table.append(row)
                maxdiff=max(abs(a['candidate_alpha_x_deg']-b['candidate_alpha_x_deg']) for a,b in zip(records['replay'],saved));assert maxdiff<.001 and all(a['bearing_valid']==b['bearing_valid'] for a,b in zip(records['replay'],saved)),maxdiff
            finally:v._mmap.close();prob._mmap.close();dat._mmap.close()
            with (out/(name+'__frames.csv')).open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,list(table[0]));w.writeheader();w.writerows(table)
            (out/(name+'__controls.json')).write_text(json.dumps(records,indent=2),encoding='utf-8');tables[name]=table
            summary=dict(case=name,replay_max_difference_deg=maxdiff,controls={version:dict(start_recovery_frames=recovery(rr,truth),current_mae_37_51=float(np.mean([abs(rr[i]['candidate_alpha_x_deg']-truth[i]['expected_heading_deg']) for i in range(37,52)]))) for version,rr in records.items()});summaries.append(summary);print(json.dumps(summary),flush=True)
        (out/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,axes=plt.subplots(3,2,figsize=(14,10),constrained_layout=True)
        for col,(name,table) in enumerate(tables.items()):
            t=table[24:54];x=[r['frame'] for r in t];ax=axes[0,col];ax.plot(x,[r['fitted_rate'] for r in t],label='estimated fitted/median');ax.plot(x,[r['target_symmetric_gt_rate'] for r in t],label='GT symmetric interval');ax.set_title(name);ax.set_ylabel('yaw rate deg/s');ax.legend(fontsize=8)
            ax=axes[1,col]
            for version in ['replay','gt_rotation_only','image_direction_only','gt_rotation_and_image_direction']:ax.plot(x,[r[version+'_error'] for r in t],label=version)
            ax.axhline(2,color='black',ls=':');ax.legend(fontsize=7);ax.set_ylabel('current error deg')
            ax=axes[2,col];ax.plot(x,[r['replay_error'] for r in t],label='temporal MSTd');ax.plot(x,[r['instant_current_error'] for r in t],label='instantaneous score readout');ax.axhline(2,color='black',ls=':');ax.legend(fontsize=8);ax.set_ylabel('current error deg')
            for ax in axes[:,col]:ax.axvline(37,color='gray',ls='--');ax.axvline(45,color='gray',ls=':');ax.grid(alpha=.2);ax.set_xlabel('output frame')
        fig.savefig(out/'diagnostic_curves.png',dpi=150);plt.close(fig)
        verify_freeze();artifact['status']='completed';(out/'completion.json').write_text(json.dumps(dict(complete=True,diagnostic_only=True,parent_acceptance_passed=False,parent_acceptance_modified=False)),encoding='utf-8')
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    print('OUTPUT',out)

if __name__=='__main__':main()
