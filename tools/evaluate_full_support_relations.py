"""Frozen independent evaluation of full-support point/GT-relation readouts."""
import sys,json,shutil,time,argparse
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.spatial_relation_readout import predict as relation_predict
from mstd.local_structure_readout import features as local_features
from mstd.spatial_direction_readout import predict as legacy_predict,v1_features
from mstd.direction_field_audit import partition,audit_field,REGIONS
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.selfmotion import Camera,Motion
from mstd.reliability_scenes import plane_image
from mstd.learned_readout import predict as old_predict,eight_activity,UNITS
from mstd.motion_validity import scores
from mstd.reliability_replay import reduce_fields,replay
from mstd.calibration import file_sha256,inspect_stimulus,write_stimulus
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.readout_calibration import render_case
from check_learned_heading import GATE,load,model as make_mstd
from localize_ground_error import corner,angular
from run_mt_spatial_controls import register_run,append_index
PARENT='experiments/validation/20261123_185218__direction_spectrum_controls__py_rate_cpu__r01'
METHODS=['spectrum','point_only','relations']

def forward(model,x,raw=None,positions=None):
    if model.get('input_sampling')=='native5':
        if raw is None:raise ValueError('native sampling requires actual V1 tensor')
        x=local_features(raw,positions,'native5')
    return relation_predict(model,x) if model['kind']=='factorized_relation_v1' else legacy_predict(model,x)

def main():
    global METHODS
    ap=argparse.ArgumentParser();ap.add_argument('--fit',required=True);args=ap.parse_args();fit=ROOT/'experiments/validation'/args.fit
    freeze=load(fit/'freeze.json');assert file_sha256(fit/'models.json')==freeze['model_sha256'];assert all(file_sha256(ROOT/name)==sha for name,sha in freeze['frozen_sources'].items())
    fit_plan=load(fit/'plan.json');moment=fit_plan.get('validation_profile')=='vote_moments';diversity=fit_plan.get('validation_profile')=='texture_diversity';local=fit_plan.get('validation_profile')=='local_structure'
    if moment:METHODS=['point_baseline','continued_point','vote_moments']
    if diversity:METHODS=['point_baseline','continued_point','diverse_point']
    if local:METHODS=['historical8','pooled_refit','native_refit']
    fresh=freeze.get('fresh_validation_seeds',[34001,34002,34003,34004]);stem='local_structure_eval' if local else 'texture_diversity_eval' if diversity else 'vote_moment_readout_eval' if moment else 'full_support_relation_eval'
    started=time.monotonic();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/f'{stamp}__{stem}__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    inp=ROOT/'input/stimuli/selfmotion'/f'{stem}__80x80__f000040__dt50ms__v01__t{stamp}';inp.mkdir(parents=True,exist_ok=False)
    plan=dict(fit=args.fit,methods=METHODS,validation_profile='local_structure' if local else 'texture_diversity' if diversity else 'vote_moments' if moment else 'relations',fresh_seeds=fresh[:3],uniform_seed=fresh[3],reproduction_seeds=[14001,24001,29003],headings=[-7,0,7],speeds_mps=[1.5,3,6],
        frame_ms=50,frames=40,scored=[20,39],v1_center_delay=4,gt_use='Offline scoring/diagnostics ONLY; actual predictions complete before consulting labels.',
        field_metrics='v2 separates decoded/published directions and coverage; all regions vote without GT masks.',
        selection='Both fitted models fixed; no holdout tuning or GT selection',
        acceptance=dict(local_bin_mae=22.5,direction_coverage=.95,heading_valid_fraction=.95,heading_gap_to_same_model_oracle=1,static_false_publications=0),
        structure='Ideal horizontal slope1/bias0; neighbor targets are true differences, not consistency. Report without changing thresholds after results.')
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');shutil.copy2(ROOT/'src/mstd/direction_field_audit.py',out/'audit_source_snapshot.py')
    if local:models=dict(historical8=load(ROOT/fit_plan['base']/'models.json')['diverse_point'],**load(fit/'models.json'))
    elif moment or diversity:models=dict(point_baseline=load(ROOT/fit_plan['base']/'models.json')['point_only'],**load(fit/'models.json'))
    else:models=dict(spectrum=load(ROOT/PARENT/'candidates.json')['spectrum'],**load(fit/'models.json'))
    dump_json(out/'models.json',models)
    dump_json(out/'freeze.json',dict(model_sha256=file_sha256(out/'models.json'),fit_weights_sha256=freeze['model_sha256'],frozen_sources=freeze['frozen_sources']))
    gate=load(ROOT/GATE);camera=Camera();cfg=load(ROOT/PARENT/'mstd_config.json');dump_json(out/'mstd_config.json',cfg);net=make_mstd(ArrayOps(),cfg,80,80);v1=MotionEnergyV1(80,80,.05,'numpy','cpu')
    prior_folder=ROOT/load(ROOT/PARENT/'artifact.json')['input_paths'][0];prior_cases=load(prior_folder/'manifest.json')['cases'];old={c['seed']:c for c in prior_cases if c['split']=='reproduction'}
    tests=[]
    if moment or diversity or local:
        known=load(ROOT/'experiments/validation/20261123_194854__full_support_relation_eval__py_rate_cpu__r01/summary.json')
        for r in known:
            c=r['case']
            if c['kind']=='ground' and not c.get('static') and c['heading']==7:
                tests.append(dict(split='regression_plus7',kind='ground',seed=c['seed'],heading=7,speed=c['speed'],existing_path=c['stimulus'],existing_sha256=c['sha256']))
    if diversity or local:
        failures=load(ROOT/'experiments/validation/20261123_205435__vote_moment_readout_eval__py_rate_cpu__r01/summary.json')
        for r in failures:
            c=r['case']
            if c['kind']=='ground' and not c.get('static') and c['seed']==35002:
                tests.append(dict(split='regression_texture',kind='ground',seed=c['seed'],heading=c['heading'],speed=c['speed'],existing_path=c['stimulus'],existing_sha256=c['sha256']))
    tests += [dict(split='holdout',kind='ground',seed=seed,heading=h,speed=v) for seed in fresh[:3] for h in [-7,0,7] for v in [1.5,3,6]]
    tests += [dict(split='holdout',kind='uniform',seed=fresh[3],heading=None,angle=a,speed=v) for a in range(0,360,45) for v in [.125,.5,1]]
    tests += [dict(split='holdout',kind='ground',seed=seed,heading=None,speed=0,static=True) for seed in fresh[:3]]
    tests += [dict(split='reproduction',kind='ground',seed=seed,heading=0,speed=3) for seed in [14001,24001,29003]]
    records=[];summary=[];branches=METHODS+[k+'_gt_defined' for k in METHODS]
    for index,c in enumerate(tests):
        name=f'c{index:04d}_{c["split"]}';folder=out/name;folder.mkdir();motion=Motion(mode='static') if c.get('static') else Motion(speed_mps=c['speed'],heading_deg=c['heading'] or 0) if c['kind']=='ground' else None
        if c.get('existing_path'):dat=ROOT/c['existing_path'];sha=c['existing_sha256'];assert sha==file_sha256(dat)
        elif c['split']=='reproduction':dat=prior_folder/old[c['seed']]['stimulus'];sha=old[c['seed']]['sha256'];assert sha==file_sha256(dat)
        else:
            if c['kind']=='uniform':pixels,_,_=render_case(dict(width=80,height=80,frames=40,border=6),dict(seed=c['seed'],kind='texture',angle_deg=c['angle'],speed_px_frame=c['speed'],moving=True,photometric='steady'))
            else:pixels=np.stack([plane_image(camera,'ground',motion.pose(p*.05),c['seed']) for p in range(40)])
            dat=inp/(name+'.dat');write_stimulus(dat,80,80,(im.tobytes() for im in pixels));sha=file_sha256(dat)
            dump_json(dat.with_suffix('.dat.json'),dict(schema='full-support-relation-eval-v1',**c,width=80,height=80,frames=40,channels=1,frame_ms=50,intrinsics=camera.intrinsics,truth='Offline analytic projection only'))
            append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=80,height=80,frames=40,channels=1,sha256=sha,scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
        assert inspect_stimulus(dat)['frames']==40;case=dict(index=index,name=name,**c,stimulus=dat.relative_to(ROOT).as_posix(),sha256=sha);records.append(case);dump_json(folder/'case.json',case)
        v1.reset();images=[];reduced=[];audit_rows=[];core={k:[] for k in METHODS};full={k:[] for k in METHODS};cov={k:[] for k in METHODS};bin_values={k:[] for k in METHODS};max_delta=0.
        stream=(folder/'field_audit.jsonl').open('x',encoding='utf-8') if motion is not None else None
        try:
            for p,im in iter_stimulus(dat):
                images.append(im.copy());raw=v1.step(im,p*.05)
                if motion is None:
                    if p<20:continue
                    yy,xx=np.mgrid[p%2:80:2,p%2:80:2];xy=np.column_stack([xx.ravel(),yy.ravel()]);x=v1_features(raw,xy)
                    predictions={k:forward(m,x,raw,xy) for k,m in models.items()};theta=np.radians(c['angle']);d=np.array([np.cos(theta),np.sin(theta)])*c['speed'];prev=xy-d
                    valid=(prev[:,0]>=0)&(prev[:,0]<80)&(prev[:,1]>=0)&(prev[:,1]<80);interior=valid&(xy[:,0]>=6)&(xy[:,0]<74)&(xy[:,1]>=6)&(xy[:,1]<74)
                    gt=np.broadcast_to(d/max(np.linalg.norm(d),1e-12),(len(xy),2))
                    for k,v in predictions.items():e=angular(v,gt);core[k].append(e[interior]);full[k].append(e[valid]);cov[k].append(np.linalg.norm(v[valid],axis=1)>1e-12)
                    continue
                x=v1_features(raw).reshape(-1,420);x28=x[:,:84].reshape(-1,3,28).sum(axis=1);h=old_predict(gate['direction_readout'],x28);a=eight_activity(h);a/=1+a.sum(axis=1,keepdims=True)
                keep=(scores(gate,x28)>gate['threshold'])&(np.linalg.norm(h,axis=1)>1e-12);actual=np.moveaxis(((a@UNITS)*keep[:,None]).reshape(80,80,2),-1,0);amp=np.linalg.norm(actual,axis=0)
                predictions={k:forward(m,x,raw).reshape(80,80,2) for k,m in models.items()}
                fields=[np.moveaxis(v/np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-12),-1,0)*amp[None] for v in predictions.values()]
                labels=partition(camera,motion,p-4);gt=labels['gt'];truth=np.moveaxis(gt/np.maximum(np.linalg.norm(gt,axis=2,keepdims=True),1e-12),-1,0)*amp[None]
                diagnostics=[np.where(labels['defined'][None],truth,f) if p>=5 else f.copy() for f in fields];allfields=fields+diagnostics
                delta=max(float(abs(np.linalg.norm(f,axis=0)-amp).max()) for f in allfields);assert delta<1e-12;max_delta=max(max_delta,delta);reduced.append(reduce_fields(net,allfields,[actual]*len(allfields)))
                if p<20:continue
                ratio,contrast=corner(images[p-4]);core_mask=labels['legacy_core']&labels['defined']&(ratio>=.02)&(contrast>=5);defined=labels['defined']
                audits={k:audit_field(f,labels,net.templates,net.validity_config.local_evidence_threshold,decoded_prediction=predictions[k]) for k,f in zip(METHODS,fields)}
                for k,v in predictions.items():
                    e=angular(v,gt)
                    if core_mask.any():core[k].append(e[core_mask])
                    if defined.any():
                        full[k].append(e[defined]);bin_values[k].append(np.column_stack([np.linalg.norm(gt[defined],axis=1),e[defined],core_mask[defined],amp[defined]]))
                    cov[k].append((np.linalg.norm(v,axis=2)>1e-12)[labels['geometry_valid']])
                item=dict(frame=p,center_frame=p-4,models=audits);audit_rows.append(item);stream.write(json.dumps(item)+'\n')
                if p==30:np.savez_compressed(folder/'frame30.npz',input=images[p-4],gt=gt,defined=defined,region=labels['region'],amplitude=amp,**predictions)
        finally:
            if stream is not None:stream.close()
        result=dict(case=case,local={},mstd={},bins={},amplitude_max_delta=max_delta)
        for k in METHODS:
            ce=np.concatenate(core[k]) if core[k] else None;fe=np.concatenate(full[k]) if full[k] else None;coverage=np.concatenate(cov[k])
            result['local'][k]=dict(legacy_core_mae=float(ce.mean()) if ce is not None else None,all_defined_mae=float(fe.mean()) if fe is not None else None,direction_coverage=float(coverage.mean()))
            bins=[]
            if bin_values[k]:
                values=np.concatenate(bin_values[k])
                for lo,hi in zip([0,.125,.25,.5,.75,1,2],[.125,.25,.5,.75,1,2,4]):
                    mask=(values[:,0]>=lo)&(values[:,0]<hi);cm=mask&(values[:,2]>0)
                    if mask.any():bins.append(dict(low=lo,high=hi,n=int(mask.sum()),all_defined_mae=float(values[mask,1].mean()),legacy_core_mae=float(values[cm,1].mean()) if cm.any() else None))
            result['bins'][k]=bins
        if reduced:
            rows=replay(net,reduced,.05)
            with (folder/'estimates.jsonl').open('x',encoding='utf-8') as f:
                for p,states in enumerate(rows):f.write(json.dumps(dict(frame=p,center_frame=p-4,branches=dict(zip(branches,states))))+'\n')
            for j,k in enumerate(branches):
                stable=[r[j] for r in rows[20:]];valid=[r for r in stable if r['valid']]
                result['mstd'][k]=dict(frames=20,valid_frames=len(valid),candidate_mae=float(np.mean([abs(r['candidate_deg']-c['heading']) for r in stable])) if c['heading'] is not None else None,
                    formal_mae=float(np.mean([abs(r['alpha_x_deg']-c['heading']) for r in valid])) if valid and c['heading'] is not None else None)
            for p,item in enumerate(audit_rows,20):
                for j,k in enumerate(METHODS):
                    a=item['models'][k];state=rows[p][j];winner=state['winner_index'];score=sum(v['template_contribution'][winner] for v in a['regions'].values())
                    assert abs(max(score,0)-state['template_scores'][winner])<1e-10;assert abs(a['uniform_score']-state['validity']['uniform_score'])<1e-10
        summary.append(result);dump_json(out/'summary_partial.json',summary)
        if (index+1)%6==0:print('[relation eval]',index+1,'/',len(tests),flush=True)
    assert all(file_sha256(ROOT/n)==sha for n,sha in freeze['frozen_sources'].items());assert file_sha256(out/'models.json')==load(out/'freeze.json')['model_sha256']
    dump_json(out/'summary.json',summary);dump_json(inp/'manifest.json',dict(plan=plan,cases=records));dump_json(out/'completion.json',dict(complete=True,cases=len(tests),wall_seconds=time.monotonic()-started,weights_frozen=True,no_gt_in_actual_output=True))
    for folder,kind in [(inp,'stimulus'),(out,'validation')]:register_run(folder,dict(schema='mstd-artifact-v1',id=folder.name,kind=kind,status='completed',parent_run_ids=[args.fit,Path(PARENT).name],stimulus_ids=[inp.name],input_paths=[inp.relative_to(ROOT).as_posix()],input_sha256=file_sha256(inp/'manifest.json'),notes='Independent'+','.join(map(str,fresh))+' and original failure regression; fixed '+plan['validation_profile']+' readout controls; V1/strength/gate/MSTd frozen, GT offline only.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
