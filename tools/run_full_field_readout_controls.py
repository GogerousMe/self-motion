"""Full-support direction audit and one label-free shared-gain correction."""
import sys,json,copy,shutil,random,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.spatial_direction_readout import predict,v1_features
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
TRAIN='experiments/validation/20261123_182039__spatial_direction_diagnostic__py_rate_cpu__r01'
METHODS=['old_context','spectrum','shared_gain']

def main():
    started=time.monotonic();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'experiments/validation'/f'{stamp}__full_field_readout_controls__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    inp=ROOT/'input/stimuli/selfmotion'/f'full_field_readout_controls__80x80__f000040__dt50ms__v01__t{stamp}';inp.mkdir(parents=True,exist_ok=False)
    plan=dict(parent=PARENT,methods=METHODS,no_new_supervised_training=True,gt_use='Offline scoring/diagnostic oracle only, never actual inference or parameter fitting',
        modification='Single gain per full420 neighborhood preserves all slot/block/channel ratios; below training1pct rate, raw legacy features are kept. Not a spatial smoother or motion gate.',
        input_statistics='median patch mean rate and1st percentile, computed ONLY from archived training input features, not targets/case labels',
        regression_seeds=[32001,32002,32003],fresh_seeds=[33001,33002,33003],uniform_seed=33004,reproduction_seeds=[14001,24001,29003],
        headings=[-7,0,7],speeds_mps=[1.5,3,6],uniform_speeds_px=[.125,.5,1],frame_ms=50,frames=40,scored=[20,39],v1_delay=4,
        selection='No parameter search; one shared-gain candidate, fixed before all evaluation; old and per-population spectrum references retained',
        coverage='All6400 pixels partitioned, all remain in actual MSTd input. Unknown direction backgrounds not scored as0deg.',
        structure='GT neighbor differences, horizontal expansion sign/slope, horizontal bias and left/right signs; uniform flow must not pass expansion metric.',
        diagnostics='Per-model GT direction oracle on all GT-defined pixels preserves candidate direction everywhere else. Never used as actual output.',
        acceptance=dict(local_bin_mae=22.5,direction_coverage=.95,heading_valid_fraction=.95,heading_gap_to_per_model_oracle=1,static_false_publications=0))
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py')
    for name in ['spatial_direction_readout.py','direction_field_audit.py']:shutil.copy2(ROOT/'src/mstd'/name,out/(name+'.snapshot'))
    paths=['src/mstd/v1.py','src/mstd/motion_validity.py','src/mstd/tensor_pipeline.py','src/mstd/mstd.py','src/mstd/readout.py','src/mstd/validity.py','src/mstd/heading_feedback.py',GATE,TRAIN+'/candidates.json',PARENT+'/candidates.json']
    frozen={p:file_sha256(ROOT/p) for p in paths};dump_json(out/'frozen_sources.json',frozen)
    # Intentionally do not read the archived targets or use any GT to choose
    # the gain reference or input-domain floor.
    a=np.load(ROOT/TRAIN/'train_samples.npz');rate=a['features'].astype(float).mean(axis=1);positive=rate[rate>0]
    reference=float(np.median(positive));floor=float(np.quantile(positive,.01));old=load(ROOT/TRAIN/'candidates.json')['global_context']
    candidate=copy.deepcopy(old);candidate.update(feature_encoding='shared_patch_gain',reference_rate=reference,minimum_rate=floor,role='label_free_readout_candidate')
    models=dict(old_context=old,spectrum=load(ROOT/PARENT/'candidates.json')['spectrum'],shared_gain=candidate)
    dump_json(out/'models.json',models);dump_json(out/'freeze.json',dict(model_sha256=file_sha256(out/'models.json'),frozen_sources=frozen,
        reference_rate=reference,minimum_rate=floor,reference_from_inputs_only=True,training_inputs_sha256=file_sha256(ROOT/TRAIN/'train_samples.npz'),no_target_read=True,fresh_seeds=[33001,33002,33003,33004]))
    print('[frozen] reference_rate',reference,'minimum_rate',floor,'no new training',flush=True)
    gate=load(ROOT/GATE);cfg=load(ROOT/PARENT/'mstd_config.json');dump_json(out/'mstd_config.json',cfg);camera=Camera();net=make_mstd(ArrayOps(),cfg,80,80);v1=MotionEnergyV1(80,80,.05,'numpy','cpu')
    old_art=load(ROOT/PARENT/'artifact.json');old_folder=ROOT/old_art['input_paths'][0];old_cases=load(old_folder/'manifest.json')['cases']
    known={(c['seed'],c['kind'],c.get('heading'),c['speed'],bool(c.get('static'))):c for c in old_cases}
    tests=[]
    for seed in [32001,32002,32003]:
        for h in [-7,0,7]:
            for speed in [1.5,3,6]:tests.append(dict(split='regression',seed=seed,kind='ground',heading=h,speed=speed))
    for seed in [33001,33002,33003]:
        for h in [-7,0,7]:
            for speed in [1.5,3,6]:tests.append(dict(split='holdout',seed=seed,kind='ground',heading=h,speed=speed))
    tests += [dict(split='holdout',seed=33004,kind='uniform',heading=None,angle=angle,speed=speed) for angle in range(0,360,45) for speed in [.125,.5,1]]
    tests += [dict(split='holdout',seed=seed,kind='ground',heading=None,speed=0,static=True) for seed in [33001,33002,33003]]
    tests += [dict(split='reproduction',seed=seed,kind='ground',heading=0,speed=3) for seed in [14001,24001,29003]]
    summary=[];records=[];branches=METHODS+[k+'_gt_defined' for k in METHODS]
    for index,c in enumerate(tests):
        name=f'c{index:04d}_{c["split"]}';folder=out/name;folder.mkdir();motion=None
        if c['kind']=='ground':motion=Motion(mode='static') if c.get('static') else Motion(speed_mps=c['speed'],heading_deg=c['heading'])
        if c['split'] in ('regression','reproduction'):
            k=(c['seed'],c['kind'],c['heading'],c['speed'],bool(c.get('static')));source_case=known[k];dat=old_folder/source_case['stimulus'];sha=source_case['sha256']
            assert file_sha256(dat)==sha
        else:
            if c['kind']=='uniform':
                pixels,_,_=render_case(dict(width=80,height=80,frames=40,border=6),dict(seed=c['seed'],kind='texture',angle_deg=c['angle'],speed_px_frame=c['speed'],moving=True,photometric='steady'))
            else:pixels=np.stack([plane_image(camera,'ground',motion.pose(p*.05),c['seed']) for p in range(40)])
            dat=inp/(name+'.dat');write_stimulus(dat,80,80,(im.tobytes() for im in pixels));sha=file_sha256(dat)
            dump_json(dat.with_suffix('.dat.json'),dict(schema='full-field-readout-input-v1',**c,width=80,height=80,frames=40,channels=1,frame_ms=50,intrinsics=camera.intrinsics,truth='Analytic projection, offline only'))
            append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=80,height=80,frames=40,channels=1,sha256=sha,scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
        assert inspect_stimulus(dat)['frames']==40
        case=dict(index=index,name=name,**c,stimulus=dat.relative_to(ROOT).as_posix(),sha256=sha);records.append(case);dump_json(folder/'case.json',case)
        v1.reset();reduced=[];frame_audits=[];core_errors={k:[] for k in METHODS};full_errors={k:[] for k in METHODS};coverage={k:[] for k in METHODS};amplitude_delta=0.;images=[]
        audit_stream=(folder/'field_audit.jsonl').open('x',encoding='utf-8') if motion is not None else None
        try:
            for p,im in iter_stimulus(dat):
                images.append(im.copy());raw=v1.step(im,p*.05)
                if motion is None:
                    if p<20:continue
                    yy,xx=np.mgrid[6:74:2,6:74:2];xy=np.column_stack([xx.ravel(),yy.ravel()]);x=v1_features(raw,xy)
                    theta=np.radians(c['angle']);gt=np.broadcast_to([np.cos(theta),np.sin(theta)],(len(xy),2))
                    for key,m in models.items():
                        v=predict(m,x);core_errors[key].append(angular(v,gt));coverage[key].append(np.linalg.norm(v,axis=1)>1e-12)
                    continue
                x=v1_features(raw).reshape(-1,420);x28=x[:,:84].reshape(-1,3,28).sum(axis=1);head=old_predict(gate['direction_readout'],x28)
                a8=eight_activity(head);a8/=1+a8.sum(axis=1,keepdims=True);keep=(scores(gate,x28)>gate['threshold'])&(np.linalg.norm(head,axis=1)>1e-12)
                raw_field=np.moveaxis(((a8@UNITS)*keep[:,None]).reshape(80,80,2),-1,0);amp=np.linalg.norm(raw_field,axis=0)
                predictions={k:predict(m,x).reshape(80,80,2) for k,m in models.items()}
                fields=[np.moveaxis(v/np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-12),-1,0)*amp[None] for v in predictions.values()]
                # GT is first consulted AFTER all actual fields are complete.
                labels=partition(camera,motion,p-4);gt=labels['gt'];truth=np.moveaxis(gt/np.maximum(np.linalg.norm(gt,axis=2,keepdims=True),1e-12),-1,0)*amp[None]
                diagnostic=[np.where(labels['defined'][None],truth,field) if p>=5 else field.copy() for field in fields]
                allfields=fields+diagnostic;delta=max(float(abs(np.linalg.norm(f,axis=0)-amp).max()) for f in allfields);assert delta<1e-12;amplitude_delta=max(amplitude_delta,delta)
                reduced.append(reduce_fields(net,allfields,[raw_field]*len(allfields)))
                if p<20:continue
                ratio,contrast=corner(images[p-4]);scored=labels['legacy_core']&(ratio>=.02)&(contrast>=5)&labels['defined']
                audits={key:audit_field(field,labels,net.templates,net.validity_config.local_evidence_threshold) for key,field in zip(METHODS,fields)}
                shared_supported=(x.mean(axis=1)>=floor).reshape(80,80)
                for j,key in enumerate(METHODS):
                    e=angular(predictions[key],gt)
                    if scored.any():core_errors[key].append(e[scored])
                    if labels['defined'].any():full_errors[key].append(e[labels['defined']])
                    coverage[key].append((np.linalg.norm(predictions[key],axis=2)>1e-12)[labels['geometry_valid']])
                    for region_name,entry in audits[key]['regions'].items():
                        mask=labels['region']==REGIONS.index(region_name);entry['shared_gain_supported_pixels']=int((mask&shared_supported).sum())
                item=dict(frame=p,center_frame=p-4,models=audits);frame_audits.append(item);audit_stream.write(json.dumps(item)+'\n')
                if p==30:
                    np.savez_compressed(folder/'frame30.npz',input=images[p-4],gt=gt,defined=labels['defined'],geometry_valid=labels['geometry_valid'],region=labels['region'],amplitude=amp,**predictions)
        finally:
            if audit_stream is not None:audit_stream.close()
        report=dict(case=case,local={},mstd={},amplitude_max_delta=amplitude_delta)
        for key in METHODS:
            err=np.concatenate(core_errors[key]) if core_errors[key] else None;full=np.concatenate(full_errors[key]) if full_errors[key] else None;cov=np.concatenate(coverage[key])
            report['local'][key]=dict(legacy_core_mae=float(err.mean()) if err is not None else None,all_defined_mae=float(full.mean()) if full is not None else None,direction_coverage=float(cov.mean()))
        if reduced:
            rows=replay(net,reduced,.05)
            with (folder/'estimates.jsonl').open('x',encoding='utf-8') as f:
                for p,states in enumerate(rows):f.write(json.dumps(dict(frame=p,center_frame=p-4,branches=dict(zip(branches,states))))+'\n')
            for j,key in enumerate(branches):
                stable=[r[j] for r in rows[20:]];valid=[r for r in stable if r['valid']]
                report['mstd'][key]=dict(frames=20,valid_frames=len(valid),candidate_mae=float(np.mean([abs(r['candidate_deg']-c['heading']) for r in stable])) if c['heading'] is not None else None,
                    formal_mae=float(np.mean([abs(r['alpha_x_deg']-c['heading']) for r in valid])) if valid and c['heading'] is not None else None)
            # Decompositions must reconstruct the native instantaneous score
            # at the winner selected by the unchanged temporal competition.
            for p,item in enumerate(frame_audits,20):
                for j,key in enumerate(METHODS):
                    a=item['models'][key];state=rows[p][j];winner=state['winner_index']
                    contribution=sum(v['template_contribution'][winner] for v in a['regions'].values())
                    assert abs(max(contribution,0)-state['template_scores'][winner])<1e-10
                    assert abs(a['uniform_score']-state['validity']['uniform_score'])<1e-10
        summary.append(report);dump_json(out/'summary_partial.json',summary)
        if (index+1)%6==0:print('[full-field]',index+1,'/',len(tests),flush=True)
    assert frozen=={p:file_sha256(ROOT/p) for p in frozen}
    assert file_sha256(out/'models.json')==load(out/'freeze.json')['model_sha256']
    dump_json(out/'summary.json',summary);dump_json(inp/'manifest.json',dict(plan=plan,cases=records));dump_json(out/'completion.json',dict(complete=True,cases=len(tests),wall_seconds=time.monotonic()-started,no_new_training=True,gt_not_used_by_actual_models=True,frozen_sources_unchanged=True))
    for folder,kind in [(inp,'stimulus'),(out,'validation')]:register_run(folder,dict(schema='mstd-artifact-v1',id=folder.name,kind=kind,status='completed',parent_run_ids=[Path(PARENT).name],stimulus_ids=[inp.name],input_paths=[inp.relative_to(ROOT).as_posix()],input_sha256=file_sha256(inp/'manifest.json'),notes='Full spatial support and GT-difference diagnostics; one label-free shared-gain correction, old weights/V1/gate/amplitude/MSTd frozen, unknown directions not fabricated.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
