"""Staged local direction-confidence study. No GT feature inputs or test tuning."""
import argparse,json,sys,shutil,hashlib
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import GATE,load,model as make_mstd
from mstd.reliability_scenes import camera_for,fixed_world,frame,samples,cases
from mstd.direction_reliability import FEATURES,observable_fields,confidence
from mstd.reliability_replay import reduce_fields,replay
from mstd.motion_validity import fit_logistic,classifier_logits,sigmoid
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.calibration import write_stimulus,inspect_stimulus,file_sha256
from mstd.localization import sample_field
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig
from run_mt_spatial_controls import register_run,append_index
from inspect_direction_reliability import relation

GATE_SHA='98b18322b188680a8da1c2d7a9cba7469098d9b0964324bdec123bafc266e71f'
BRANCHES=['native','equal','reliable_equal','reliable_native']

def stamp():return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19]

def config(camera):
    return dict(intrinsics=camera.intrinsics,mstd_template_count=9,mstd_dynamics=vars(DynamicsConfig()),
        mstd_validity=vars(ValidityConfig(mode='geometry_support')),mstd_readout=vars(ReadoutConfig(mode='local_quadratic')))

def write_artifact(folder,kind,parents,notes,inputs):
    register_run(folder,dict(schema='mstd-artifact-v1',id=folder.name,kind=kind,status='completed',parent_run_ids=parents,
        stimulus_ids=[],input_paths=inputs,input_sha256={p:file_sha256(ROOT/p) for p in inputs if (ROOT/p).is_file()},notes=notes))

def prepare(split):
    wide=split.startswith('wide');camera=camera_for(160,48) if wide else camera_for();dt=104 if split=='wide104' else 50
    sid=f'reliability_coverage_{split}__{camera.width}x{camera.height}__f000040__dt{dt}ms__v01__t{stamp()}'
    folder=ROOT/'input/stimuli/selfmotion'/sid;folder.mkdir(parents=True,exist_ok=False)
    entries=cases(split);initial={}
    for c in entries:
        motion=__import__('mstd.selfmotion',fromlist=['Motion']).Motion(mode='static') if c['static'] else __import__('mstd.selfmotion',fromlist=['Motion']).Motion(speed_mps=c['speed_mps'],heading_deg=c['heading_deg'])
        world=fixed_world(camera,c['seed']);images=[frame(camera,c['scene'],motion,i,dt,c['seed'],world) for i in range(40)]
        key=(c['seed'],c['scene']);digest=hashlib.sha256(images[0].tobytes()).hexdigest()
        if key in initial and initial[key]!=digest:raise ValueError('unpaired initial image')
        initial[key]=digest
        if c['static'] and any(not np.array_equal(image,images[0]) for image in images):raise ValueError('static changed')
        dat=folder/(c['name']+'.dat');write_stimulus(dat,camera.width,camera.height,(im.tobytes() for im in images))
        info=inspect_stimulus(dat)
        if info['frames']!=40:raise ValueError('frame count')
        truth=folder/(c['name']+'.truth.jsonl')
        truth.write_text(''.join(json.dumps(dict(frame=i,time_s=i*dt/1000,camera=motion.pose(i*dt/1000)),allow_nan=False)+'\n' for i in range(40)),encoding='utf-8')
        c.update(stimulus=dat.name,stimulus_sha256=file_sha256(dat),truth=truth.name,truth_sha256=file_sha256(truth),
            width=camera.width,height=camera.height,frames=40,frame_ms=dt,intrinsics=camera.intrinsics)
        dump_json(dat.with_suffix('.dat.json'),dict(schema='direction-reliability-coverage-v1',**c,channels=1,
            analytic_truth='reliability_scenes.samples from camera/motion/world seed; sparse persistent points for cloud, dense plane homography for plane/ground'))
        append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=camera.width,height=camera.height,frames=40,channels=1,
            sha256=c['stimulus_sha256'],scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
        if (c['index']+1)%18==0:print(f'[prepare] {split} {c["index"]+1}/{len(entries)}',flush=True)
    camera_dict=dict(width=camera.width,height=camera.height,fov_x_deg=camera.fov_x_deg)
    manifest=dict(schema='direction-reliability-coverage-v1',id=sid,split=split,camera=camera_dict,frame_ms=dt,cases=entries,
        rendering='Static procedural antialiased plane/ground texture or persistent cloud points; no point respawn; no motion labels in input images',
        sampling='Geometry-only visibility/border and moving displacement>=.05; cloud neighbor separation>=3px. No score/error-based sampling',
        source_sha256=file_sha256(ROOT/'src/mstd/reliability_scenes.py'))
    dump_json(folder/'manifest.json',manifest);shutil.copy2(ROOT/'src/mstd/reliability_scenes.py',folder/'renderer_snapshot.py')
    write_artifact(folder,'stimulus',[],f'Paired {split} reliability inputs',[(folder/'manifest.json').relative_to(ROOT).as_posix()])
    return folder/'manifest.json'

def sample_case(case,camera,motion,world,features,field,center,dt,rng):
    xy,flow,depth=samples(camera,case['scene'],motion,center,dt,world)
    keep=(xy[:,0]>=6)&(xy[:,0]<camera.width-6)&(xy[:,1]>=6)&(xy[:,1]<camera.height-6)
    if case['scene']=='cloud' and len(xy)>1:
        dist=np.sqrt(np.partition(((xy[:,None]-xy[None])**2).sum(axis=-1),1,axis=1)[:,1]);keep&=dist>=3
    displacement=np.linalg.norm(flow,axis=1)
    if not case['static']:keep&=displacement>=.05
    eligible=np.flatnonzero(keep)
    if not len(eligible):return None
    choose=rng.choice(eligible,min(192,len(eligible)),replace=False);xy=xy[choose];flow=flow[choose]
    observed=sample_field(features,xy);prediction=sample_field(field,xy);strength=np.linalg.norm(prediction,axis=1)
    cosine=np.sum(prediction*flow,axis=1)/np.maximum(strength*np.linalg.norm(flow,axis=1),1e-12)
    error=np.degrees(np.arccos(np.clip(cosine,-1,1)));error[strength<1e-12]=180
    if case['static']:error[:]=np.nan
    return observed,error,displacement[choose],xy,depth[choose]

def frame_heading_scores(network,field,mask,confidence_field):
    v=np.moveaxis(field,-1,0);norm=np.linalg.norm(v,axis=0);support=v*mask[None]
    unit=np.divide(v,norm[None],out=np.zeros_like(v),where=norm[None]>1e-12)*mask[None]
    fields=[support,unit,unit*confidence_field[None],support*confidence_field[None]]
    return reduce_fields(network,fields,[support]*4)

def collect(manifest,backend,device,confidence_model=None,scope='collect'):
    suite=load(manifest);split=suite['split'];camera=camera_for(suite['camera']['width'],suite['camera']['height']);dt=suite['frame_ms']/1000
    gate=load(ROOT/GATE);v1=MotionEnergyV1(camera.width,camera.height,dt,backend,device);op=v1.ops
    if v1.provenance()['config']!=gate['feature_signature']['v1_config']:raise ValueError('V1 config changed')
    token='cuda' if device.startswith('cuda') else 'cpu';rid=f'{stamp()}__reliability_{scope}_{split}__py_rate_{token}__r01'
    out=ROOT/'experiments/validation'/rid;out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'protocol.json',dict(manifest=manifest.relative_to(ROOT).as_posix(),manifest_sha256=file_sha256(manifest),
        split=split,backend=backend,device=device,feature_names=FEATURES,confidence_model_sha256=hashlib.sha256(json.dumps(confidence_model,sort_keys=True).encode()).hexdigest() if confidence_model else None,
        truth_not_model_inputs=True,frame_center_delay=4,warmup=20,source_hashes={p:file_sha256(ROOT/p) for p in
        ['src/mstd/direction_reliability.py','src/mstd/reliability_scenes.py','src/mstd/v1.py','src/mstd/reliability_replay.py','src/mstd/tensor_pipeline.py']}))
    shutil.copy2(__file__,out/'tool_snapshot.py');all_x=[];all_error=[];all_disp=[];all_case=[];all_position=[];heading={}
    from mstd.selfmotion import Motion
    network=make_mstd(ArrayOps(),config(camera),camera.width,camera.height)
    for c in suite['cases']:
        v1.reset();world=fixed_world(camera,c['seed']);motion=Motion(mode='static') if c['static'] else Motion(speed_mps=c['speed_mps'],heading_deg=c['heading_deg'])
        pixels=np.memmap(manifest.parent/c['stimulus'],mode='r',dtype='u1',offset=25,shape=(40,camera.height,camera.width));reduced=[]
        start=len(all_error)
        for i in range(40):
            rates=v1.step(pixels[i],i*dt);raw=op.host(rates)
            features,field,mask=observable_fields(raw,pixels[max(0,i-4)],gate)
            if confidence_model is not None:
                reliability=confidence(confidence_model,features);reduced.append(frame_heading_scores(network,field,mask,reliability))
            if i<20:continue
            selected=sample_case(c,camera,motion,world,features,field,i-4,suite['frame_ms'],np.random.default_rng(np.random.SeedSequence([c['index'],i,9401])))
            if selected is None:continue
            x,error,displacement,xy,depth=selected
            all_x.append(x.astype('f4'));all_error.append(error.astype('f4'));all_disp.append(displacement.astype('f4'))
            all_case.append(np.full(len(x),c['index'],dtype='i4'));all_position.append(np.column_stack([np.full(len(x),i),xy,depth]).astype('f4'))
        if len(all_error)==start:raise ValueError('case has no truth samples')
        if confidence_model is not None:
            states=replay(network,reduced,dt);folder=out/c['name'];folder.mkdir()
            rows=[dict(frame=i,gt_heading_deg=c['heading_deg'],branches={b:s for b,s in zip(BRANCHES,state)}) for i,state in enumerate(states)]
            with (folder/'estimates.jsonl').open('x',encoding='utf-8') as f:
                for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
            from run_heading_weight_controls import summarize
            heading[c['name']]=dict(case=c,branches={b:summarize(rows,b,not c['static']) for b in BRANCHES})
        if (c['index']+1)%6==0 or c['index']==len(suite['cases'])-1:print(f'[{scope}] {split} {c["index"]+1}/{len(suite["cases"])} cases',flush=True)
    np.savez_compressed(out/'samples.npz',x=np.concatenate(all_x),error=np.concatenate(all_error),displacement=np.concatenate(all_disp),
        case_id=np.concatenate(all_case),position=np.concatenate(all_position))
    dump_json(out/'sample_metadata.json',dict(feature_names=FEATURES,cases=suite['cases'],position_columns=['processed_frame','x','y','depth_for_evaluation_only'],
        input_array='x only; metadata, displacement, error, case_id and position never enter confidence model'))
    if heading:dump_json(out/'heading_summary.json',heading)
    write_artifact(out,'validation',[],f'{scope} {split}, frozen directions; no GT feature inputs',[(manifest).relative_to(ROOT).as_posix()])
    return out

def dataset(path):
    meta=load(path/'sample_metadata.json');a=np.load(path/'samples.npz');keep=np.isfinite(a['error'])
    return meta,dict(x=a['x'][keep],error=a['error'][keep],case_id=a['case_id'][keep],displacement=a['displacement'][keep])

def balanced_weights(ids):
    _,inverse,count=np.unique(ids,return_inverse=True,return_counts=True)
    w=1/count[inverse];return w/w.sum()

def fit(train,calibration,out):
    tm,t=dataset(train);cm,c=dataset(calibration)
    if {x['seed'] for x in tm['cases']}&{x['seed'] for x in cm['cases']}:raise ValueError('scene leakage')
    selected=[];rng=np.random.default_rng(551)
    for identity in np.unique(t['case_id']):
        idx=np.flatnonzero(t['case_id']==identity);selected.extend(rng.choice(idx,min(512,len(idx)),replace=False))
    idx=np.array(selected);weights=balanced_weights(t['case_id'][idx]);cw=balanced_weights(c['case_id']);target=(t['error']<=22.5).astype(float)
    candidates=[]
    for ridge in [.0001,.01,.1]:
        classifier=fit_logistic(t['x'][idx],target[idx],weights,ridge,max_iterations=40)
        prediction=sigmoid(classifier_logits(classifier,c['x']));brier=float(cw@((prediction-(c['error']<=22.5))**2))
        nll=float(cw@(np.logaddexp(0,classifier_logits(classifier,c['x']))-(c['error']<=22.5)*classifier_logits(classifier,c['x'])))
        candidates.append(dict(classifier=classifier,calibration_brier=brier,calibration_log_loss=nll,ridge=ridge))
        print(f'[fit] ridge={ridge} calibration Brier={brier:.6f}, NLL={nll:.6f}',flush=True)
    best=min(candidates,key=lambda x:(x['calibration_brier'],x['calibration_log_loss']))
    checkpoint=dict(schema='local-direction-reliability-v1',feature_names=FEATURES,classifier=best['classifier'],target='P(local frozen direction error<=22.5deg), moving truth only',
        train_run=train.relative_to(ROOT).as_posix(),calibration_run=calibration.relative_to(ROOT).as_posix(),
        selection_rule='minimum case-balanced calibration Brier; tie log loss; no heading truth in feature vector',
        candidates=[{k:v for k,v in candidate.items() if k!='classifier'} for candidate in candidates],
        frozen_gate_sha256=GATE_SHA,training_seeds=sorted({x['seed'] for x in tm['cases']}),calibration_seeds=sorted({x['seed'] for x in cm['cases']}))
    dump_json(out/'confidence.json',checkpoint)
    return checkpoint

def choose_application(folder):
    summary=load(folder/'heading_summary.json');moving=[v for v in summary.values() if not v['case']['static']];static=[v for v in summary.values() if v['case']['static']]
    metrics={b:dict(mae=float(np.mean([s['branches'][b]['candidate_mae_deg'] for s in moving])),valid=float(np.mean([s['branches'][b]['valid_fraction'] for s in moving])),
        static_false=float(np.mean([s['branches'][b]['valid_fraction'] for s in static]))) for b in BRANCHES}
    native=metrics['native'];eligible=[]
    for b in ['reliable_equal','reliable_native']:
        scene_degradation=[]
        for scene in ['plane','ground','cloud']:
            for speed in [1.5,3.,6.]:
                subset=[s for s in moving if s['case']['scene']==scene and s['case']['speed_mps']==speed]
                scene_degradation.append(float(np.mean([s['branches'][b]['candidate_mae_deg']-s['branches']['native']['candidate_mae_deg'] for s in subset])))
        metrics[b]['max_scene_speed_degradation_deg']=max(scene_degradation)
        if metrics[b]['mae']<=native['mae']-.1 and metrics[b]['valid']>=native['valid']-.02 and metrics[b]['static_false']<=native['static_false']+.01 and max(scene_degradation)<=.5:eligible.append(b)
    selected=min(eligible,key=lambda b:metrics[b]['mae']) if eligible else 'native'
    return selected,metrics

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--backend',choices=['numpy','torch'],default='numpy');p.add_argument('--device',default='cpu')
    p.add_argument('--resume',type=Path);p.add_argument('--stop-after-freeze',action='store_true');args=p.parse_args()
    if file_sha256(ROOT/GATE)!=GATE_SHA:raise ValueError('frozen gate changed')
    if args.backend=='torch':
        import torch
        torch.set_num_threads(1)
        if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no fallback')
    if args.resume:
        master=args.resume if args.resume.is_absolute() else ROOT/args.resume;state=load(master/'state.json')
    else:
        master=ROOT/'experiments/validation'/f'{stamp()}__direction_reliability_study__py_rate_{"cuda" if args.device.startswith("cuda") else "cpu"}__r01';master.mkdir(parents=True,exist_ok=False)
        state={};plan=dict(train_seeds=[12001,12002],calibration_seeds=[14001,14002],reserved_test_seeds=[13001,13002,13003],
            train_headings=[-15,-7,0,7,15],test_headings=[-17,-12,-7,-3,0,3,7,12,17],speeds_mps=[1.5,3.,6.],scenes=['plane','ground','cloud'],
            features=FEATURES,ground_truth_feature_inputs=False,local_target_error_deg=22.5,frames=40,warmup_frames=20,
            fixed_ridges=[.0001,.01,.1],train_samples_per_case_cap=512,collect_samples_per_frame_cap=192,
            application_selection='Calibration only; require >=.1deg macro MAE improvement, validity loss<=.02, static increase<=.01, worst scene-speed degradation<=.5deg; else keep native',
            final_test='Never change parameters or mode after freeze; all modes reported for diagnosis; no choosing test winner',
            domain_changes='Wide160x48/50ms and104ms separate from80x80/50ms; aspect and view differ; same frozen checkpoint',
            backend=args.backend,device=args.device,gate_sha256=GATE_SHA)
        dump_json(master/'plan.json',plan);shutil.copy2(__file__,master/'tool_snapshot.py')
    def save():dump_json(master/'state.json',state)
    for split in ['train','calibration']:
        if split+'_manifest' not in state:state[split+'_manifest']=prepare(split).relative_to(ROOT).as_posix();save()
        if split+'_run' not in state:state[split+'_run']=collect(ROOT/state[split+'_manifest'],args.backend,args.device).relative_to(ROOT).as_posix();save()
    if 'confidence_sha256' not in state:
        fit(ROOT/state['train_run'],ROOT/state['calibration_run'],master);state['confidence_sha256']=file_sha256(master/'confidence.json');save()
    if file_sha256(master/'confidence.json')!=state['confidence_sha256']:raise ValueError('confidence checkpoint changed')
    checkpoint=load(master/'confidence.json')
    if 'calibration_heading_run' not in state:
        state['calibration_heading_run']=collect(ROOT/state['calibration_manifest'],args.backend,args.device,checkpoint,'heading').relative_to(ROOT).as_posix();save()
    if not (master/'freeze.json').exists():
        mode,metrics=choose_application(ROOT/state['calibration_heading_run'])
        dump_json(master/'freeze.json',dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),confidence_sha256=state['confidence_sha256'],gate_sha256=GATE_SHA,
            selected_application=mode,calibration_metrics=metrics,calibration_heading_summary_sha256=file_sha256(ROOT/state['calibration_heading_run']/'heading_summary.json'),
            selection_rule=load(master/'plan.json')['application_selection']))
    freeze_hash=file_sha256(master/'freeze.json')
    print('[FROZEN]',master/'freeze.json','mode=',load(master/'freeze.json')['selected_application'],flush=True)
    if not args.stop_after_freeze:
        for split in ['test','wide50','wide104']:
            if split+'_manifest' not in state:state[split+'_manifest']=prepare(split).relative_to(ROOT).as_posix();save()
            if split+'_run' not in state:
                if file_sha256(master/'freeze.json')!=freeze_hash or file_sha256(master/'confidence.json')!=state['confidence_sha256']:raise ValueError('frozen state modified')
                state[split+'_run']=collect(ROOT/state[split+'_manifest'],args.backend,args.device,checkpoint,'evaluate').relative_to(ROOT).as_posix();save()
    state['status']='frozen' if args.stop_after_freeze else 'completed';save()
    write_artifact(master,'validation',[Path(state['train_run']).name,Path(state['calibration_run']).name],
        'Frozen direction-confidence calibration; test scenes only after freeze; selected mode '+load(master/'freeze.json')['selected_application'],
        [(master/'plan.json').relative_to(ROOT).as_posix(),(master/'confidence.json').relative_to(ROOT).as_posix()])
    print('STUDY',master,flush=True)

if __name__=='__main__':main()
