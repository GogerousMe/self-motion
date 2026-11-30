"""Direction-only spectrum encoding, bounded paired gain-control experiment."""
import sys,json,shutil,random,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_spatial_direction_diagnostic import fit,surface
from mstd.spatial_direction_readout import encode_features,v1_features,predict
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.selfmotion import Camera,Motion,spawn
from mstd.readout_calibration import render_case
from mstd.calibration import file_sha256,inspect_stimulus,write_stimulus
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.learned_readout import predict as old_predict,eight_activity,UNITS
from mstd.motion_validity import scores
from mstd.reliability_replay import reduce_fields,replay
from check_learned_heading import GATE,load,model as make_mstd
from ground_texture_localization import image
from localize_ground_error import angular,corner
from run_mt_spatial_controls import register_run,append_index

PARENT='experiments/validation/20261123_182039__spatial_direction_diagnostic__py_rate_cpu__r01'
PREVIEW='outputs/comparisons/localization/20261123_183118__spatial_direction_diagnostic__v01'
OLD_INPUT='input/stimuli/selfmotion/matched_ground_localization__80x80__f000040__dt50ms__v01__t20261123_175838'
METHODS=['old_context','raw_gain','spectrum']

def main():
    started=time.monotonic();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'experiments/validation'/f'{stamp}__direction_spectrum_controls__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    inp=ROOT/'input/stimuli/selfmotion'/f'direction_spectrum_controls__80x80__f000040__dt50ms__v01__t{stamp}';inp.mkdir(parents=True,exist_ok=False)
    plan=dict(parent=PARENT,train_seeds=[30001,30002],calibration_seeds=[30003],fresh_holdout_seeds=[32001,32002,32003],fresh_uniform_seed=32004,
        regression_seeds=[31001,31002,31003],reproduction_seeds=[14001,24001,29003],headings=[-7,0,7],speeds_mps=[1.5,3,6],uniform_speeds_px=[.125,.5,1],
        models=['raw_gain','spectrum'],architecture='same 420-32-tanh-2, seed1734, L2=.0001, LBFGS150, same archived training targets',
        raw_gain='Original nonnegative rates; train with gains .5,1,2 and unchanged direction targets. Feature-space nuisance perturbations, not new physical image sequences.',
        spectrum='Per slot and per scale: 28*r/sum(r), zero for empty population. Same gain-augmented dataset has exact duplicate spectra, deduplicated for fitting.',
        selection='No tuning or selection on calibration or fresh holdout; report both',
        scope='Only direction readout changes; no new V1 scales. Original rates/gate/amplitude remain raw for MSTd support.',
        dt_ms=50,frames=40,scored_processed_frames=[20,39],v1_delay=4,
        masks='Same geometric border6/ground erosion4; same texture eigenratio>=.02, contrast>=5; retained/deleted locations separately reported',
        acceptance=dict(local_bin_mae_deg=22.5,local_direction_coverage=.95,heading_valid_fraction=.95,heading_mae_gap_to_oracle=1,uniform_all_cases_mae=22.5,static_false_publications=0),
        gain_diagnostic='Gain perturbation preserves the V1 channel proportions; not proof it reproduces all physical contrast changes.')
    freeze_paths=['src/mstd/v1.py','src/mstd/motion_validity.py','src/mstd/tensor_pipeline.py','src/mstd/mstd.py','src/mstd/validity.py','src/mstd/readout.py','src/mstd/heading_feedback.py',GATE,PARENT+'/candidates.json']
    frozen={p:file_sha256(ROOT/p) for p in freeze_paths};dump_json(out/'plan.json',plan);dump_json(out/'frozen_sources.json',frozen)
    shutil.copy2(__file__,out/'source_snapshot.py');shutil.copy2(ROOT/'src/mstd/spatial_direction_readout.py',out/'readout_source_snapshot.py')
    old=load(ROOT/PARENT/'candidates.json')['global_context'];gate=load(ROOT/GATE);camera=Camera();cfg=load(ROOT/PARENT/'mstd_config.json');dump_json(out/'mstd_config.json',cfg)
    net=make_mstd(ArrayOps(),cfg,80,80);v1=MotionEnergyV1(80,80,.05,'numpy','cpu');records=[]

    # Reconstruct the frozen unresolved set before fitting, then keep this
    # diagnostic dataset out of every optimizer.
    positions=np.load(ROOT/PREVIEW/'unresolved_assignments.npz')['values'];xx=[];flags=[];raw_scale_diffs=[]
    for seed in plan['reproduction_seeds']:
        v1.reset()
        for p,im in iter_stimulus(ROOT/OLD_INPUT/f's{seed}.dat'):
            raw=v1.step(im,p*.05);rows=positions[(positions[:,0]==seed)&(positions[:,1]==p)]
            if not len(rows):continue
            x=v1_features(raw,rows[:,3:5].astype(int));xx.append(x);flags.append((rows[:,-2]==0)&(rows[:,-1]==0))
            total=raw.sum(axis=1,keepdims=True);s=np.divide(raw,total,out=np.zeros_like(raw),where=total>0)
            valid=(total[0,0]>1e-6)&(total[1,0]>1e-6)&(total[2,0]>1e-6)
            raw_scale_diffs.append(max(float(abs(s[0,:,valid]-s[j,:,valid]).max()) for j in [1,2]))
    x=np.concatenate(xx);bad=np.concatenate(flags);np.savez_compressed(out/'gain_probe_samples.npz',features=x,residual=bad)
    base=predict(old,x);probe={}
    for label,mask in [('residual',bad),('previously_recovered',~bad)]:
        probe[label]=dict(n=int(mask.sum()),median_mean_rate=float(np.median(x[mask].mean(axis=1))),
            clip_fraction=float(np.mean(abs((x[mask]-old['mean'])/old['scale'])>6)),
            gain_direction_change={str(g):float(angular(predict(old,x[mask]*g),base[mask]).mean()) for g in [.5,2]})
    probe['raw_scale_spectrum_max_difference']=max(raw_scale_diffs);dump_json(out/'preflight.json',probe);print('[preflight]',probe,flush=True)

    a=np.load(ROOT/PARENT/'train_samples.npz');tx=a['features'];ty=a['targets'];ids=a['case_ids']
    models={};gx=np.concatenate([tx*.5,tx,tx*2]);gy=np.tile(ty,(3,1));gi=np.tile(ids,3)
    models['raw_gain']=fit(gx,gy,gi,'neighborhood','raw_gain');models['raw_gain']['feature_encoding']='raw';del gx,gy,gi
    encoded=encode_features(tx,'channel_spectrum');np.testing.assert_allclose(encoded,encode_features(tx*.5,'channel_spectrum'),atol=1e-12)
    np.testing.assert_allclose(encoded,encode_features(tx*2,'channel_spectrum'),atol=1e-12)
    models['spectrum']=fit(encoded,ty,ids,'neighborhood','spectrum');models['spectrum']['feature_encoding']='channel_spectrum'
    dump_json(out/'candidates.json',models)
    c=np.load(ROOT/PARENT/'calibration_samples.npz');cal={k:float(angular(predict(m,c['features']),c['targets']).mean()) for k,m in models.items()}
    dump_json(out/'calibration_summary.json',cal);print('[calibration]',cal,flush=True)
    dump_json(out/'freeze.json',dict(candidates_sha256=file_sha256(out/'candidates.json'),frozen_sources=frozen,calibration=cal,no_test_selection=True,
        training_samples_sha256=file_sha256(ROOT/PARENT/'train_samples.npz'),heldout_seeds=[32001,32002,32003,32004]))
    gain_after={k:{label:{str(g):float(angular(predict(m,x[mask]*g),predict(m,x[mask])).mean()) for g in [.5,2]} for label,mask in [('residual',bad),('previously_recovered',~bad)]} for k,m in models.items()}
    dump_json(out/'gain_after.json',gain_after)
    tests=[]
    for split,seeds in [('regression',[31001,31002,31003]),('holdout',[32001,32002,32003])]:
        tests += [dict(split=split,seed=seed,kind='ground',heading=h,speed=v) for seed in seeds for h in [-7,0,7] for v in [1.5,3,6]]
    tests += [dict(split='holdout',seed=32004,kind='uniform',heading=None,angle=angle,speed=v) for angle in range(0,360,45) for v in [.125,.5,1]]
    tests += [dict(split='holdout',seed=seed,kind='ground',heading=None,speed=0,static=True) for seed in [32001,32002,32003]]
    tests += [dict(split='reproduction',seed=seed,kind='ground',heading=0,speed=3) for seed in [14001,24001,29003]]
    summary=[];all_obs=[]
    dump_json(out/'observation_columns.json',['case_index','processed_frame','center_frame','x','y','displacement_px','gate_kept','texture_eligible']+METHODS+['gt_angle_deg']+[k+'_angle_deg' for k in METHODS])
    for index,c in enumerate(tests):
        name=f'c{index:04d}_{c["split"]}';folder=out/name;folder.mkdir()
        if c['kind']=='uniform':
            pixels,_,d=render_case(dict(width=80,height=80,frames=40,border=6),dict(seed=c['seed'],kind='texture',angle_deg=c['angle'],speed_px_frame=c['speed'],moving=True,photometric='steady'));motion=None
        else:
            motion=Motion(mode='static') if c.get('static') else Motion(speed_mps=c['speed'],heading_deg=c['heading']);rng=random.Random(c['seed']);world=[spawn(camera,motion.pose(0),'ground',rng) for _ in range(600)]
            pixels=np.stack([image(camera,motion,world,'original',c['seed'],i) for i in range(40)])
        dat=inp/(name+'.dat');write_stimulus(dat,80,80,(im.tobytes() for im in pixels));info=inspect_stimulus(dat);assert info['frames']==40
        case=dict(name=name,index=index,**c,stimulus=dat.name,sha256=file_sha256(dat));records.append(case)
        dump_json(dat.with_suffix('.dat.json'),dict(schema='direction-spectrum-input-v1',**case,width=80,height=80,frames=40,channels=1,frame_ms=50,intrinsics=camera.intrinsics,truth='analytic uniform translation or persistent ground projection; offline scoring only'))
        append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=80,height=80,frames=40,channels=1,sha256=case['sha256'],scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
        v1.reset();observations=[];reduced=[];defined={k:[0,0] for k in METHODS};amplitude_delta=0.
        for p,im in enumerate(pixels):
            raw=v1.step(im,p*.05)
            if motion is None:
                if p<20:continue
                yy,xx=np.mgrid[6:74:2,6:74:2];xy=np.column_stack([xx.ravel(),yy.ravel()]);features=v1_features(raw,xy);gt=np.tile(d,(len(xy),1));texture=np.ones(len(xy),bool)
            else:
                features=v1_features(raw).reshape(-1,420);support,gtgrid=surface(camera,motion,p);yy,xx=np.nonzero(support);xy=np.column_stack([xx,yy]);gt=gtgrid[yy,xx]
                ratio,contrast=corner(pixels[max(0,p-4)]);texture=(ratio[yy,xx]>=.02)&(contrast[yy,xx]>=5)
            center=features[:,:84];x28=center.reshape(-1,3,28).sum(axis=1);head=old_predict(gate['direction_readout'],x28)
            a8=eight_activity(head);a8/=1+a8.sum(axis=1,keepdims=True);vold=a8@UNITS
            keep=(scores(gate,x28)>gate['threshold'])&(np.linalg.norm(head,axis=1)>1e-12)
            predictions={'old_context':predict(old,features),**{k:predict(m,features) for k,m in models.items()}}
            if motion is not None:
                old_field=(vold*keep[:,None]).reshape(80,80,2);amplitude=np.linalg.norm(old_field,axis=2);fields=[]
                for key in METHODS:
                    v=predictions[key].reshape(80,80,2);unit=np.divide(v,np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-12))
                    fields.append(np.moveaxis(unit*amplitude[:,:,None],-1,0))
                oracle=np.moveaxis(old_field,-1,0).copy();unit=gtgrid/np.maximum(np.linalg.norm(gtgrid,axis=2,keepdims=True),1e-12)
                if not c.get('static') and p>=5:oracle[:,support]=(unit*amplitude[:,:,None])[support].T
                fields.append(oracle);actual=np.moveaxis(old_field,-1,0);delta=max(float(abs(np.linalg.norm(v,axis=0)-amplitude).max()) for v in fields)
                assert delta<1e-12;amplitude_delta=max(amplitude_delta,delta);reduced.append(reduce_fields(net,fields,[actual]*len(fields)))
                if p<20:continue
                selected=xy[:,1]*80+xy[:,0];values={k:v[selected] for k,v in predictions.items()};kept=keep[selected]
            else:values=predictions;kept=keep
            errors=np.column_stack([angular(values[k],gt) for k in METHODS]);angles=np.column_stack([np.degrees(np.arctan2(values[k][:,1],values[k][:,0])) for k in METHODS])
            if c.get('static'):errors[:]=-1
            for key,v in values.items():defined[key][0]+=int((np.linalg.norm(v,axis=1)>1e-12).sum());defined[key][1]+=len(v)
            observations.append(np.column_stack([np.full(len(xy),index),np.full(len(xy),p),np.full(len(xy),p-4),xy,np.linalg.norm(gt,axis=1),kept,texture,errors,np.degrees(np.arctan2(gt[:,1],gt[:,0])),angles]))
            if p==30 and c['split']=='reproduction':np.savez_compressed(folder/'frame30.npz',input=pixels[p-4],positions=xy,gt=gtgrid,support=support,**values)
        obs=np.concatenate(observations);np.savez_compressed(folder/'local_samples.npz',values=obs);all_obs.append(obs);eligible=obs[:,7]>0;kept=obs[:,6]>0
        report=dict(case=case,local={},mstd={},amplitude_max_delta=amplitude_delta)
        if not c.get('static'):
            for j,key in enumerate(METHODS):
                e=obs[:,8+j];report['local'][key]=dict(eligible_mae_deg=float(e[eligible].mean()),all_mae_deg=float(e.mean()),
                    kept_mae_deg=float(e[eligible&kept].mean()) if (eligible&kept).any() else None,deleted_mae_deg=float(e[eligible&~kept].mean()) if (eligible&~kept).any() else None,
                    direction_coverage=defined[key][0]/defined[key][1],gate_fraction=float(kept[eligible].mean()))
        if reduced:
            rows=replay(net,reduced,.05);branches=METHODS+['oracle_direction']
            with (folder/'estimates.jsonl').open('x',encoding='utf-8') as stream:
                for p,states in enumerate(rows):stream.write(json.dumps(dict(frame=p,center_frame=p-4,branches=dict(zip(branches,states))))+'\n')
            for j,key in enumerate(branches):
                stable=[r[j] for r in rows[20:]];valid=[r for r in stable if r['valid']]
                report['mstd'][key]=dict(frames=20,valid_frames=len(valid),candidate_mae_deg=float(np.mean([abs(r['candidate_deg']-c['heading']) for r in stable])) if c['heading'] is not None else None,
                    formal_mae_deg=float(np.mean([abs(r['alpha_x_deg']-c['heading']) for r in valid])) if valid and c['heading'] is not None else None)
        summary.append(report);dump_json(out/'summary_partial.json',summary)
        if (index+1)%6==0:print('[evaluation]',index+1,'/',len(tests),flush=True)
    assert frozen=={p:file_sha256(ROOT/p) for p in frozen};assert load(out/'freeze.json')['candidates_sha256']==file_sha256(out/'candidates.json')
    dump_json(out/'summary.json',summary);np.savez_compressed(out/'all_observations.npz',values=np.concatenate(all_obs));dump_json(inp/'manifest.json',dict(plan=plan,cases=records))
    dump_json(out/'completion.json',dict(complete=True,wall_seconds=time.monotonic()-started,frozen_sources_unchanged=True,weights_frozen_before_evaluation=True,evaluation_cases=len(tests)))
    for folder,kind in [(inp,'stimulus'),(out,'validation')]:register_run(folder,dict(schema='mstd-artifact-v1',id=folder.name,kind=kind,status='completed',parent_run_ids=[Path(PARENT).name],stimulus_ids=[inp.name],input_paths=[inp.relative_to(ROOT).as_posix()],input_sha256=file_sha256(inp/'manifest.json'),notes='Direction-only channel spectrum versus matched raw gain-augmentation control. V1/gate/amplitude/MSTd frozen, independent seeds32001-32004; no test-driven selection.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
