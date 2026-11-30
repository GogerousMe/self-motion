"""Frozen single-frame residual screen; not a full heading/temporal benchmark."""
import sys,time,shutil,argparse
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.constraint_direction_readout import RateConstraints,combine,predict_encoded
from mstd.v1 import MotionEnergyV1
from mstd.selfmotion import Camera,Motion
from mstd.reliability_scenes import plane_image
from mstd.direction_field_audit import partition,audit_field
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.calibration import file_sha256,write_stimulus,inspect_stimulus
from mstd.readout_calibration import render_case
from mstd.learned_readout import predict as old_predict,eight_activity,UNITS
from mstd.motion_validity import scores
from localize_ground_error import angular
from check_learned_heading import load,GATE
from run_mt_spatial_controls import register_run,append_index
METHODS=['historical8','residual_control','constraint_residual']
PARENT='experiments/validation/20261123_222240__local_structure_eval__py_rate_cpu__r01'
REFERENCE='outputs/comparisons/localization/20261123_223446__local_structure__v01'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fit',required=True);args=ap.parse_args();started=time.monotonic();fit=ROOT/'experiments/validation'/args.fit
    fr=load(fit/'freeze.json');assert file_sha256(fit/'models.json')==fr['model_sha256'] and all(file_sha256(ROOT/p)==s for p,s in fr['frozen_sources'].items())
    fitplan=load(fit/'plan.json');models=load(fit/'models.json');base=models['constraint_residual']['base'];assert base==models['residual_control']['base']
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/f'{stamp}__constraint_residual_screen_80x80_f000031__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    inp=ROOT/'input/stimuli/selfmotion'/f'constraint_residual_screen__80x80__f000040__dt50ms__v01__t{stamp}';inp.mkdir(parents=True,exist_ok=False)
    plan=dict(fit=args.fit,scored_processed_frame=30,center_frame=26,raw_input_frames=[22,30],models=METHODS,fresh_seeds=fr['fresh_validation_seeds'],
        scope='Single-frame direction development screen only; no MSTd heading, valid fraction, static heading or tracking-delay claim',
        gates=fitplan['local_development_gate'],independent_screen=fitplan['independent_screen'],no_post_test_tuning=True)
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');dump_json(out/'models.json',dict(historical8=base,**models));dump_json(out/'freeze.json',dict(model_sha256=file_sha256(out/'models.json'),frozen_sources=fr['frozen_sources']))
    ref=np.load(ROOT/REFERENCE/'matched_image_reference.npz')['values'];previous=load(ROOT/PARENT/'summary.json');tests=[]
    for r in previous:
        c=r['case']
        if c['split'] in ['regression_texture','reproduction']:tests.append(dict(**c,existing=True))
    seeds=fr['fresh_validation_seeds']
    tests += [dict(kind='ground',split='holdout',seed=s,heading=h,speed=speed,static=False) for s in seeds[:3] for h in [-7,0,7] for speed in [1.5,3,6]]
    tests += [dict(kind='uniform',split='holdout',seed=seeds[3],heading=None,angle=a,speed=speed,static=False) for a in range(0,360,45) for speed in [.125,.5,1]]
    tests += [dict(kind='ground',split='holdout',seed=s,heading=None,speed=0,static=True) for s in seeds[:3]]
    model=MotionEnergyV1(80,80);solver=RateConstraints();camera=Camera();gate=load(ROOT/GATE);results=[];known=[];manifest=[];maximum_norm_delta=0.;baseline_delta=0.
    for ci,c in enumerate(tests):
        name=f'c{ci:04d}_{c["split"]}';folder=out/name;folder.mkdir()
        if c.get('existing'):dat=ROOT/c['stimulus'];assert file_sha256(dat)==c['sha256']
        else:
            if c['kind']=='uniform':pixels,_,_=render_case(dict(width=80,height=80,frames=40,border=6),dict(seed=c['seed'],kind='texture',angle_deg=c['angle'],speed_px_frame=c['speed'],moving=True,photometric='steady'))
            else:
                motion=Motion(mode='static') if c.get('static') else Motion(speed_mps=c['speed'],heading_deg=c['heading'])
                pixels=np.stack([plane_image(camera,'ground',motion.pose(p*.05),c['seed']) for p in range(40)])
            dat=inp/(name+'.dat');write_stimulus(dat,80,80,(im.tobytes() for im in pixels))
            dump_json(dat.with_suffix('.dat.json'),dict(schema='constraint-screen-v1',**c,width=80,height=80,frames=40,channels=1,frame_ms=50,intrinsics=camera.intrinsics,truth='Offline analytic direction only'))
            append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=80,height=80,frames=40,channels=1,sha256=file_sha256(dat),scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
        assert inspect_stimulus(dat)['frames']==40;case={**c,'screen_index':ci,'name':name,'path':dat.relative_to(ROOT).as_posix(),'sha256':file_sha256(dat)};manifest.append(case);dump_json(folder/'case.json',case)
        model.reset();center_image=None
        for p,im in iter_stimulus(dat,max_frames=31):
            raw=model.step(im,p*.05)
            if p==26:center_image=im.copy()
        encoded,old=combine(raw,base,solver);predictions=dict(historical8=old,**{k:predict_encoded(m,encoded,old) for k,m in models.items()})
        for v in predictions.values():maximum_norm_delta=max(maximum_norm_delta,float(abs(np.linalg.norm(v,axis=-1)-np.linalg.norm(old,axis=-1)).max()))
        # The old motion gate/evidence branch is untouched, regardless of candidate rotation.
        from mstd.spatial_direction_readout import v1_features
        x=v1_features(raw).reshape(-1,420);x28=x[:,:84].reshape(-1,3,28).sum(1);h=old_predict(gate['direction_readout'],x28);a=eight_activity(h);a/=1+a.sum(1,keepdims=True)
        keep=(scores(gate,x28)>gate['threshold'])&(np.linalg.norm(h,axis=1)>1e-12);amplitude=(np.linalg.norm(a@UNITS,axis=1)*keep).reshape(80,80)
        if c['kind']=='uniform':
            theta=np.deg2rad(c['angle']);gt=np.broadcast_to([np.cos(theta),np.sin(theta)],(80,80,2));y,x=np.indices((80,80));dx,dy=np.cos(theta)*c['speed'],np.sin(theta)*c['speed'];defined=(x-dx>=0)&(x-dx<80)&(y-dy>=0)&(y-dy<80);region=np.zeros((80,80),'u1');core=defined&(x>=6)&(x<74)&(y>=6)&(y<74)
        else:
            motion=Motion(mode='static') if c.get('static') else Motion(speed_mps=c['speed'],heading_deg=c['heading']);labels=partition(camera,motion,26);gt=labels['gt'];defined=labels['defined'];region=labels['region'];core=defined&labels['legacy_core']
        errors={k:angular(v,gt) for k,v in predictions.items()};stats={}
        for k,e in errors.items():
            stats[k]=dict(all_defined_mae=float(e[defined].mean()) if defined.any() else None,core_mae=float(e[core].mean()) if core.any() else None,coverage=float((np.linalg.norm(predictions[k],axis=-1)[defined]>1e-12).mean()) if defined.any() else None,bins=[])
            if c['kind']=='ground' and not c.get('static'):
                displacement=np.linalg.norm(gt,axis=-1)
                for lo,hi in zip([0,.125,.25,.5,.75,1,2],[.125,.25,.5,.75,1,2,4]):
                    mask=defined&(displacement>=lo)&(displacement<hi)
                    if mask.any():stats[k]['bins'].append(dict(low=lo,high=hi,n=int(mask.sum()),mae=float(e[mask].mean())))
        np.savez_compressed(folder/'frame30.npz',input=center_image,gt=gt,defined=defined,region=region,amplitude=amplitude,**predictions)
        if c['split']=='regression_texture':
            original=np.load(ROOT/PARENT/f'c{c["index"]:04d}_regression_texture/frame30.npz');baseline_delta=max(baseline_delta,float(abs(old-original['historical8']).max()))
            rows=ref[ref[:,0]==c['index']];xx=rows[:,1].astype(int);yy=rows[:,2].astype(int);local=np.column_stack([errors[k][yy,xx] for k in METHODS]);np.testing.assert_allclose(local[:,0],rows[:,12],atol=1e-9)
            known.append(np.column_stack([rows,local[:,1:]]))
        results.append(dict(case=case,stats=stats,old_gate_active_fraction=float((amplitude>0).mean()),new_heading_run=False));dump_json(out/'summary_partial.json',results)
        if (ci+1)%6==0:print('[residual direction screen]',ci+1,'/',len(tests),flush=True)
    assert len(results)==66 and maximum_norm_delta<1e-12 and baseline_delta<1e-10
    values=np.concatenate(known);good=(values[:,10]<10)&(values[:,11]<10)&(values[:,8]>=.75)&(values[:,9]>.01);wrong=good&(values[:,12]>22.5);correct=good&~wrong;subsets=dict(all=np.ones(len(values),bool),image_good=good,old_wrong=wrong,old_correct=correct)
    local={};gates={}
    for j,k in enumerate(METHODS):
        e=values[:,12] if k=='historical8' else values[:,15 if k=='residual_control' else 16]
        local[k]={name:dict(n=int(mask.sum()),mae=float(e[mask].mean()),within22p5=int((e[mask]<=22.5).sum())) for name,mask in subsets.items()}
        if k!='historical8':
            recover=float((e[wrong]<=22.5).mean());retain=float((e[correct]<=22.5).mean());all_pass=local[k]['all']['mae']<=local['historical8']['all']['mae']
            gates[k]=dict(old_wrong_recovered_fraction=recover,old_correct_retained_fraction=retain,full_mae_not_worse=all_pass,passed=all_pass and recover>=.5 and retain>=.95)
    dump_json(out/'fixed_local_metrics.json',dict(metrics=local,gates=gates,gt_selection_scope='Offline fixed diagnosis only; all pixels predicted before masks used'))
    np.savez_compressed(out/'fixed_samples.npz',values=values)
    dump_json(out/'summary.json',results);dump_json(inp/'manifest.json',dict(plan=plan,cases=manifest));dump_json(out/'verification.json',dict(response_magnitude_max_delta=maximum_norm_delta,known_baseline_max_delta=baseline_delta,model_weights_frozen=True,gt_runtime=False))
    assert file_sha256(fit/'models.json')==fr['model_sha256'] and all(file_sha256(ROOT/p)==s for p,s in fr['frozen_sources'].items())
    dump_json(out/'completion.json',dict(complete=True,wall_seconds=time.monotonic()-started,cases=len(results),scored_frames_per_case=1,mstd_run=False))
    for folder,kind in [(inp,'stimulus'),(out,'validation')]:register_run(folder,dict(schema='mstd-artifact-v1',id=folder.name,kind=kind,status='completed',parent_run_ids=[args.fit,Path(PARENT).name],stimulus_ids=[inp.name],input_paths=[inp.relative_to(ROOT).as_posix()],input_sha256=file_sha256(inp/'manifest.json'),notes='Frozen residual direction single-frame screen: known35002/original regressions and independent43000, no heading metrics. Same norms/gate/other layers; local gate before expensive fullMSTd.'))
    print('OUTPUT',out,flush=True)
    print('LOCAL_GATES',gates,flush=True)


if __name__=='__main__':main()
