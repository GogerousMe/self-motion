"""Independent supervised direction-correctness labels; GT never in inference."""
import sys,json,shutil,argparse
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.model import load_model_config
from mstd.learned_mt import LearnedDirectionMT,LearnedMTConfig
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.corrected_reliability import corrected_features,corrected_confidence,CORRECTED_FEATURES
from mstd.motion_validity import fit_logistic
from mstd.reliability_scenes import camera_for,fixed_world,samples
from mstd.selfmotion import Motion
from mstd.localization import sample_field
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_residual_entry_controls import load
from run_mt_spatial_controls import register_run

SOURCES={'train':'experiments/validation/20261119_183756_459__reliability_collect_train__py_rate_cpu__r01','calibration':'experiments/validation/20261119_184208_942__reliability_collect_calibration__py_rate_cpu__r01'}

def collect(split,out):
    protocol=load(ROOT/SOURCES[split]/'protocol.json');path=ROOT/protocol['manifest'];assert file_sha256(path)==protocol['manifest_sha256'];suite=load(path);cases=[c for c in suite['cases'] if not c['static']]
    camera=camera_for(80,80);cfg=load_model_config(ROOT/'configs/model_constraint_residual_reliable_v01.json');head=cfg['mt_direction_readout']
    for key in ['model','gate']:head[key+'_path']=str(ROOT/head[key+'_path'])
    head.update(motion_gate_enabled=False,rescue_enabled=False);mt=LearnedDirectionMT(ArrayOps(),80,80,50,LearnedMTConfig(**head));v1=MotionEnergyV1(80,80)
    assert v1.provenance()['config']==mt.gate['feature_signature']['v1_config']
    allx=[];allerr=[];ids=[];positions=[];disp=[];metas=[]
    for ci,c in enumerate(cases):
        dat=path.parent/c['stimulus'];assert file_sha256(dat)==c['stimulus_sha256'];pixels=np.memmap(dat,dtype='u1',mode='r',offset=25,shape=(40,80,80));v1.reset();mt.reset();world=fixed_world(camera,c['seed']);motion=Motion(speed_mps=c['speed_mps'],heading_deg=c['heading_deg']);before=len(allx)
        for i in range(37):
            raw=v1.step(pixels[i],i*.05)
            if i not in [20,28,36]:continue
            state=mt.step(raw);x=corrected_features(raw,pixels[i-4],mt.gate,state)
            xy,flow,_=samples(camera,c['scene'],motion,i-4,50,world)
            keep=(xy[:,0]>=0)&(xy[:,0]<=79)&(xy[:,1]>=0)&(xy[:,1]<=79)
            if c['scene']=='cloud' and len(xy)>1:
                d=np.sqrt(np.partition(np.sum((xy[:,None]-xy[None])**2,axis=-1),1,axis=1)[:,1]);keep&=d>=3
            magnitude=np.linalg.norm(flow,axis=1);keep&=magnitude>1e-12
            eligible=np.flatnonzero(keep);rng=np.random.default_rng(np.random.SeedSequence([c['seed'],c['index'],i,821]));select=rng.choice(eligible,min(len(eligible),512),replace=False)
            xy=xy[select];flow=flow[select];magnitude=magnitude[select]
            actual=sample_field(np.moveaxis(state['vectors'],0,-1),xy);norm=np.linalg.norm(actual,axis=1);gu=flow/magnitude[:,None];pu=actual/np.maximum(norm[:,None],1e-12)
            error=np.degrees(np.arccos(np.clip((gu*pu).sum(1),-1,1)));error[norm<1e-12]=180
            allx.append(sample_field(x,xy).astype('f4'));allerr.append(error.astype('f4'));ids.append(np.full(len(xy),ci,'i4'));positions.append(np.column_stack([np.full(len(xy),i),xy]).astype('f4'));disp.append(magnitude.astype('f4'))
        pixels._mmap.close();metas.append(c)
        if (ci+1)%6==0:print('[collect]',split,ci+1,'/',len(cases),flush=True)
        if len(allx)==before:raise ValueError('empty case')
    data=dict(x=np.concatenate(allx),error=np.concatenate(allerr),case_id=np.concatenate(ids),position=np.concatenate(positions),displacement=np.concatenate(disp));np.savez_compressed(out/(split+'_samples.npz'),**data);dump_json(out/(split+'_sources.json'),dict(manifest=str(path.relative_to(ROOT)),sha256=file_sha256(path),cases=metas));return data,metas

def weights(ids):
    cases,inv,count=np.unique(ids,return_inverse=True,return_counts=True);w=1/count[inv];return w/w.sum()

def main():
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];out=ROOT/'experiments/validation'/f'{stamp}__corrected_reliability_fit__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    plan=dict(training_seeds=[12001,12002],calibration_seeds=[14001,14002],test_seeds_not_fitted=[13001,13002,13003],frames=[20,28,36],max_samples_per_case_frame=512,scenes=['plane','ground','cloud'],speeds_mps=[1.5,3,6],headings_deg=[-15,-7,0,7,15],feature_names=CORRECTED_FEATURES,target='CURRENT corrected MT angular error<=22.5deg; moving GT-defined pixels only',ridge=.01,iterations=40,selection='single fixed logistic candidate; calibration reporting only; no heading fitting or test tuning',sampling='entire geometrically defined support including image/internal boundaries; no strength/error/gate selection; cloud overlap removed by geometry only',runtime_GT=False,static='undefined direction excluded from classifier targets; heading false publications independently checked',unknown_background='No GT direction labels invented for unobservable/undefined background; transfer to these pixels remains a limitation',frozen={p:file_sha256(ROOT/p) for p in ['configs/readouts/constraint_residual_v01.json','configs/readouts/motion_gate_v01.json','configs/readouts/legacy_reliability_v01.json','src/mstd/v1.py','src/mstd/tensor_pipeline.py']})
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'trainer_snapshot.py');artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[Path(v).name for v in SOURCES.values()],stimulus_ids=[],input_paths=list(SOURCES.values()),input_sha256=file_sha256(out/'plan.json'),notes='Current-direction labels, independent training/calibration; full geometry-defined support; no direction/gate/MSTd update; not promoted.')
    try:
        train,tm=collect('train',out);cal,cm=collect('calibration',out);assert {c['seed'] for c in tm}=={12001,12002} and {c['seed'] for c in cm}=={14001,14002}
        y=(train['error']<=22.5).astype(float);classifier=fit_logistic(train['x'],y,weights(train['case_id']),.01,max_iterations=40)
        model=dict(schema='corrected-direction-reliability-v1',feature_names=CORRECTED_FEATURES,classifier=classifier,target=plan['target'],training_seeds=[12001,12002],calibration_seeds=[14001,14002],frozen_gate_sha256=file_sha256(ROOT/'configs/readouts/motion_gate_v01.json'),frozen_direction_sha256=file_sha256(ROOT/'configs/readouts/constraint_residual_v01.json'),training_run=out.relative_to(ROOT).as_posix(),label_GT_allowed_offline_only=True,weight='continuous probability times native amplitude; no hard confidence threshold')
        p=corrected_confidence(model,cal['x']);target=cal['error']<=22.5;w=weights(cal['case_id']);metrics=dict(samples=len(target),training_samples=len(y),brier=float(w@((p-target)**2)),positive_fraction=float(w@target),mean_probability=float(w@p),constant_probability_brier=float(w@((float(weights(train['case_id'])@y)-target)**2)),calibration_not_heading_acceptance=True)
        dump_json(out/'model.json',model);dump_json(out/'calibration_metrics.json',metrics)
        dest=ROOT/'configs/readouts/corrected_reliability_candidate_v01.json';cfgpath=ROOT/'configs/model_corrected_reliability_candidate_v01.json'
        if dest.exists() or cfgpath.exists():raise FileExistsError('versioned candidate exists; do not overwrite')
        shutil.copy2(out/'model.json',dest);cfg=load(ROOT/'configs/model_no_motion_gate_control_v01.json');cfg['heading_weighting'].update(model_path=dest.relative_to(ROOT).as_posix(),model_sha256=file_sha256(dest));dump_json(cfgpath,cfg);dump_json(out/'export.json',dict(model=str(dest.relative_to(ROOT)),config=str(cfgpath.relative_to(ROOT)),promoted=False))
        assert all(file_sha256(ROOT/f)==h for f,h in plan['frozen'].items());dump_json(out/'completion.json',dict(complete=True,trained=True,test_used=False));artifact['status']='completed';print('[fit complete]',out,metrics,flush=True)
    except BaseException:artifact['status']='failed';raise
    finally:register_run(out,artifact)

if __name__=='__main__':main()
