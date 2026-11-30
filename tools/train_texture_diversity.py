"""Fixed-budget offline V1 direction training: two versus eight ground textures."""
import sys,copy,time,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.v1 import MotionEnergyV1
from mstd.selfmotion import Camera,Motion
from mstd.reliability_scenes import plane_image
from mstd.direction_field_audit import partition
from mstd.spatial_direction_readout import v1_features,predict as teacher_predict
from mstd.spatial_relation_readout import factor_features
from mstd.calibration import file_sha256,inspect_stimulus,write_stimulus
from mstd.v1_recording import dump_json,iter_stimulus
from train_full_support_relations import balanced_weights
from train_vote_moment_readout import fit as continue_fit,BASE
from check_learned_heading import load
from run_mt_spatial_controls import register_run,append_index

CONTROL='experiments/validation/20261123_202701__vote_moment_readout_fit__py_rate_cpu__r01'
SEEDS=[30001,30002,36001,36002,36003,36004,36005,36006]
FRESH=[37001,37002,37003,37004]


def main():
    started=time.monotonic();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'experiments/validation'/f'{stamp}__texture_diversity_fit__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    inp=ROOT/'input/stimuli/selfmotion'/f'texture_diversity_train__80x80__f000040__dt50ms__v01__t{stamp}';inp.mkdir(parents=True,exist_ok=False)
    plan=dict(base=BASE,control=CONTROL,training_seeds=SEEDS,fresh_validation_seeds=FRESH,validation_profile='texture_diversity',
        models=['continued_point','diverse_point'],training_headings=[-10,0,10],training_speeds=[1.5,3,6],frames=[12,16,20],v1_center_delay=4,
        architecture='Same435-32-tanh-2; same point_only initialization and normalization',extra_iterations=100,
        objective='Unchanged weighted unit-direction MSE +.05 norm anchor +L2.0001; no moment or relation penalty',
        budget=dict(total=100800,ground=43200,uniform=57600,ground_samples_per_case_frame=200),
        control_reuse='Frozen continued_point: same base weights, same extra100 LBFGS steps on original2-seed data; no additional fitting',
        change='8 textures instead of2 under the same total budget: each ground frame sparse4x8 lattice versus4x2; phases span borders',
        unknown_direction='Frozen global_context weak teacher only; no invented analytic direction',
        role_budget=dict(core=.25,other_valid_ground=.25,undefined_teacher=.10,uniform=.40),
        regressions=dict(plus7='34001-34003 all3speeds',failed_texture='35002 all3headings/3speeds',original=[14001,24001,29003]),
        inference='V1 rates only; no GT, pose, region selector, depth, speed or coordinates; original strengths/gate/MSTd frozen',
        acceptance=dict(local_bin_mae=22.5,direction_coverage=.95,heading_valid_fraction=.95,heading_gap_to_same_model_oracle=1,static_false_publications=0),
        selection='Single predeclared candidate; new37000 seeds never scored before weights freeze; no post-test tuning')
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py')
    prior=ROOT/BASE;old=load(prior/'freeze.json');control=ROOT/CONTROL;cf=load(control/'freeze.json')
    assert file_sha256(prior/'models.json')==old['model_sha256'] and file_sha256(control/'models.json')==cf['model_sha256']
    frozen=dict(cf['frozen_sources']);frozen[CONTROL+'/models.json']=cf['model_sha256'];frozen['tools/train_vote_moment_readout.py']=file_sha256(ROOT/'tools/train_vote_moment_readout.py')
    frozen['src/mstd/direction_field_audit.py']=file_sha256(ROOT/'src/mstd/direction_field_audit.py')
    assert all(file_sha256(ROOT/p)==sha for p,sha in frozen.items());dump_json(out/'frozen_sources.json',frozen)
    sources=load(prior/'training_sources.json');assert set(FRESH).isdisjoint(SEEDS)
    assert all(s['case']['seed'] not in FRESH for s in sources)
    dump_json(out/'seed_registration.json',dict(registered_before_data_and_training=True,training=SEEDS,holdout=FRESH,existing_regression=[34001,34002,34003,35002,14001,24001,29003]))
    base=load(prior/'models.json')['point_only'];teacher=load(ROOT/'experiments/validation/20261123_182039__spatial_direction_diagnostic__py_rate_cpu__r01/candidates.json')['global_context']
    camera=Camera();v1=MotionEnergyV1(80,80,.05,'numpy','cpu');xs=[];ys=[];roles=[];ids=[];positions=[];manifest=[]
    old_ground={(s['case']['seed'],s['case']['heading'],s['case']['speed']):s for s in sources if s['case']['kind']=='ground'}
    ci=0
    for si,seed in enumerate(SEEDS):
        for heading in [-10,0,10]:
            for speed in [1.5,3,6]:
                c=dict(index=ci,kind='ground',split='train',seed=seed,heading=heading,speed=speed,frames=40);motion=Motion(speed_mps=speed,heading_deg=heading)
                if (seed,heading,speed) in old_ground:
                    original=old_ground[seed,heading,speed];dat=ROOT/original['path'];sha=original['sha256'];assert file_sha256(dat)==sha
                else:
                    dat=inp/f'c{ci:04d}_train.dat';write_stimulus(dat,80,80,(plane_image(camera,'ground',motion.pose(p*.05),seed).tobytes() for p in range(40)));sha=file_sha256(dat)
                    dump_json(dat.with_suffix('.dat.json'),dict(schema='texture-diversity-train-v1',**c,width=80,height=80,channels=1,frame_ms=50,intrinsics=camera.intrinsics,truth='Independent offline analytic labels only'))
                    append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=80,height=80,frames=40,channels=1,sha256=sha,scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
                assert inspect_stimulus(dat)['frames']==40
                manifest.append(dict(case=c,path=dat.relative_to(ROOT).as_posix(),sha256=sha));v1.reset()
                for p,im in iter_stimulus(dat,max_frames=21):
                    raw=v1.step(im,p*.05)
                    if p not in plan['frames']:continue
                    phase=plan['frames'].index(p);yo=(si+phase)%4;xo=(2*si+phase)%8
                    yy,xx=np.mgrid[yo:80:4,xo:80:8];xy=np.column_stack([xx.ravel(),yy.ravel()]);assert len(xy)==200
                    x=v1_features(raw,xy);prior_y=teacher_predict(teacher,x);prior_y/=np.maximum(np.linalg.norm(prior_y,axis=1)[:,None],1e-12)
                    labels=partition(camera,motion,p-4);defined=labels['defined'][xy[:,1],xy[:,0]];gt=labels['gt'][xy[:,1],xy[:,0]];gt/=np.maximum(np.linalg.norm(gt,axis=1)[:,None],1e-12)
                    role=np.where(defined,np.where(labels['legacy_core'][xy[:,1],xy[:,0]],0,1),2).astype('u1')
                    xs.append(factor_features(x).astype('f4'));ys.append(np.where(defined[:,None],gt,prior_y).astype('f4'));roles.append(role);ids.append(np.full(len(xy),ci,'i4'));positions.append(np.column_stack([np.full(len(xy),p),np.full(len(xy),p-4),xy]).astype('i4'))
                ci+=1
        print('[diversity data] ground textures',si+1,'/',len(SEEDS),flush=True)
    a=np.load(prior/'training_data.npz');old_sources=load(prior/'training_sources.json')
    old_ids=a['case_ids'];old_roles=a['role'];old_xy=a['frame_center_xy'];old_targets=a['targets'];old_x=a['features']
    for oi,s in enumerate(old_sources):
        if s['case']['kind']!='uniform':continue
        mask=old_ids==oi;dat=ROOT/s['path'];assert file_sha256(dat)==s['sha256']
        c=copy.deepcopy(s['case']);c['index']=ci;manifest.append(dict(case=c,path=s['path'],sha256=s['sha256']))
        xs.append(old_x[mask]);ys.append(old_targets[mask]);roles.append(old_roles[mask]);ids.append(np.full(mask.sum(),ci,'i4'));positions.append(old_xy[mask]);ci+=1
    x=np.concatenate(xs);y=np.concatenate(ys);role=np.concatenate(roles);case=np.concatenate(ids);xy=np.concatenate(positions);w=balanced_weights(case,role)
    assert x.shape==(100800,435) and np.isfinite(x).all() and np.isfinite(y).all()
    ground=case<72;assert ground.sum()==43200 and (~ground).sum()==57600
    assert set(np.unique(role))=={0,1,2,3}
    check=dict(samples=len(x),ground_samples=int(ground.sum()),uniform_samples=int((~ground).sum()),cases=len(manifest),
        uniform_features_exact=True,weights_by_role={str(k):float(w[role==k].sum()) for k in range(4)},
        spatial_min=xy[ground,2:4].min(axis=0).tolist(),spatial_max=xy[ground,2:4].max(axis=0).tolist(),
        unknown_gt_never_used_in_pairs=True,training_holdout_disjoint=True,training_base_model_sha256=old['model_sha256'])
    np.savez_compressed(out/'training_data.npz',features=x,targets=y,role=role,case_ids=case,frame_center_xy=xy,weights=w)
    dump_json(out/'preflight.json',check);dump_json(out/'training_sources.json',manifest);dump_json(inp/'manifest.json',dict(plan=plan,cases=manifest))
    control_model=load(control/'models.json')['continued_point'];assert control_model['extra_iterations']==100 and control_model['moment_lambda']==0
    for k in ['mean','scale']:assert control_model[k]==base[k]
    # Empty moment arrays are unused when lambda=0. The optimizer/objective are identical to the cached control.
    candidate=continue_fit(base,x,y,w,np.empty(0,dtype=int),np.empty(0,dtype=int),np.empty(0),0.,'diverse_point')
    candidate['role']='experimental_texture_diversity_readout';candidate['training_seeds']=SEEDS
    models=dict(continued_point=control_model,diverse_point=candidate);dump_json(out/'models.json',models)
    assert all(file_sha256(ROOT/p)==sha for p,sha in frozen.items())
    dump_json(out/'freeze.json',dict(model_sha256=file_sha256(out/'models.json'),frozen_sources=frozen,training_data_sha256=file_sha256(out/'training_data.npz'),fresh_validation_seeds=FRESH,no_holdout_selection=True))
    dump_json(out/'completion.json',dict(complete=True,wall_seconds=time.monotonic()-started,samples=len(x),ground_textures=len(SEEDS),no_vote_changes_at_inference=True))
    for folder,kind in [(inp,'stimulus'),(out,'validation')]:register_run(folder,dict(schema='mstd-artifact-v1',id=folder.name,kind=kind,status='completed',parent_run_ids=[Path(BASE).name,Path(CONTROL).name],stimulus_ids=[inp.name],input_paths=[inp.relative_to(ROOT).as_posix()],input_sha256=file_sha256(inp/'manifest.json'),notes='Single predeclared8-ground-texture candidate vs cached2-texture equal-budget point continuation; same100800 samples, architecture, initialization, loss and100steps. No GT inference; all other modules frozen.'))
    print('OUTPUT',out,flush=True)


if __name__=='__main__':main()
