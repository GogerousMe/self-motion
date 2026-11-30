"""Offline supervised training only; never imported by model inference."""
import sys,copy,json,shutil,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.spatial_relation_readout import factor_features
from mstd.spatial_direction_readout import v1_features,predict as teacher_predict
from mstd.direction_field_audit import partition
from mstd.v1 import MotionEnergyV1
from mstd.selfmotion import Camera,Motion
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json,iter_stimulus
from check_learned_heading import load,GATE
from run_mt_spatial_controls import register_run

PARENT='experiments/validation/20261123_182039__spatial_direction_diagnostic__py_rate_cpu__r01'
SPECTRUM='experiments/validation/20261123_185218__direction_spectrum_controls__py_rate_cpu__r01'

def relation_penalty(direction,target,pairs,pair_weight):
    """GT differences, never a penalty making all neighboring vectors equal."""
    q,p=pairs[:,1],pairs[:,0];delta=target[q]-target[p];error=(direction[q]-direction[p])-delta
    return (pair_weight*(error.square().sum(dim=1)/(.01+delta.square().sum(dim=1)))).sum()


def fit(features,targets,weights,pairs,pair_weights,pair_lambda,label):
    import torch
    torch.set_num_threads(1);x=features.astype(float);y=targets.astype(float);w=weights.astype(float)
    mean=w@x;scale=np.sqrt(w@((x-mean)**2));scale[scale<1e-8]=1
    z=torch.tensor(np.clip((x-mean)/scale,-6,6));target=torch.tensor(y);weight=torch.tensor(w)
    edge=torch.tensor(pairs,dtype=torch.long);edge_weight=torch.tensor(pair_weights,dtype=torch.float64)
    rng=np.random.default_rng(1734);w1=torch.nn.Parameter(torch.tensor(rng.normal(0,.04,(435,32))));b1=torch.nn.Parameter(torch.zeros(32,dtype=torch.float64))
    w2=torch.nn.Parameter(torch.tensor(rng.normal(0,.08,(32,2))));b2=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64));params=[w1,b1,w2,b2]
    opt=torch.optim.LBFGS(params,max_iter=200,history_size=10,line_search_fn='strong_wolfe');history=[]
    def closure():
        opt.zero_grad();v=torch.tanh(z@w1+b1)@w2+b2;length=torch.sqrt(v.square().sum(dim=1)+1e-6);d=v/length[:,None]
        point=(weight*((d-target).square().sum(dim=1))).sum();anchor=.05*(weight*(length-1).square()).sum()
        pair=relation_penalty(d,target,edge,edge_weight) if pair_lambda else torch.tensor(0.,dtype=torch.float64)
        loss=point+anchor+pair_lambda*pair+.0001*(w1.square().sum()+w2.square().sum())/2
        loss.backward();history.append(dict(total=float(loss.detach()),point=float(point.detach()),pair=float(pair.detach()),anchor=float(anchor.detach())))
        if len(history)%40==0:print('[fit]',label,len(history),history[-1],flush=True)
        return loss
    opt.step(closure);closure()
    print('[fitted]',label,history[-1],flush=True)
    return dict(kind='factorized_relation_v1',mean=mean.tolist(),scale=scale.tolist(),w1=w1.detach().numpy().tolist(),b1=b1.detach().numpy().tolist(),w2=w2.detach().numpy().tolist(),b2=b2.detach().numpy().tolist(),
        hidden=32,seed=1734,max_iterations=200,pair_lambda=pair_lambda,history=history,gradient_inf=max(float(p.grad.abs().max()) for p in params),
        inference_inputs='Only nonnegative420 V1 neighborhood rates; no GT/region/pose/coordinates',role='experimental_continuous_direction_readout')


def balanced_weights(case,role):
    result=np.zeros(len(case));budget={0:.25,1:.25,2:.10,3:.40}
    for k,mass in budget.items():
        keep=role==k;ids,counts=np.unique(case[keep],return_counts=True)
        for identity,count in zip(ids,counts):result[keep&(case==identity)]=mass/(len(ids)*count)
    assert abs(result.sum()-1)<1e-12
    return result


def main():
    started=time.monotonic();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/f'{stamp}__full_support_relation_fit__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    plan=dict(training_seeds=[30001,30002],frames=[12,16,20],feature='435 normalized spectra plus relative neighborhood energies; preserves all raw ratios up to a common gain',
        models=dict(point_only=0.,relations=.1),loss='unit-direction point loss +.05 length anchor +lambda GT-difference loss +L2.0001',
        pair_denominator='.01+||GT_q-GT_p||^2',edges=['horizontal2px','vertical4px','horizontal8px','vertical8px'],
        supervised_budget=dict(core=.25,other_valid_ground=.25,uniform=.40,undefined_teacher=.10),
        undefined='No invented GT direction. Preserve the frozen old-context teacher as a weak prior, explicitly not ground truth.',
        pair_budget=dict(ground=.6,uniform=.4),teacher='old_context weights frozen; never GT masks selecting inference outputs',
        architecture='435-32-tanh-2; same seed1734; LBFGS200; fixed before validation',fresh_validation_seeds=[34001,34002,34003,34004],
        allowed_gt='User explicitly authorized independent offline supervised labels. GT never passed into inference or actual output selection.',
        no_smoothing='Neighbor penalty matches true direction differences, including nonzero expansion; not agreement.',selection='No tuning after holdout')
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');shutil.copy2(ROOT/'src/mstd/spatial_relation_readout.py',out/'inference_source_snapshot.py')
    frozen={p:file_sha256(ROOT/p) for p in ['src/mstd/v1.py','src/mstd/motion_validity.py','src/mstd/tensor_pipeline.py','src/mstd/mstd.py','src/mstd/validity.py','src/mstd/readout.py','src/mstd/heading_feedback.py',GATE,PARENT+'/candidates.json',SPECTRUM+'/candidates.json']};dump_json(out/'frozen_sources.json',frozen)
    camera=Camera();v1=MotionEnergyV1(80,80,.05,'numpy','cpu');teacher=load(ROOT/PARENT/'candidates.json')['global_context']
    inputs=ROOT/load(ROOT/PARENT/'artifact.json')['input_paths'][0];cases=load(ROOT/PARENT/'train_cases.json');xs=[];ys=[];roles=[];identities=[];indices=[];edges=[];edge_groups=[];scene_ground=[];sources=[];count=0
    for ci,row in enumerate(cases):
        c=row['case'];dat=inputs/c['stimulus'];assert file_sha256(dat)==c['sha256'];sources.append(dict(case=c,path=dat.relative_to(ROOT).as_posix(),sha256=c['sha256']))
        ground=c['kind']=='ground';scene_ground.append(ground);motion=Motion(speed_mps=c['speed'],heading_deg=c['heading']) if ground else None;v1.reset()
        for p,im in iter_stimulus(dat,max_frames=21):
            raw=v1.step(im,p*.05)
            if p not in plan['frames']:continue
            # Lattice phases include all image edges over the three frames.
            phase=plan['frames'].index(p);yo=(phase+c['seed'])%4;xo=phase%2 if ground else (phase+c['seed'])%4
            yy,xx=np.mgrid[yo:80:4,xo:80:(2 if ground else 4)];shape=xx.shape;xy=np.column_stack([xx.ravel(),yy.ravel()]);n=len(xy)
            x=v1_features(raw,xy);prior=teacher_predict(teacher,x);prior/=np.maximum(np.linalg.norm(prior,axis=1)[:,None],1e-12)
            if ground:
                labels=partition(camera,motion,p-4);defined=labels['defined'][xy[:,1],xy[:,0]];gt=labels['gt'][xy[:,1],xy[:,0]];gt/=np.maximum(np.linalg.norm(gt,axis=1)[:,None],1e-12)
                role=np.where(defined,np.where(labels['legacy_core'][xy[:,1],xy[:,0]],0,1),2).astype('u1')
            else:
                theta=np.radians(c['angle']);d=np.array([np.cos(theta),np.sin(theta)])*c['speed'];previous=xy-d
                defined=(previous[:,0]>=0)&(previous[:,0]<80)&(previous[:,1]>=0)&(previous[:,1]<80);gt=np.broadcast_to(d/max(np.linalg.norm(d),1e-12),(n,2));role=np.where(defined,3,2).astype('u1')
            target=np.where(defined[:,None],gt,prior);xs.append(factor_features(x).astype('f4'));ys.append(target.astype('f4'));roles.append(role);identities.append(np.full(n,ci,'i4'));indices.append(np.column_stack([np.full(n,p),np.full(n,p-4),xy]).astype('i4'))
            grid=np.arange(n).reshape(shape);valid=defined.reshape(shape)
            for ei,(dy,dx) in enumerate([(0,1),(1,0),(0,4 if ground else 2),(2,0)]):
                h,w=shape;aa=grid[:h-dy if dy else h,:w-dx if dx else w];bb=grid[dy:,dx:];ok=valid[:h-dy if dy else h,:w-dx if dx else w]&valid[dy:,dx:]
                pair=np.column_stack([aa[ok]+count,bb[ok]+count]);edges.append(pair);edge_groups.append(np.full(len(pair),ci*4+ei,'i4'))
            count+=n
        if (ci+1)%12==0:print('[coverage data]',ci+1,'/',len(cases),'samples',count,flush=True)
    x=np.concatenate(xs);y=np.concatenate(ys);case_id=np.concatenate(identities);role=np.concatenate(roles);pair=np.concatenate(edges);pair_group=np.concatenate(edge_groups);weight=balanced_weights(case_id,role)
    pair_weight=np.zeros(len(pair));scene_ground=np.asarray(scene_ground)
    for ground,mass in [(True,.6),(False,.4)]:
        select=scene_ground[pair_group//4]==ground;groups,counts=np.unique(pair_group[select],return_counts=True)
        for identity,n in zip(groups,counts):pair_weight[select&(pair_group==identity)]=mass/(len(groups)*n)
    assert abs(pair_weight.sum()-1)<1e-12
    np.savez_compressed(out/'training_data.npz',features=x,targets=y,case_ids=case_id,role=role,weights=weight,frame_center_xy=np.concatenate(indices),pairs=pair,pair_weights=pair_weight)
    dump_json(out/'training_sources.json',sources);print('[dataset]',len(x),'samples',len(pair),'GT pairs',flush=True)
    models={}
    for label,strength in plan['models'].items():
        models[label]=fit(x,y,weight,pair,pair_weight,strength,label);dump_json(out/'models_partial.json',models)
    dump_json(out/'models.json',models);assert frozen=={p:file_sha256(ROOT/p) for p in frozen}
    dump_json(out/'freeze.json',dict(model_sha256=file_sha256(out/'models.json'),training_data_sha256=file_sha256(out/'training_data.npz'),frozen_sources=frozen,fresh_validation_seeds=plan['fresh_validation_seeds'],no_holdout_selection=True))
    dump_json(out/'completion.json',dict(complete=True,samples=len(x),pairs=len(pair),wall_seconds=time.monotonic()-started,supervised_training_only=True))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(PARENT).name,Path(SPECTRUM).name],stimulus_ids=[inputs.name],input_paths=[inputs.relative_to(ROOT).as_posix()],input_sha256=file_sha256(out/'training_sources.json'),notes='User-authorized independent offline supervised readout training. Full-support labels and weak undefined-region teacher; point-only vs true-neighbor-difference loss. No GT input/selection at inference.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
