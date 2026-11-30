"""Continue frozen point readout: equal-step control vs vote-weighted GT moments.

GT is used in independent offline training only. No heading, pose, mask, or
moment calibration is supplied to actual direction inference.
"""
import sys,copy,shutil,json,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.v1 import MotionEnergyV1
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.spatial_direction_readout import v1_features
from mstd.spatial_relation_readout import factor_features
from mstd.learned_readout import predict as raw_predict,eight_activity,UNITS
from mstd.motion_validity import scores
from mstd.calibration import file_sha256
from check_learned_heading import GATE,load
from run_mt_spatial_controls import register_run
BASE='experiments/validation/20261123_194313__full_support_relation_fit__py_rate_cpu__r01'

def horizontal_moment_loss(direction,target,selected,groups,votes):
    """Match signed mean and GT-linked spread, not neighbor agreement.

    A constant horizontal direction cannot satisfy nonzero GT spread.
    votes come from the unchanged V1/old-MT branch, detached from the model.
    """
    import torch
    p=direction[selected,0];g=target[selected,0];n=int(groups.max())+1
    total=torch.zeros(n,dtype=p.dtype,device=p.device).index_add(0,groups,votes)
    valid=total>1e-12;safe=total.clamp_min(1e-12)
    reduce=lambda v:torch.zeros(n,dtype=p.dtype,device=p.device).index_add(0,groups,votes*v)/safe
    gm=reduce(g);pm=reduce(p);center=g-gm[groups];variance=reduce(center.square());covariance=reduce(center*p)
    mean=((pm-gm).square()/(variance+.01))[valid].mean()
    spread=((covariance-variance).square()/(variance.square()+.01))[valid].mean()
    return mean+spread,mean,spread

def fit(base,x,y,w,selected,groups,votes,moment_lambda,label):
    import torch
    torch.set_num_threads(1)
    z=torch.tensor(np.clip((x.astype(float)-base['mean'])/base['scale'],-6,6));target=torch.tensor(y.astype(float));weights=torch.tensor(w)
    select=torch.tensor(selected,dtype=torch.long);group=torch.tensor(groups,dtype=torch.long);vote=torch.tensor(votes,dtype=torch.float64)
    params=[torch.nn.Parameter(torch.tensor(np.asarray(base[k]),dtype=torch.float64)) for k in ['w1','b1','w2','b2']];w1,b1,w2,b2=params
    opt=torch.optim.LBFGS(params,max_iter=100,history_size=10,line_search_fn='strong_wolfe');history=[]
    def closure():
        opt.zero_grad();v=torch.tanh(z@w1+b1)@w2+b2;length=torch.sqrt(v.square().sum(1)+1e-6);d=v/length[:,None]
        point=(weights*((d-target).square().sum(1))).sum();anchor=.05*(weights*(length-1).square()).sum()
        if moment_lambda:moment,mean,spread=horizontal_moment_loss(d,target,select,group,vote)
        else:moment=mean=spread=torch.tensor(0.,dtype=torch.float64)
        loss=point+anchor+moment_lambda*moment+.0001*(w1.square().sum()+w2.square().sum())/2;loss.backward()
        history.append(dict(total=float(loss.detach()),point=float(point.detach()),mean=float(mean.detach()),spread=float(spread.detach()),anchor=float(anchor.detach())))
        if len(history)%30==0:print('[fit]',label,len(history),history[-1],flush=True)
        return loss
    opt.step(closure);closure();result=copy.deepcopy(base)
    for k,p in zip(['w1','b1','w2','b2'],params):result[k]=p.detach().numpy().tolist()
    result.update(moment_lambda=moment_lambda,extra_iterations=100,initialization='frozen point_only',history=history,gradient_inf=max(float(p.grad.abs().max()) for p in params),role='experimental_vote_moment_direction_readout')
    print('[fitted]',label,history[-1],flush=True);return result

def diagnostic(model,x,y,selected,groups,votes):
    z=np.clip((x.astype(float)-model['mean'])/model['scale'],-6,6);p=np.tanh(z@np.asarray(model['w1'])+model['b1'])@np.asarray(model['w2'])+model['b2'];p/=np.maximum(np.linalg.norm(p,axis=1)[:,None],1e-12)
    values=[]
    for identity in np.unique(groups):
        mask=groups==identity;index=selected[mask];weight=votes[mask];weight=weight/max(weight.sum(),1e-12);gx=y[index,0];px=p[index,0];gm=weight@gx;pm=weight@px;variance=weight@((gx-gm)**2)
        values.append([pm-gm,(weight@((gx-gm)*px))/max(variance,1e-12)])
    return dict(weighted_horizontal_bias=float(np.mean(np.array(values)[:,0])),weighted_horizontal_spread_slope=float(np.mean(np.array(values)[:,1])))

def main():
    started=time.monotonic();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/f'{stamp}__vote_moment_readout_fit__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    plan=dict(base=BASE,training_seeds=[30001,30002],fresh_validation_seeds=[35001,35002,35003,35004],validation_profile='vote_moments',
        models=dict(continued_point=0.,vote_moments=1.),extra_iterations=100,initialization='Same frozen point_only weights, normalization, architecture and original point/teacher targets',
        point_objective='Unchanged unit direction point loss, length anchor.05, L2.0001, same sample budgets',
        moment_objective='GT-defined ground only: squared weighted horizontal mean error/(GTvariance+.01) + squared GT-linked covariance error/(GTvariance^2+.01)',
        votes='Exact unchanged old motion gate and direction-vector norm from V1; detached training importance only, actual response strength unchanged',
        gt_scope='Independent offline training targets only, no GT heading/pose input; no runtime mask/selector or fixed heading offset',
        exclusions='No pair smoothing, no feedback/competition, no V1/MSTd/threshold edits',selection='Both frozen before independent35001-35004; no tuning after test')
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py')
    prior=ROOT/BASE;freeze=load(prior/'freeze.json');frozen=dict(freeze['frozen_sources']);frozen[BASE+'/models.json']=file_sha256(prior/'models.json');frozen['src/mstd/spatial_relation_readout.py']=file_sha256(ROOT/'src/mstd/spatial_relation_readout.py');assert all(file_sha256(ROOT/n)==sha for n,sha in frozen.items());dump_json(out/'frozen_sources.json',frozen)
    a=np.load(prior/'training_data.npz');x=a['features'];y=a['targets'];w=a['weights'];case_id=a['case_ids'];role=a['role'];indices=a['frame_center_xy'];sources=load(prior/'training_sources.json');base=load(prior/'models.json')['point_only'];gate=load(ROOT/GATE)
    amplitude=np.full(len(x),np.nan);v1=MotionEnergyV1(80,80,.05,'numpy','cpu');reconstruction=0.
    for ci,s in enumerate(sources):
        dat=ROOT/s['path'];assert file_sha256(dat)==s['sha256'];v1.reset()
        for frame,im in iter_stimulus(dat,max_frames=21):
            raw=v1.step(im,frame*.05);which=np.flatnonzero((case_id==ci)&(indices[:,0]==frame))
            if not len(which):continue
            raw_x=v1_features(raw,indices[which,2:4]);reconstruction=max(reconstruction,float(abs(factor_features(raw_x)-x[which]).max()))
            xx=raw_x[:,:84].reshape(-1,3,28).sum(axis=1);h=raw_predict(gate['direction_readout'],xx);eight=eight_activity(h);eight/=1+eight.sum(axis=1,keepdims=True)
            keep=(scores(gate,xx)>gate['threshold'])&(np.linalg.norm(h,axis=1)>1e-12);amplitude[which]=np.linalg.norm(eight@UNITS,axis=1)*keep
        if (ci+1)%12==0:print('[training votes]',ci+1,'/',len(sources),flush=True)
    assert np.isfinite(amplitude).all() and reconstruction<1e-5
    selected=np.flatnonzero((role==0)|(role==1));keys=np.column_stack([case_id[selected],indices[selected,0]]);group_keys,groups=np.unique(keys,axis=0,return_inverse=True)
    votes=amplitude[selected];mass=np.bincount(groups,weights=votes);assert (mass>1e-12).all()
    np.savez_compressed(out/'training_votes.npz',amplitude=amplitude,selected=selected,groups=groups,group_keys=group_keys)
    dump_json(out/'preflight.json',dict(base_training=diagnostic(base,x,y,selected,groups,votes),feature_reconstruction_max_delta=reconstruction,groups=len(group_keys),gt_defined_ground_samples=len(selected),observed_vote_mass=mass.tolist()))
    models={}
    for label,strength in plan['models'].items():models[label]=fit(base,x,y,w,selected,groups,votes,strength,label);dump_json(out/'models_partial.json',models)
    dump_json(out/'models.json',models);dump_json(out/'training_diagnostics.json',dict(base=diagnostic(base,x,y,selected,groups,votes),**{k:diagnostic(m,x,y,selected,groups,votes) for k,m in models.items()}))
    assert all(file_sha256(ROOT/n)==sha for n,sha in frozen.items())
    dump_json(out/'freeze.json',dict(model_sha256=file_sha256(out/'models.json'),frozen_sources=frozen,training_data_sha256=file_sha256(prior/'training_data.npz'),training_votes_sha256=file_sha256(out/'training_votes.npz'),fresh_validation_seeds=plan['fresh_validation_seeds'],no_holdout_selection=True))
    dump_json(out/'completion.json',dict(complete=True,wall_seconds=time.monotonic()-started,feature_reconstruction_max_delta=reconstruction,no_vote_changes_at_inference=True))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(BASE).name],stimulus_ids=load(prior/'artifact.json')['stimulus_ids'],input_paths=[s['path'] for s in sources],input_sha256=file_sha256(prior/'training_sources.json'),notes='Equal-step continuation versus GT horizontal vote-moment loss. All GT offline training only; original vote amplitudes/gate/V1/MSTd unchanged.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
