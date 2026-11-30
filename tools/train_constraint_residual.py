"""Independent offline training of identity-initialized residual direction heads."""
import sys,time,shutil,copy
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.constraint_direction_readout import RateConstraints,combine
from mstd.v1 import MotionEnergyV1
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.calibration import file_sha256
from check_learned_heading import load
from run_mt_spatial_controls import register_run
BASE='experiments/validation/20261123_211957__texture_diversity_fit__py_rate_cpu__r01'
FRESH=[43001,43002,43003,43004]


def fit(x,old,target,weights,roles,base,use_constraints,label):
    import torch
    torch.set_num_threads(1);x=x.astype(float).copy()
    if not use_constraints:x[:,-32:]=0
    mean=weights@x;scale=np.sqrt(weights@((x-mean)**2));scale[scale<1e-8]=1
    z=torch.tensor(np.clip((x-mean)/scale,-6,6));old=old/np.maximum(np.linalg.norm(old,axis=1,keepdims=True),1e-12)
    known=roles!=2;good=known&((old*target).sum(axis=1)>=np.cos(np.deg2rad(22.5)));target=target.copy();target[~known]=old[~known]
    y=torch.tensor(target.astype(float));o=torch.tensor(old);w=torch.tensor(weights);keep=torch.tensor(good|~known)
    rng=np.random.default_rng(1734);w1=torch.nn.Parameter(torch.tensor(rng.normal(0,.04,(469,32))));b1=torch.nn.Parameter(torch.zeros(32,dtype=torch.float64));w2=torch.nn.Parameter(torch.zeros((32,1),dtype=torch.float64));b2=torch.nn.Parameter(torch.zeros(1,dtype=torch.float64))
    parameters=[w1,b1,w2,b2];opt=torch.optim.LBFGS(parameters,max_iter=100,history_size=10,line_search_fn='strong_wolfe');history=[]
    def closure():
        opt.zero_grad();angle=np.pi/2*torch.tanh((torch.tanh(z@w1+b1)@w2+b2)[:,0]);c,s=torch.cos(angle),torch.sin(angle)
        d=torch.stack([o[:,0]*c-o[:,1]*s,o[:,0]*s+o[:,1]*c],axis=1)
        point=(w*((d-y).square().sum(1))).sum();preserve=(w*keep*((d-o).square().sum(1))).sum();anchor=(w*angle.square()).sum()
        loss=point+.5*preserve+.02*anchor+.0001*(w1.square().sum()+w2.square().sum())/2;loss.backward();history.append(dict(total=float(loss.detach()),point=float(point.detach()),preserve=float(preserve.detach()),angle_penalty=float(anchor.detach())))
        if len(history)%30==0:print('[residual fit]',label,len(history),history[-1],flush=True)
        return loss
    opt.step(closure);closure()
    model=dict(kind='constraint_residual_v1',base=base,use_constraints=use_constraints,mean=mean.tolist(),scale=scale.tolist(),w1=w1.detach().numpy().tolist(),b1=b1.detach().numpy().tolist(),w2=w2.detach().numpy().tolist(),b2=b2.detach().numpy().tolist(),hidden=32,seed=1734,max_iterations=100,angle_bound_deg=90,history=history,
        offline_preservation='lambda.5 for training GT-known oldcorrect22.5 or GT-unknown preserve-old; no such selector at inference',inference='V1rates and learned weights only; same scalar angle head everywhere',role='experimental_continuous_direction_readout')
    return model


def main():
    started=time.monotonic();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/f'{stamp}__constraint_residual_fit__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    plan=dict(base=BASE,fresh_validation_seeds=FRESH,validation_profile='constraint_residual',training_seeds=[30001,30002,36001,36002,36003,36004,36005,36006],
        models=['residual_control','constraint_residual'],architecture='469-32-tanh-1 -> bounded90deg rotation of frozen8texture output; zero output-layer initialization',
        inputs='435old V1 features +2old direction +32observable temporal/constraint statistics; physical32 zero only for control',
        objective='Same GT point loss+.5oldcorrect/unknown preservation+.02angle penalty+L2.0001; same100 LBFGS iterations',
        samples=100800,training_frames=[12,16,20],v1_delay=4,gt_scope='Independent training labels only; GT unknown target preserves frozen8texture head; no error/GT mask at runtime',
        validation='First fixed35002frame30, then independent43000frame30; full-sequence MSTd only after local gate passes',
        local_development_gate=dict(full_defined_mae_not_worse_than_base=True,old_wrong_recovered_fraction=.5,old_correct_retained_fraction=.95),
        independent_screen=dict(direction_bin_mae=22.5,all24uniform_cases_mae=22.5),
        frozen='V1 including known temporal defect, original amplitude/motion gate/MSTd/feedback/competition',selection='Single predeclared candidate and same-objective control; no after-test lambda/step search')
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');shutil.copy2(ROOT/'src/mstd/constraint_direction_readout.py',out/'readout_source_snapshot.py')
    prior=ROOT/BASE;fr=load(prior/'freeze.json');assert file_sha256(prior/'models.json')==fr['model_sha256'] and file_sha256(prior/'training_data.npz')==fr['training_data_sha256']
    frozen=dict(fr['frozen_sources']);frozen[BASE+'/models.json']=fr['model_sha256'];frozen['src/mstd/v1_tensor_probe.py']=file_sha256(ROOT/'src/mstd/v1_tensor_probe.py');frozen['src/mstd/constraint_direction_readout.py']=file_sha256(ROOT/'src/mstd/constraint_direction_readout.py')
    assert all(file_sha256(ROOT/n)==s for n,s in frozen.items());dump_json(out/'frozen_sources.json',frozen)
    dump_json(out/'seed_registration.json',dict(registered_before_extraction_and_training=True,train=plan['training_seeds'],holdout=FRESH,known_regression=[35002,14001,24001,29003]))
    a=np.load(prior/'training_data.npz');original=a['features'];target=a['targets'];weights=a['weights'];roles=a['role'];ids=a['case_ids'];indices=a['frame_center_xy'];encoded=np.empty((len(target),469),'f4');old=np.empty((len(target),2));seen=np.zeros(len(target),bool)
    base=load(prior/'models.json')['diverse_point'];sources=load(prior/'training_sources.json');model=MotionEnergyV1(80,80);solver=RateConstraints();delta=0.;fallback=[]
    for ci,s in enumerate(sources):
        dat=ROOT/s['path'];assert file_sha256(dat)==s['sha256'];model.reset()
        for frame,im in iter_stimulus(dat,max_frames=21):
            raw=model.step(im,frame*.05);which=np.flatnonzero((ids==ci)&(indices[:,0]==frame))
            if not len(which):continue
            x,h=combine(raw,base,solver,indices[which,2:4]);delta=max(delta,float(abs(x[:,:435]-original[which]).max()));encoded[which]=x;old[which]=h;seen[which]=True;fallback.append(solver.fallback_fraction)
        if (ci+1)%12==0:print('[constraint training features]',ci+1,'/',len(sources),flush=True)
    assert seen.all() and delta<1e-5
    np.savez_compressed(out/'training_features.npz',encoded=encoded,old=old)
    dump_json(out/'preflight.json',dict(samples=len(target),positions_labels_weights_unchanged=True,old_feature_reconstruction_max_delta=delta,mean_exact_fallback_fraction=float(np.mean(fallback)),max_exact_fallback_fraction=float(max(fallback))))
    models={}
    for label,use in [('residual_control',False),('constraint_residual',True)]:models[label]=fit(encoded,old,target,weights,roles,base,use,label);dump_json(out/'models_partial.json',models)
    dump_json(out/'models.json',models);assert all(file_sha256(ROOT/n)==s for n,s in frozen.items())
    dump_json(out/'freeze.json',dict(model_sha256=file_sha256(out/'models.json'),frozen_sources=frozen,training_features_sha256=file_sha256(out/'training_features.npz'),source_training_sha256=fr['training_data_sha256'],fresh_validation_seeds=FRESH,no_holdout_selection=True))
    dump_json(out/'completion.json',dict(complete=True,wall_seconds=time.monotonic()-started,samples=len(target),production_model_unchanged=True))
    artifact=load(prior/'artifact.json');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',parent_run_ids=[Path(BASE).name],stimulus_ids=artifact['stimulus_ids'],input_paths=artifact['input_paths'],input_sha256=file_sha256(prior/'training_sources.json'),notes='Independent8texture identity-initialized bounded residual direction heads. Original-only control versus observable32constraint features. Same100800samples/loss/100steps; no GT runtime selector or other layer edit.'))
    print('OUTPUT',out,flush=True)


if __name__=='__main__':main()
