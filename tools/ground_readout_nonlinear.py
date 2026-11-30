"""Paired28/84 linear readout candidates. Frozen V1/gate/MSTd, disjoint scenes."""
import sys,json,random,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load,GATE,model as mstd_model
from ground_texture_localization import image,angle_error
from mstd.selfmotion import Camera,Motion,spawn
from mstd.reliability_scenes import samples
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.readout_pooling import SpatialReadoutPool
from mstd.learned_readout import predict,eight_activity,UNITS
from mstd.motion_validity import scores
from mstd.reliability_replay import reduce_fields,replay
from mstd.localization import rate_activity
from mstd.readout_calibration import render_case
from mstd.calibration import write_stimulus,file_sha256
from mstd.v1_recording import dump_json
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig
from run_mt_spatial_controls import register_run,append_index

def fit(x,y,ids,ridge=.01):
    _,inverse,n=np.unique(ids,return_inverse=True,return_counts=True);weights=1/n[inverse];weights/=weights.sum()
    mean=weights@x;scale=np.sqrt(weights@((x-mean)**2));scale[scale<1e-8]=1
    z=(x-mean)/scale;bias=weights@y
    coef=np.linalg.solve(z.T@(z*weights[:,None])+ridge*np.eye(x.shape[1]),z.T@((y-bias)*weights[:,None]))/scale[:,None]
    return dict(weights=coef.tolist(),bias=(bias-mean@coef).tolist(),ridge=ridge,input_features=x.shape[1])

def fit_nonlinear(x,y,ids):
    import torch
    torch.set_num_threads(1)
    rng=np.random.default_rng(1284);selected=[]
    for identity in np.unique(ids):
        index=np.flatnonzero(ids==identity);selected.extend(rng.choice(index,min(512,len(index)),replace=False))
    selected=np.asarray(selected);x=np.asarray(x[selected],float);y=np.asarray(y[selected],float);ids=ids[selected]
    _,inverse,n=np.unique(ids,return_inverse=True,return_counts=True);weights=1/n[inverse];weights/=weights.sum()
    mean=weights@x;scale=np.sqrt(weights@((x-mean)**2));scale[scale<1e-8]=1
    z=torch.tensor(np.clip((x-mean)/scale,-6,6),dtype=torch.float64);target=torch.tensor(y);w=torch.tensor(weights)
    h=32;w1=torch.nn.Parameter(torch.tensor(rng.normal(0,.08,(84,h))));b1=torch.nn.Parameter(torch.zeros(h,dtype=torch.float64))
    w2=torch.nn.Parameter(torch.tensor(rng.normal(0,.08,(h,2))));b2=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64));params=[w1,b1,w2,b2]
    optimizer=torch.optim.LBFGS(params,max_iter=150,history_size=10,line_search_fn='strong_wolfe');history=[]
    def closure():
        optimizer.zero_grad();v=torch.tanh(z@w1+b1)@w2+b2
        loss=(w*((v-target)**2).sum(dim=1)).sum()+.0001*((w1*w1).sum()+(w2*w2).sum())/2
        loss.backward();history.append(float(loss.detach()));return loss
    optimizer.step(closure);closure()
    result=dict(kind='tanh84',mean=mean.tolist(),scale=scale.tolist(),w1=w1.detach().numpy().tolist(),b1=b1.detach().numpy().tolist(),w2=w2.detach().numpy().tolist(),b2=b2.detach().numpy().tolist(),
        training_only=True,hidden=32,ridge=.0001,seed=1284,max_iterations=150,objective=history,gradient_inf=max(float(p.grad.abs().max()) for p in params))
    print('[nonlinear fit]',len(x),'samples, loss',history[-1],flush=True)
    return result

def predict_new(model,x):
    if model.get('kind')=='tanh84':
        z=np.clip((x-model['mean'])/model['scale'],-6,6)
        return np.tanh(z@np.asarray(model['w1'])+model['b1'])@np.asarray(model['w2'])+model['b2']
    return x@np.asarray(model['weights'])+model['bias']

def main():
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');rid=f'{stamp}__ground_readout_nonlinear__py_rate_cpu__r01'
    out=ROOT/'experiments/validation'/rid;out.mkdir(parents=True,exist_ok=False)
    sid=f'ground_readout_nonlinear__80x80__f000040__dt50ms__v01__t{stamp}';inp=ROOT/'input/stimuli/selfmotion'/sid;inp.mkdir(parents=True,exist_ok=False)
    plan=dict(train_seeds=[25001,25002],calibration_seeds=[25003],test_seeds=[27001,27002],
        train_headings=[-10,0,10],calibration_headings=[-5,5],test_headings=[-7,0,7],
        speed_mps=3,frame_ms=50,frames=40,warmup_frames=20,radius=2,ridge=.01,
        models=['linear84','nonlinear84'],selection='lowest calibration case-macro direction MAE, ties favor28; freeze before test',
        truth_inputs=False,heading_compare='New direction, same old vector magnitude and old frozen gate; no MSTd retuning',
        targets=dict(local_mae_deg=22.5,local_coverage=.95,heading_mae_deg=2.,heading_valid_fraction=.95),
        scope='Experimental readout candidates, not spiking MT; original failed scenes are reproduction, not blind test')
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'tool_snapshot.py')
    gate=load(ROOT/GATE);gate_sha=file_sha256(ROOT/GATE);camera=Camera();op=ArrayOps();pool=SpatialReadoutPool(op,80,80,2)
    cfg=dict(intrinsics=camera.intrinsics,mstd_template_count=9,mstd_dynamics=vars(DynamicsConfig()),
        mstd_validity=vars(ValidityConfig(mode='geometry_support')),mstd_readout=vars(ReadoutConfig(mode='local_quadratic')))
    net=mstd_model(op,cfg,80,80);records=[];dataset={};models={};selected=None
    for split,seeds,headings in [('train',[25001,25002],[-10,0,10]),('calibration',[25003],[-5,5]),('test',[27001,27002],[-7,0,7]),('reproduction',[14001,24001],[0])]:
        if split=='train':
            previous=ROOT/'experiments/validation/20261123_161252__ground_readout_candidate__py_rate_cpu__r01'
            a=np.load(previous/'training_samples.npz')
            models={'linear84':load(previous/'candidates.json')['preserve84'],'nonlinear84':fit_nonlinear(a['x84'],a['targets'],a['case_ids'])}
            dump_json(out/'candidates.json',models)
            continue
        cases=[]
        for seed in seeds:
            for kind in ['original','balanced','ground_dots']:
                for heading in headings:cases.append(dict(seed=seed,kind=kind,heading=heading,flat=False,static=False))
            if split!='reproduction':
                for speed in [.25,.75]:
                    for angle in range(0,360,45):cases.append(dict(seed=seed,kind='texture',heading=None,flat=True,static=False,speed=speed,angle=angle))
                cases.append(dict(seed=seed,kind='original',heading=None,flat=False,static=True))
        xs=[];ys=[];ids=[];evals=[]
        for index,c in enumerate(cases):
            name=f'{split}_c{index:03d}';seed=c['seed'];motion=Motion(mode='static') if c['static'] else Motion(speed_mps=3,heading_deg=c['heading'] or 0)
            rng=random.Random(seed);world=[spawn(camera,motion.pose(0),'ground',rng) for _ in range(600)]
            if c['flat']:
                p=dict(width=80,height=80,frames=40,border=6)
                pixels,_,displacement=render_case(p,dict(seed=seed,kind='texture',angle_deg=c['angle'],speed_px_frame=c['speed'],moving=True,photometric='steady'))
            else:pixels=np.stack([image(camera,motion,world,c['kind'],seed,i) for i in range(40)])
            dat=inp/(name+'.dat');write_stimulus(dat,80,80,(p.tobytes() for p in pixels))
            case=dict(name=name,split=split,**c,stimulus=dat.name,stimulus_sha256=file_sha256(dat));records.append(case)
            dump_json(dat.with_suffix('.dat.json'),dict(**case,frames=40,frame_ms=50,width=80,height=80,channels=1,
                truth='Uniform analytic image translation for flat; reliability_scenes.samples for ground'))
            append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=80,height=80,frames=40,channels=1,
                sha256=case['stimulus_sha256'],scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
            v1=MotionEnergyV1(80,80,.05,'numpy','cpu');sample_x=[];sample_y=[];accepted=[];reduced=[]
            for i in range(40):
                raw=v1.step(pixels[i],i*.05);pooled=pool(raw);x84=np.moveaxis(pooled.reshape(84,80,80),0,-1).reshape(-1,84)
                x28=np.moveaxis(pooled.sum(axis=0),0,-1).reshape(-1,28)
                old=predict(gate['direction_readout'],x28);a=eight_activity(old);a/=1+a.sum(axis=1,keepdims=True)
                oldfield=(a@UNITS).reshape(80,80,2);mask=((scores(gate,x28)>gate['threshold'])&(np.linalg.norm(old,axis=1)>1e-12)).reshape(80,80)
                fields=[np.moveaxis(oldfield,-1,0)*mask[None]]
                if models:
                    for key in ['linear84','nonlinear84']:
                        v=predict_new(models[key],x84).reshape(80,80,2);length=np.linalg.norm(v,axis=2)
                        unit=np.divide(v,length[:,:,None],out=np.zeros_like(v),where=length[:,:,None]>1e-12)
                        fields.append(np.moveaxis(unit*np.linalg.norm(oldfield,axis=2)[:,:,None],-1,0)*mask[None])
                    reduced.append(reduce_fields(net,fields,[fields[0]]*len(fields)))
                if i<20:continue
                if c['flat']:
                    y,x=np.mgrid[6:74:2,6:74:2];xy=np.column_stack([x.ravel(),y.ravel()]);flow=np.tile(displacement,(len(xy),1))
                else:
                    xy,flow,_=samples(camera,'ground',motion,i-4,50);xy=xy.astype(int)
                    keep=(xy[:,0]>=6)&(xy[:,0]<74)&(xy[:,1]>=6)&(xy[:,1]<69)&(xy[:,1]>44)
                    if not c['static']:keep&=np.linalg.norm(flow,axis=1)>=.05
                    xy=xy[keep];flow=flow[keep]
                choice=np.random.default_rng([index,i,771]).choice(len(xy),min(128,len(xy)),replace=False)
                xy=xy[choice];flow=flow[choice];flat=xy[:,1]*80+xy[:,0]
                target=flow/np.maximum(np.linalg.norm(flow,axis=1)[:,None],1e-12)
                sample_x.append(x84[flat]);sample_y.append(target);accepted.append(mask[xy[:,1],xy[:,0]])
            xx=np.concatenate(sample_x);yy=np.concatenate(sample_y);keep=np.concatenate(accepted)
            if split=='train':xs.append(xx);ys.append(yy);ids.append(np.full(len(xx),index))
            if models:
                predictions={'old':predict(gate['direction_readout'],xx.reshape(-1,3,28).sum(axis=1))}
                predictions.update({key:predict_new(m,xx) for key,m in models.items()})
                metrics={key:dict(mae_deg=float(angle_error(v,yy).mean()) if not c['static'] else None,
                    gate_coverage=float(keep.mean())) for key,v in predictions.items()}
                if not c['flat']:
                    rows=replay(net,reduced,.05);folder=out/name;folder.mkdir()
                    with (folder/'estimates.jsonl').open('x',encoding='utf-8') as f:
                        for i,row in enumerate(rows):f.write(json.dumps(dict(frame=i,gt_heading_deg=c['heading'],branches={b:s for b,s in zip(['old','linear84','nonlinear84'],row)}))+'\n')
                    for j,key in enumerate(['old','linear84','nonlinear84']):
                        stable=rows[20:];valid=[r[j] for r in stable if r[j]['valid']]
                        metrics[key].update(valid_frames=len(valid),heading_candidate_mae_deg=float(np.mean([abs(r[j]['candidate_deg']-c['heading']) for r in stable])) if not c['static'] else None,
                            heading_formal_mae_deg=float(np.mean([abs(r['alpha_x_deg']-c['heading']) for r in valid])) if valid and not c['static'] else None)
                evals.append(dict(case=case,metrics=metrics))
            if (index+1)%6==0:print('[progress]',split,index+1,'/',len(cases),flush=True)
        if split=='train':
            xx=np.concatenate(xs);yy=np.concatenate(ys);idarray=np.concatenate(ids)
            np.savez_compressed(out/'training_samples.npz',x84=xx.astype('f4'),targets=yy.astype('f4'),case_ids=idarray)
            models={'refit28':fit(xx.reshape(-1,3,28).sum(axis=1),yy,idarray),'preserve84':fit(xx,yy,idarray)}
            dump_json(out/'candidates.json',models)
        else:
            dataset[split]=evals;dump_json(out/(split+'_summary.json'),evals)
            if split=='calibration':
                avg={key:float(np.mean([r['metrics'][key]['mae_deg'] for r in evals if not r['case']['static']])) for key in models}
                selected=min(avg,key=lambda k:(avg[k],k!='linear84'));dump_json(out/'freeze.json',dict(selected=selected,calibration_macro_mae=avg,
                    candidates_sha256=file_sha256(out/'candidates.json'),gate_sha256=gate_sha,heldout_seeds=[27001,27002]))
                print('[frozen]',selected,avg,flush=True)
    assert file_sha256(ROOT/GATE)==gate_sha
    dump_json(inp/'manifest.json',dict(cases=records,protocol=plan));dump_json(out/'summary.json',dataset)
    for folder,kind in [(inp,'stimulus'),(out,'validation')]:register_run(folder,dict(schema='mstd-artifact-v1',id=folder.name,kind=kind,status='completed',
        parent_run_ids=['20261120_204922__ground_texture_localization__py_rate_cpu__r01'],stimulus_ids=[sid],input_paths=[inp.relative_to(ROOT).as_posix()],
        input_sha256=file_sha256(inp/'manifest.json'),notes='Paired28/84 candidates; training/calibration/test separated; V1, old gate and MSTd frozen; old-magnitude heading comparison.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
