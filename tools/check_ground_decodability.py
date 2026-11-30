"""Independent diagnostic training/validation, NEVER a production MT repair."""
import sys,json,shutil,argparse
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.v1 import MotionEnergyV1
from mstd.reliability_scenes import camera_for,fixed_world,samples
from mstd.selfmotion import Motion
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_residual_entry_controls import load
from run_mt_spatial_controls import register_run
from localize_ground_error import angular,corner
OFFSETS=[(0,0),(-1,0),(1,0),(0,-1),(0,1),(-4,0),(4,0),(0,-4),(0,4)]
SOURCE={'train':'experiments/validation/20261119_183756_459__reliability_collect_train__py_rate_cpu__r01','validation':'experiments/validation/20261119_184208_942__reliability_collect_calibration__py_rate_cpu__r01'}

def features(raw,xy):
    # Exact unpooled 3x28 populations; no image/coordinates as learned inputs.
    raw=np.asarray(raw);xy=np.asarray(xy,dtype=int);h,w=raw.shape[-2:];flat=raw.reshape(84,h,w)
    x=np.concatenate([flat[:,np.clip(xy[:,1]+dy,0,h-1),np.clip(xy[:,0]+dx,0,w-1)].T for dx,dy in OFFSETS],axis=1).astype('f4')
    gain=x.mean(1,keepdims=True);return np.concatenate([x/np.maximum(gain,1e-12),np.log1p(gain)],axis=1)

def collect(split,out):
    p=load(ROOT/SOURCE[split]/'protocol.json');path=ROOT/p['manifest'];assert file_sha256(path)==p['manifest_sha256'];cases=[c for c in load(path)['cases'] if not c['static']];camera=camera_for(80,80);v1=MotionEnergyV1(80,80);xx=[];yy=[];ids=[];pos=[]
    for ci,c in enumerate(cases):
        dat=path.parent/c['stimulus'];assert file_sha256(dat)==c['stimulus_sha256'];im=np.memmap(dat,dtype='u1',mode='r',offset=25,shape=(40,80,80));motion=Motion(speed_mps=c['speed_mps'],heading_deg=c['heading_deg']);world=fixed_world(camera,c['seed']);v1.reset()
        for i in range(37):
            raw=v1.step(im[i],i*.05)
            if i not in [20,28,36]:continue
            xy,flow,_=samples(camera,c['scene'],motion,i-4,50,world);norm=np.linalg.norm(flow,axis=1);ok=(xy[:,0]>=0)&(xy[:,0]<=79)&(xy[:,1]>=0)&(xy[:,1]<=79)&(norm>1e-12)
            if c['scene']=='cloud' and len(xy)>1:ok&=np.sqrt(np.partition(((xy[:,None]-xy[None])**2).sum(-1),1,axis=1)[:,1])>=3
            chosen=np.flatnonzero(ok);rng=np.random.default_rng(np.random.SeedSequence([c['seed'],ci,i,1901]));chosen=rng.choice(chosen,min(len(chosen),64 if split=='train' else 128),replace=False);q=np.rint(xy[chosen]).astype(int)
            # Cloud labels remain at subpixel analytic point; nearest sampled V1
            # recorded as an approximation, same rule in train/validation.
            xx.append(features(raw,q));yy.append((flow[chosen]/norm[chosen,None]).astype('f4'));ids.append(np.full(len(chosen),ci,'i4'));pos.append(np.column_stack([np.full(len(chosen),i),xy[chosen]]).astype('f4'))
        im._mmap.close()
        if (ci+1)%15==0:print('[collect]',split,ci+1,len(cases),flush=True)
    x,y,identity=np.concatenate(xx),np.concatenate(yy),np.concatenate(ids);np.savez_compressed(out/(split+'_data.npz'),x=x,y=y,case_id=identity,positions=np.concatenate(pos));dump_json(out/(split+'_sources.json'),dict(manifest=path.relative_to(ROOT).as_posix(),sha256=file_sha256(path),cases=cases));return x,y,identity,cases

def predict(model,x):
    z=np.clip((x-model['mean'])/model['scale'],-6,6);h=np.tanh(z@np.asarray(model['w1'])+model['b1']);h=np.tanh(h@np.asarray(model['w2'])+model['b2']);v=h@np.asarray(model['w3'])+model['b3'];return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)

def fit(x,y,out):
    import torch
    torch.set_num_threads(1);torch.manual_seed(1901);rng=np.random.default_rng(1901);mean=x.mean(0);scale=x.std(0);scale[scale<1e-6]=1
    z=torch.tensor(np.clip((x-mean)/scale,-6,6));target=torch.tensor(y);net=torch.nn.Sequential(torch.nn.Linear(757,128),torch.nn.Tanh(),torch.nn.Linear(128,64),torch.nn.Tanh(),torch.nn.Linear(64,2));opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0001);history=[]
    for step in range(600):
        idx=rng.choice(len(x),min(1024,len(x)),replace=False);v=net(z[idx]);length=torch.sqrt((v*v).sum(1)+1e-6);direction=v/length[:,None];loss=((direction-target[idx])**2).sum(1).mean()+.05*((length-1)**2).mean();opt.zero_grad();loss.backward();opt.step()
        if step%100==0:history.append(float(loss.detach()));print('[train]',step,float(loss.detach()),flush=True)
    layers=[net[0],net[2],net[4]];model=dict(kind='independent_unpooled_V1_diagnostic_v1',mean=mean.tolist(),scale=scale.tolist(),offsets=OFFSETS,history=history)
    for i,layer in enumerate(layers,1):model['w'+str(i)]=layer.weight.detach().numpy().T.tolist();model['b'+str(i)]=layer.bias.detach().numpy().tolist()
    dump_json(out/'decoder.json',model);return model

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume-data');args=ap.parse_args()
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];out=ROOT/'experiments/validation'/f'{stamp}__V1_placeholder__py_rate_cpu__r01'.replace('V1_placeholder','v1_ground_decodability');out.mkdir(parents=True,exist_ok=False)
    plan=dict(role='Independent diagnostic, not production repair',train_seeds=[12001,12002],validation_seeds=[14001,14002],never_fit_or_select_on=[13001,13002,13003],training='one fixed 757-128-64-2 tanh MLP, Adam600 steps lr.001 batch1024 seed1901 L2.0001',features='9 unpooled84channel V1 populations offsets0/±1/±4 plus log shared gain; no image, GT, coordinates, speed or scene inputs',sampling='all geometric GT-defined support incl borders; random64train/128validation positions xframes20/28/36; no error/motiongate/strength selection',frames='same fixed V1 profile, causal9frame history, labels centerp-4',validation_gate='For EACH ground heading -7/0/+7 at3m/s over both validation seeds: MAE<=22.5deg, within22.5>=90%, nonzero output>=95%; plus independent16uniform1/2px translation selfcheck same criteria',failure_exit='If validation fails, do not open target test V1 for this candidate; root cause UNDETERMINED; decoder not qualified. No retry/tuning on validation/test.',test_if_qualified='same archived failed positions/V1/window, report full, MT-wrong, both-image-good MT-wrong subsets; no GT selector at inference',frozen={f:file_sha256(ROOT/f) for f in ['src/mstd/v1.py','src/mstd/learned_mt.py','src/mstd/constraint_direction_readout.py','configs/readouts/constraint_residual_v01.json','configs/model_constraint_residual_reliable_v01.json']})
    dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'runner_snapshot.py');artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[Path(v).name for v in SOURCE.values()],stimulus_ids=[],input_paths=list(SOURCE.values()),input_sha256=file_sha256(out/'plan.json'),notes='Fixed independent V1 diagnostic training and validation; test blocked until qualified; not production repair, no root-cause claim from failed decoder.')
    try:
        if args.resume_data:
            prior=ROOT/args.resume_data;previous=load(prior/'plan.json');assert all(file_sha256(ROOT/f)==h for f,h in previous['frozen'].items());assert previous['training']==plan['training'] and previous['features']==plan['features']
            shutil.copy2(prior/'decoder.json',out/'decoder.json');model=load(out/'decoder.json');a=np.load(prior/'validation_data.npz');x,y,ids=a['x'],a['y'],a['case_id'];cases=load(prior/'validation_sources.json')['cases'];dump_json(out/'resumed_from.json',dict(source=args.resume_data,decoder_sha256=file_sha256(prior/'decoder.json'),validation_data_sha256=file_sha256(prior/'validation_data.npz'),retrained=False));artifact['parent_run_ids'].append(prior.name)
        else:
            x,y,_,cases=collect('train',out);assert {c['seed'] for c in cases}=={12001,12002};model=fit(x,y,out);del x,y
            x,y,ids,cases=collect('validation',out)
        digest=file_sha256(out/'decoder.json');assert {c['seed'] for c in cases}=={14001,14002};v=predict(model,x);error=angular(v,y);metrics=[]
        for heading in [-7,0,7]:
            choose=np.isin(ids,[i for i,c in enumerate(cases) if c['scene']=='ground' and c['speed_mps']==3 and c['heading_deg']==heading]);e=error[choose];nonzero=np.linalg.norm(v[choose],axis=1)>1e-12;metrics.append(dict(heading=heading,n=int(choose.sum()),mae=float(e.mean()),within22p5=float((e<=22.5).mean()),nonzero=float(nonzero.mean())))
        camera=camera_for(80,80);rng=np.random.default_rng(51001);base=cv2.GaussianBlur(rng.integers(0,256,(120,120),dtype='u1'),(3,3),.6)[20:100,20:100];ratio,contrast=corner(base);gy,gx=np.indices((80,80));keep=(gx>=12)&(gx<68)&(gy>=12)&(gy<68)&(ratio>=.02)&(contrast>=5);q=np.column_stack([gx[keep],gy[keep]]);v1=MotionEnergyV1(80,80);controls=[]
        for speed in [1.,2.]:
            for angle in range(0,360,45):
                d=speed*np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))]);v1.reset()
                for i in range(9):
                    shift=(i-4)*d;im=cv2.warpAffine(base,np.array([[1,0,shift[0]],[0,1,shift[1]]],dtype='f4'),(80,80),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101);raw=v1.step(im,i*.05)
                e=angular(predict(model,features(raw,q)),d);controls.append(dict(speed=speed,angle=angle,mae=float(e.mean()),within22p5=float((e<=22.5).mean())))
        ground_pass=all(m['mae']<=22.5 and m['within22p5']>=.9 and m['nonzero']>=.95 for m in metrics);control_pass=all(m['mae']<=22.5 and m['within22p5']>=.9 for m in controls);qualified=ground_pass and control_pass
        dump_json(out/'validation.json',dict(ground=metrics,uniform_controls=controls,ground_pass=ground_pass,uniform_pass=control_pass,qualified=qualified));assert file_sha256(out/'decoder.json')==digest
        dump_json(out/'completion.json',dict(complete=True,qualified=qualified,test_evaluated=False,root_cause='undetermined until qualified frozen diagnostic passes the fixed target positions',production_modified=False));artifact['status']='completed';print('OUTPUT',out,'QUALIFIED',qualified,metrics,flush=True)
        if qualified:print('Qualified model frozen; target evaluation is the next dependent step, not yet completed.',flush=True)
        assert all(file_sha256(ROOT/f)==h for f,h in plan['frozen'].items())
    except BaseException:artifact['status']='failed';raise
    finally:register_run(out,artifact)
if __name__=='__main__':main()
