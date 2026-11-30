"""Bounded spatial V1 readout and within-texture information diagnostic.

No V1/gate/MSTd parameter changes. No model promotion or test-based tuning.
"""
import sys,json,random,shutil,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.spatial_direction_readout import v1_features,predict as predict_spatial,OFFSETS_XY
from mstd.multiscale_direction_candidate import predict84
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.learned_readout import predict as predict_old,eight_activity,UNITS
from mstd.motion_validity import scores
from mstd.selfmotion import Camera,Motion,spawn
from mstd.reliability_scenes import samples
from mstd.reliability_replay import reduce_fields,replay
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig
from mstd.v1_recording import dump_json,iter_stimulus
from mstd.calibration import write_stimulus,file_sha256,inspect_stimulus
from mstd.readout_calibration import render_case
from check_learned_heading import GATE,load,model as make_mstd
from ground_texture_localization import image
from localize_ground_error import corner,angular
from run_mt_spatial_controls import register_run,append_index

OLD='experiments/validation/20261123_162208__ground_readout_nonlinear__py_rate_cpu__r01'
MATCHED='experiments/validation/20261123_175838__matched_ground_localization__py_rate_cpu__r01'
OLD_INPUT='input/stimuli/selfmotion/matched_ground_localization__80x80__f000040__dt50ms__v01__t20261123_175838'
ALL_METHODS=['old_linear','old_diagnostic','global_point','global_context','adapted_point','adapted_context']

def transform(x,mode):
    return np.tile(x[:,:84],(1,5)) if mode=='replicated_center' else x

def fit(x,y,ids,mode,label):
    import torch
    torch.set_num_threads(1)
    x=transform(x,mode).astype(float);y=y.astype(float)
    _,inv,n=np.unique(ids,return_inverse=True,return_counts=True);w=1/n[inv];w/=w.sum()
    mean=w@x;scale=np.sqrt(w@((x-mean)**2));scale[scale<1e-8]=1
    z=torch.tensor(np.clip((x-mean)/scale,-6,6));target=torch.tensor(y);weights=torch.tensor(w)
    rng=np.random.default_rng(1734);h=32
    w1=torch.nn.Parameter(torch.tensor(rng.normal(0,.04,(420,h))));b1=torch.nn.Parameter(torch.zeros(h,dtype=torch.float64))
    w2=torch.nn.Parameter(torch.tensor(rng.normal(0,.08,(h,2))));b2=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64));params=[w1,b1,w2,b2]
    opt=torch.optim.LBFGS(params,max_iter=150,history_size=10,line_search_fn='strong_wolfe');history=[]
    def closure():
        opt.zero_grad();pred=torch.tanh(z@w1+b1)@w2+b2
        loss=(weights*((pred-target)**2).sum(dim=1)).sum()+.0001*((w1*w1).sum()+(w2*w2).sum())/2
        loss.backward();history.append(float(loss.detach()))
        if len(history)%40==0:print('[fit]',label,'evaluations',len(history),'loss',history[-1],flush=True)
        return loss
    opt.step(closure);closure()
    result=dict(kind='tanh_spatial_v1_v1',feature_mode=mode,offsets_xy=OFFSETS_XY,mean=mean.tolist(),scale=scale.tolist(),
        w1=w1.detach().numpy().tolist(),b1=b1.detach().numpy().tolist(),w2=w2.detach().numpy().tolist(),b2=b2.detach().numpy().tolist(),
        seed=1734,hidden=32,l2=.0001,max_iterations=150,loss=history,gradient_inf=max(float(p.grad.abs().max()) for p in params),
        samples=len(x),training_cases=len(np.unique(ids)),role='diagnostic_only' if label.startswith('adapted') else 'experimental_candidate')
    print('[fitted]',label,'loss',history[-1],flush=True);return result

def surface(camera,motion,p):
    xy,flow,_=samples(camera,'ground',motion,max(1,p-4),50);xy=xy.astype(int)
    valid=np.zeros((80,80),'u1');gt=np.zeros((80,80,2));valid[xy[:,1],xy[:,0]]=1;gt[xy[:,1],xy[:,0]]=flow
    y,x=np.indices((80,80));mask=(cv2.distanceTransform(valid,cv2.DIST_L2,3)>=4)&(x>=6)&(x<74)&(y>=6)&(y<74)
    return mask,gt

def shifted(base,angle,speed):
    u=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
    return np.stack([cv2.warpAffine(base,np.array([[1,0,(p-4)*speed*u[0]],[0,1,(p-4)*speed*u[1]]],dtype='f4'),(80,80),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101) for p in range(9)]),u

def main():
    started=time.monotonic();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'experiments/validation'/f'{stamp}__spatial_direction_diagnostic__py_rate_cpu__r01';out.mkdir(parents=True,exist_ok=False)
    inp=ROOT/'input/stimuli/selfmotion'/f'spatial_direction_diagnostic__80x80__mixed__dt50ms__v01__t{stamp}';inp.mkdir(parents=True,exist_ok=False)
    plan=dict(train_seeds=[30001,30002],calibration_seeds=[30003],holdout_seeds=[31001,31002,31003],
        adaptation_seeds=[14001,24001,29003],train_headings=[-10,0,10],test_headings=[-7,0,7],
        train_speeds_mps=[1.5,3,6],test_speeds_mps=[1.5,3,6],train_frames=[12,16,20],test_frames=[20,39],
        train_uniform_speeds=[.125,.5,1],test_uniform_speeds=[.125,.5,1],uniform_angles=list(range(0,360,45)),
        adaptation_train_base_frame=8,adaptation_check_base_frame=12,adaptation_check_angles=list(np.arange(22.5,360,45)),adaptation_check_speeds=[.25,.75],
        frame_ms=50,width=80,height=80,v1_delay_frames=4,feature_offsets_xy=OFFSETS_XY,feature_pool_radius=2,
        models=['global_point','global_context','adapted_point','adapted_context'],architecture='420-32-tanh-2, fixed seed1734, L2=.0001, L-BFGS150',
        control='Identical architecture; point model repeats center84 five times. Same parameter count does not imply identical effective regularization.',
        adaptation_scope='Train ONLY uniform translations of earlier original texture frame8; validate off-grid translations of frame12, then actual ground frames20..39. No actual ground GT used to fit adapted heads. Diagnostic only, not independent-texture deployment.',
        truth_inputs=False,gate='Frozen old gate and old vector amplitude for every MSTd branch',selection='No tuning or selection on calibration/holdout; report both global heads',
        acceptance=dict(local_bin_mae_deg=22.5,ungated_direction_coverage=.95,heading_valid_fraction=.95,heading_mae_gap_to_oracle_deg=1),
        inference='Only 3x28 V1 maps, no RGB, coordinates, GT direction/heading/depth/speed',
        out_of_scope='V1 filters, E/I spikes, motion gate, MSTd dynamics/readout/feedback unchanged')
    frozen_names=['src/mstd/v1.py','src/mstd/motion_validity.py','src/mstd/tensor_pipeline.py','src/mstd/reliability_replay.py','src/mstd/mstd.py','src/mstd/validity.py','src/mstd/readout.py',GATE,OLD+'/candidates.json']
    frozen={s:file_sha256(ROOT/s) for s in frozen_names};dump_json(out/'plan.json',plan);dump_json(out/'frozen_sources.json',frozen)
    shutil.copy2(__file__,out/'source_snapshot.py');shutil.copy2(ROOT/'src/mstd/spatial_direction_readout.py',out/'readout_source_snapshot.py')
    gate=load(ROOT/GATE);old=load(ROOT/OLD/'candidates.json')['nonlinear84'];camera=Camera();v1=MotionEnergyV1(80,80,.05,'numpy','cpu');cases=[]
    original={seed:np.stack([im for _,im in iter_stimulus(ROOT/OLD_INPUT/f's{seed}.dat')]) for seed in plan['adaptation_seeds']}
    cfg=dict(intrinsics=camera.intrinsics,mstd_template_count=9,mstd_dynamics=vars(DynamicsConfig()),mstd_validity=vars(ValidityConfig(mode='geometry_support')),mstd_readout=vars(ReadoutConfig(mode='local_quadratic')))
    dump_json(out/'mstd_config.json',cfg);net=make_mstd(ArrayOps(),cfg,80,80)

    def save_input(c,pixels):
        name=f'c{len(cases):04d}_{c["split"]}';c=dict(name=name,**c,frames=len(pixels),stimulus=name+'.dat')
        dat=inp/c['stimulus'];write_stimulus(dat,80,80,(im.tobytes() for im in pixels));c['sha256']=file_sha256(dat)
        assert inspect_stimulus(dat)['frames']==len(pixels)
        dump_json(dat.with_suffix('.dat.json'),dict(schema='spatial-direction-diagnostic-input-v1',**c,width=80,height=80,channels=1,frame_ms=50,intrinsics=camera.intrinsics,coordinates='x-right,y-down',truth='Analytic translation; diagnostic-only targets never inference inputs'))
        append_index(ROOT/'input/registry.csv',dict(path=dat.relative_to(ROOT).as_posix(),width=80,height=80,frames=len(pixels),channels=1,sha256=c['sha256'],scope='reusable'),['path','width','height','frames','channels','sha256','scope'])
        cases.append(c);return c

    def pixels_for(c):
        if c['kind']=='uniform':
            images,_,d=render_case(dict(width=80,height=80,frames=40,border=6),dict(seed=c['seed'],kind='texture',angle_deg=c['angle'],speed_px_frame=c['speed'],moving=True,photometric='steady'))
            return images,None,d
        motion=Motion(mode='static') if c.get('static') else Motion(speed_mps=c['speed'],heading_deg=c['heading'])
        rng=random.Random(c['seed']);world=[spawn(camera,motion.pose(0),'ground',rng) for _ in range(600)]
        return np.stack([image(camera,motion,world,'original',c['seed'],i) for i in range(40)]),motion,None

    def dataset(split,seeds,headings,ground_speeds,uniform_speeds,uniform_offset=0):
        xs=[];ys=[];ids=[];indices=[];checks=[];descriptions=[]
        for seed in seeds:
            descriptions += [dict(split=split,kind='ground',seed=seed,heading=h,speed=s) for h in headings for s in ground_speeds]
            descriptions += [dict(split=split,kind='uniform',seed=seed,angle=a+uniform_offset,speed=s) for a in range(0,360,45) for s in uniform_speeds]
        for i,c in enumerate(descriptions):
            pixels,motion,d=pixels_for(c);c=save_input(c,pixels);v1.reset();start=sum(len(z) for z in xs)
            frames=[12,16,20] if split=='train' else [28,32,36]
            for p,im in enumerate(pixels[:max(frames)+1]):
                raw=v1.step(im,p*.05)
                if p not in frames:continue
                if motion is not None:mask,gt=surface(camera,motion,p)
                else:
                    y,x=np.indices((80,80));mask=(x>=6)&(x<74)&(y>=6)&(y<74);gt=np.broadcast_to(d,(80,80,2))
                yy,xx=np.nonzero(mask);choice=np.random.default_rng([seed,i,p,2001]).choice(len(xx),min(128,len(xx)),replace=False);xy=np.column_stack([xx[choice],yy[choice]])
                target=gt[xy[:,1],xy[:,0]];target=target/np.maximum(np.linalg.norm(target,axis=1)[:,None],1e-12)
                xs.append(v1_features(raw,xy).astype('f4'));ys.append(target.astype('f4'));ids.append(np.full(len(xy),i,'i4'))
                indices.append(np.column_stack([np.full(len(xy),p),np.full(len(xy),p-4),xy]).astype('i4'))
            checks.append(dict(case=c,start=start,stop=sum(len(z) for z in xs)))
            if (i+1)%12==0:print('[features]',split,i+1,'/',len(descriptions),flush=True)
        x=np.concatenate(xs);y=np.concatenate(ys);identity=np.concatenate(ids)
        np.savez_compressed(out/(split+'_samples.npz'),features=x,targets=y,case_ids=identity,frame_center_xy=np.concatenate(indices))
        dump_json(out/(split+'_cases.json'),checks);return x,y,identity,checks

    train=dataset('train',[30001,30002],[-10,0,10],[1.5,3,6],[.125,.5,1])
    models={}
    for key,mode in [('global_point','replicated_center'),('global_context','neighborhood')]:models[key]=fit(*train[:3],mode,key)
    dump_json(out/'global_candidates.json',models)
    cal=dataset('calibration',[30003],[-5,5],[3],[.25,.75],15)
    calibration={key:float(angular(predict_spatial(m,transform(cal[0],m['feature_mode'])),cal[1]).mean()) for key,m in models.items()}
    dump_json(out/'calibration_summary.json',calibration);print('[calibration]',calibration,flush=True)

    # Within-texture probes: every local target is a controlled uniform shift,
    # never the ground heading that will later be tested.
    ax=[];ay=[];ai=[];adapt_cases=[]
    for seed in plan['adaptation_seeds']:
        base=original[seed][8];support,_=surface(camera,Motion(speed_mps=3),12);yy,xx=np.nonzero(support)
        for speed in [.125,.5,1]:
            for angle in range(0,360,45):
                pixels,u=shifted(base,angle,speed);c=save_input(dict(split='adaptation_train',kind='uniform_original_texture',seed=seed,base_frame=8,speed=speed,angle=angle),pixels)
                v1.reset()
                for p,im in enumerate(pixels):raw=v1.step(im,p*.05)
                choice=np.random.default_rng([seed,angle,int(speed*1000),44]).choice(len(xx),min(256,len(xx)),replace=False);xy=np.column_stack([xx[choice],yy[choice]])
                ax.append(v1_features(raw,xy).astype('f4'));ay.append(np.tile(u,(len(xy),1)).astype('f4'));ai.append(np.full(len(xy),len(adapt_cases),'i4'));adapt_cases.append(c)
        print('[adaptation features]',seed,flush=True)
    adaptation=(np.concatenate(ax),np.concatenate(ay),np.concatenate(ai));np.savez_compressed(out/'adaptation_samples.npz',features=adaptation[0],targets=adaptation[1],case_ids=adaptation[2]);dump_json(out/'adaptation_cases.json',adapt_cases)
    for key,mode in [('adapted_point','replicated_center'),('adapted_context','neighborhood')]:models[key]=fit(*adaptation,mode,key)
    dump_json(out/'candidates.json',models)
    freeze=dict(candidates_sha256=file_sha256(out/'candidates.json'),global_candidates_sha256=file_sha256(out/'global_candidates.json'),frozen_sources=frozen,
        heldout_seeds=plan['holdout_seeds'],calibration=calibration,selection='none; fixed both comparisons',frozen_before_all_following_checks=True)
    dump_json(out/'freeze.json',freeze)
    # Verify adapted heads before using them as information probes.
    self_checks=[]
    for seed in plan['adaptation_seeds']:
        base=original[seed][12];support,_=surface(camera,Motion(speed_mps=3),16);ratio,contrast=corner(base);mask=support&(ratio>=.02)&(contrast>=5);yy,xx=np.nonzero(mask);xy=np.column_stack([xx,yy])
        for speed in [.25,.75]:
            for angle in np.arange(22.5,360,45):
                pixels,u=shifted(base,float(angle),speed);save_input(dict(split='adaptation_check',kind='uniform_original_texture',seed=seed,base_frame=12,speed=speed,angle=float(angle)),pixels);v1.reset()
                for p,im in enumerate(pixels):raw=v1.step(im,p*.05)
                x=v1_features(raw,xy);self_checks.append(dict(seed=seed,speed=speed,angle=float(angle),n=len(xy),errors={key:float(angular(predict_spatial(m,transform(x,m['feature_mode'])),u).mean()) for key,m in models.items()}))
        print('[adaptation check]',seed,flush=True)
    dump_json(out/'adaptation_self_validation.json',self_checks)

    # Independent holdout and exact original matched-condition reproductions.
    tests=[dict(split='holdout',kind='ground',seed=s,heading=h,speed=v) for s in plan['holdout_seeds'] for h in [-7,0,7] for v in [1.5,3,6]]
    tests += [dict(split='holdout',kind='uniform',seed=31004,angle=a,speed=v) for a in range(0,360,45) for v in [.125,.5,1]]
    tests += [dict(split='holdout',kind='ground',seed=s,heading=None,speed=0,static=True) for s in plan['holdout_seeds']]
    tests += [dict(split='reproduction',kind='ground',seed=s,heading=0,speed=3) for s in plan['adaptation_seeds']]
    summaries=[];all_obs=[];columns=['case_index','processed_frame','center_frame','x','y','displacement_px','gate_kept','texture_eligible']+ALL_METHODS
    dump_json(out/'observation_columns.json',columns)
    for index,c in enumerate(tests):
        pixels,motion,d=pixels_for(c);case=save_input(c,pixels);folder=out/case['name'];folder.mkdir();v1.reset();observations=[];reduced=[];max_delta=0.;defined={}
        # Adapted heads are diagnostic only; scored on reproduction, not used
        # for independent-texture acceptance or model selection.
        active_keys=['global_point','global_context']+(['adapted_point','adapted_context'] if c['split']=='reproduction' else [])
        branches=['old_linear','old_diagnostic']+active_keys+['oracle_direction']
        for p,im in enumerate(pixels):
            raw=v1.step(im,p*.05)
            if c['kind']=='uniform':
                if p<20:continue
                y,x=np.mgrid[6:74:2,6:74:2];xy=np.column_stack([x.ravel(),y.ravel()]);x420=v1_features(raw,xy);center=x420[:,:84];gt=np.tile(d,(len(xy),1));mask=np.ones(len(xy),bool);texture=np.ones(len(xy),bool)
            else:
                x420=v1_features(raw).reshape(-1,420);center=x420[:,:84];support,gtgrid=surface(camera,motion,p)
                yy,xx=np.nonzero(support);xy=np.column_stack([xx,yy]);gt=gtgrid[yy,xx];ratio,contrast=corner(pixels[max(0,p-4)]);texture=(ratio[yy,xx]>=.02)&(contrast[yy,xx]>=5)
            x28=center.reshape(-1,3,28).sum(axis=1);oldhead=predict_old(gate['direction_readout'],x28);a8=eight_activity(oldhead);a8/=1+a8.sum(axis=1,keepdims=True);oldvector=a8@UNITS
            mask=(scores(gate,x28)>gate['threshold'])&(np.linalg.norm(oldhead,axis=1)>1e-12)
            predictions={'old_linear':oldvector,'old_diagnostic':predict84(old,center)}
            predictions.update({key:predict_spatial(models[key],transform(x420,models[key]['feature_mode'])) for key in active_keys})
            if c['kind']!='uniform':
                amplitude=np.linalg.norm(oldvector,axis=1)*mask;original_field=(oldvector*mask[:,None]).reshape(80,80,2)
                fields=[]
                for key in branches[:-1]:
                    v=predictions[key];unit=v/np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-12);fields.append(np.moveaxis((unit*amplitude[:,None]).reshape(80,80,2),-1,0))
                oracle=np.moveaxis(original_field,-1,0).copy();unit=gtgrid/np.maximum(np.linalg.norm(gtgrid,axis=2,keepdims=True),1e-12)
                if not c.get('static') and p>=5:oracle[:,support]=(unit*np.linalg.norm(original_field,axis=2)[:,:,None])[support].T
                fields.append(oracle);actual=np.moveaxis(original_field,-1,0)
                max_delta=max(max_delta,max(float(np.max(abs(np.linalg.norm(v,axis=0)-np.linalg.norm(actual,axis=0)))) for v in fields))
                np.testing.assert_allclose([np.linalg.norm(v,axis=0) for v in fields],np.broadcast_to(np.linalg.norm(actual,axis=0),(len(fields),80,80)),atol=1e-12)
                reduced.append(reduce_fields(net,fields,[actual]*len(fields)))
                if p<20:continue
                selected=xy[:,1]*80+xy[:,0];values={k:v[selected] for k,v in predictions.items()};gate_kept=mask[selected]
            else:values=predictions;gate_kept=mask
            for key,v in values.items():
                prior=defined.setdefault(key,[0,0]);prior[0]+=int((np.linalg.norm(v,axis=1)>1e-12).sum());prior[1]+=len(v)
            error=np.column_stack([angular(values[k],gt) if k in values else np.full(len(xy),-1.) for k in ALL_METHODS])
            if c.get('static'):error[:]=-1
            obs=np.column_stack([np.full(len(xy),index),np.full(len(xy),p),np.full(len(xy),p-4),xy,np.linalg.norm(gt,axis=1),gate_kept,texture,error]);observations.append(obs)
            if p==30 and c['split']=='reproduction':
                np.savez_compressed(folder/'frame30.npz',input=pixels[p-4],positions=xy,gt=gtgrid,old_vector=original_field,gate=mask.reshape(80,80),surface=support,texture=texture,
                    **{k:values[k] for k in values})
        obs=np.concatenate(observations);np.savez_compressed(folder/'local_samples.npz',values=obs);all_obs.append(obs)
        kept=obs[:,6]>0;eligible=obs[:,7]>0;record=dict(case_index=index,case=case,local={},mstd={},direction_only_amplitude_max_delta=max_delta)
        if not c.get('static'):
            for j,key in enumerate(ALL_METHODS):
                if (obs[:,8+j]<0).all():continue
                e=obs[:,8+j];record['local'][key]=dict(all_mae_deg=float(e.mean()),eligible_mae_deg=float(e[eligible].mean()),ungated_direction_coverage=defined[key][0]/defined[key][1],kept_mae_deg=float(e[eligible&kept].mean()) if (eligible&kept).any() else None,deleted_mae_deg=float(e[eligible&~kept].mean()) if (eligible&~kept).any() else None,gate_fraction=float(kept[eligible].mean()),within_22p5_fraction=float((e[eligible]<=22.5).mean()))
        if reduced:
            rows=replay(net,reduced,.05)
            with (folder/'estimates.jsonl').open('x',encoding='utf-8') as stream:
                for p,states in enumerate(rows):stream.write(json.dumps(dict(frame=p,center_frame=p-4,branches=dict(zip(branches,states))))+'\n')
            for j,key in enumerate(branches):
                stable=[r[j] for r in rows[20:]];valid=[r for r in stable if r['valid']]
                record['mstd'][key]=dict(frames=20,valid_frames=len(valid),candidate_mae_deg=float(np.mean([abs(r['candidate_deg']-c['heading']) for r in stable])) if c['heading'] is not None else None,
                    formal_mae_deg=float(np.mean([abs(r['alpha_x_deg']-c['heading']) for r in valid])) if valid and c['heading'] is not None else None)
        summaries.append(record);dump_json(out/'summary_partial.json',summaries)
        if (index+1)%6==0:print('[holdout/reproduction]',index+1,'/',len(tests),flush=True)
    assert frozen=={s:file_sha256(ROOT/s) for s in frozen}
    assert freeze['candidates_sha256']==file_sha256(out/'candidates.json')
    dump_json(out/'summary.json',summaries);np.savez_compressed(out/'all_observations.npz',values=np.concatenate(all_obs))
    dump_json(inp/'manifest.json',dict(plan=plan,cases=cases));dump_json(out/'completion.json',dict(complete=True,wall_seconds=time.monotonic()-started,frozen_sources_unchanged=True,candidates_frozen_before_checks=True,cases=len(cases),evaluation_cases=len(tests)))
    for folder,kind in [(inp,'stimulus'),(out,'validation')]:register_run(folder,dict(schema='mstd-artifact-v1',id=folder.name,kind=kind,status='completed',parent_run_ids=[Path(MATCHED).name],stimulus_ids=[inp.name],input_paths=[inp.relative_to(ROOT).as_posix()],input_sha256=file_sha256(inp/'manifest.json'),notes='Only continuous direction readout changed; matched-architecture center/neighbor, independent seeds, within-texture controlled-shift diagnostic, frozen V1/gate/MSTd.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
