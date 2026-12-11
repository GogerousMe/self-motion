"""Single versus causal response-history probes; new trajectory test after model freeze."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import shutil
import sys
import struct
import time
from pathlib import Path
from datetime import datetime,timedelta,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'cache/time_acceptance_python_deps'),str(ROOT/'src'),str(ROOT/'tools/prototypes')]
import numpy as np
import cv2
from neural_relative_yaw_probe_v01 import load,dump,sha,metrics
from neural_yaw_texture_check_v01 import W,H,FAMILIES,texture,append_registry
from neural_yaw_depth_time_check_v01 import world_points
from neural_yaw_reliability_filter_audit_v01 import SAMPLE_XY,weighted_solve
from neural_yaw_information_localization_v01 import tensor_motion,enough
from mstd.v1 import MotionEnergyV1
from mstd.constraint_direction_readout import RateConstraints
from mstd.v1_tensor_probe import EXPONENTS
from mstd.calibration import STIM_SIGNATURE,inspect_stimulus

DT=.104
N=96


def make_specs():
    specs=[]
    for split,base,instances in [('train',31000,2),('dev',41000,1),('test',51000,2)]:
        rng=np.random.default_rng(base+73)
        for fi,family in enumerate(FAMILIES):
            for li,layout in enumerate(['plane6','near_stripes']):
                for instance in range(instances):
                    seed=base+fi*100+li*10+instance;speed=[.25,.5,2.][(fi+li+instance)%3]
                    other=[.25,.5,2.][(fi+li+instance+1)%3];sign=int(rng.choice([-1,1]))
                    rates=np.zeros(N-1);cursor=int(rng.integers(18,25));events=[]
                    for value in [sign*speed,0.,-sign*speed,sign*other,0.]:
                        events.append(dict(frame=cursor,rate=float(value)));duration=int(rng.integers(8,14))
                        end=min(N-1,cursor+duration);rates[cursor:end]=value;cursor=end
                    if cursor<N-1:rates[cursor:]=0.
                    initial=float(rng.uniform(-6,6));angles=np.r_[initial,initial+np.cumsum(rates)*DT]
                    loss=(fi+li+instance)%2==1;start=int(rng.integers(33,51));duration=int(rng.integers(8,13))
                    specs.append(dict(split=split,family=family,layout=layout,instance=instance,seed=seed,
                        rate_intervals=rates.tolist(),angles_deg=angles.tolist(),events=events,
                        tx=0. if (instances==2 and instance==0) or (split=='dev' and (fi+li)%2==0) else (.12 if (fi+instance)%2==0 else -.12),
                        loss_frames=[start,start+duration-1] if loss else None,
                        name=f'{split}_{family}_{layout}_i{instance}_seed{seed}'))
    return specs


def response_features(patch,solver):
    rates=patch.reshape(-1,28);t,phase=solver.recover(rates)
    t=t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-30)
    ids={e:i for i,e in enumerate(EXPONENTS)};orders=[(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
    a=np.stack([t[:,ids[(x+1,y,z)]] for x,y,z in orders],-1)
    b=np.stack([t[:,ids[(x,y+1,z)]] for x,y,z in orders],-1)
    d=-np.stack([t[:,ids[(x,y,z+1)]] for x,y,z in orders],-1);w=np.array([1,2,1,2,2,1])
    j=np.stack([(w*a*a).sum(-1),(w*a*b).sum(-1),(w*b*b).sum(-1),(w*a*d).sum(-1),(w*b*d).sum(-1),(w*d*d).sum(-1)],-1).reshape(32,9,6).mean(1)
    aa,ab,bb,ac,bc,cc=j.T;trace=aa+bb;ridge=1e-6*np.maximum(trace,1e-12);det=np.maximum((aa+ridge)*(bb+ridge)-ab*ab,1e-30)
    u=((bb+ridge)*ac-ab*bc)/det;v=((aa+ridge)*bc-ab*ac)/det
    ratio=(trace-np.sqrt(np.maximum((aa-bb)**2+4*ab*ab,0)))/2/np.maximum(trace,1e-30)
    residual=np.maximum(cc-2*u*ac-2*v*bc+u*u*aa+2*u*v*ab+v*v*bb,0)
    temporal=np.stack([(t[:,np.array([e[2]==q for e in EXPONENTS])]**2).sum(1) for q in range(4)],1).reshape(32,9,4).mean(1)
    pooled=patch.mean(1);fractions=pooled/np.maximum(pooled.sum(1,keepdims=True),1e-12)
    physical=np.column_stack([j/np.maximum((trace+cc)[:,None],1e-12),np.clip(u,-5,5),np.clip(v,-5,5),ratio,np.log1p(residual),temporal,np.log1p(pooled.sum(1)),np.log1p(phase.reshape(32,9).mean(1))])
    feature=np.concatenate([fractions.reshape(-1),physical.reshape(-1)])
    assert feature.shape==(1408,) and np.isfinite(feature).all()
    mask=(trace>=1e-6)&(ratio>=.01)&(pooled.sum(1)>=1e-6)
    analytic=weighted_solve(np.stack([u,v],-1),mask.astype(float)) if enough(mask) else None
    return feature,analytic


def designs(x):
    # x has continuous source response endpoints20..95; common score begins24.
    current=x[4:];history=np.concatenate([x[4-i:len(x)-i] for i in range(5)],axis=1)
    mean=np.mean(np.stack([x[4-i:len(x)-i] for i in range(5)]),axis=0)
    return dict(single=current,history_mean5=mean,history_concat5=history)


def fit_probe(x,y,dev,dev_y,dev_groups,blocks,family):
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-8]=1
    z=(x-mu)/sd;zd=(dev-mu)/sd;gram=z@z.T;cross=zd@z.T;ym=float(y.mean());target=y-ym
    def macro(pred):return float(np.mean([np.mean(abs(pred[dev_groups==g]-dev_y[dev_groups==g])) for g in np.unique(dev_groups)]))
    choices=[];best=None
    if family=='ridge':
        values,vectors=np.linalg.eigh(gram/blocks);projection=vectors.T@target
        for alpha in [.01,.1,1.,10.,100.]:
            coef=vectors@(projection/(np.maximum(values,0)+len(y)*alpha));pred=(cross/blocks)@coef+ym;loss=macro(pred)
            item=dict(alpha=alpha,dev_macro_mae=loss);choices.append(item)
            if best is None or loss<best['loss']:best=dict(loss=loss,coef=coef,param=dict(alpha=alpha))
    else:
        distance=np.maximum((z*z).sum(1)[:,None]+(z*z).sum(1)[None,:]-2*gram,0)/z.shape[1]
        dev_distance=np.maximum((zd*zd).sum(1)[:,None]+(z*z).sum(1)[None,:]-2*cross,0)/z.shape[1]
        for gamma in [.1,1.,10.]:
            kernel=np.exp(-gamma*distance);kd=np.exp(-gamma*dev_distance);values,vectors=np.linalg.eigh(kernel);projection=vectors.T@target
            for alpha in [.0001,.001,.01]:
                coef=vectors@(projection/(np.maximum(values,0)+len(y)*alpha));pred=kd@coef+ym;loss=macro(pred)
                choices.append(dict(gamma=gamma,alpha=alpha,dev_macro_mae=loss))
                if best is None or loss<best['loss']:best=dict(loss=loss,coef=coef,param=dict(gamma=gamma,alpha=alpha))
    model=dict(mu=mu,sd=sd,z=z,coef=best['coef'],ym=ym,blocks=blocks,family=family,param=best['param'])
    return model,dict(selected=best['param'],dev_macro_mae=best['loss'],choices=choices)


def predict(model,x):
    z=(x-model['mu'])/model['sd'];cross=z@model['z'].T
    if model['family']=='ridge':kernel=cross/model['blocks']
    else:
        d=np.maximum((z*z).sum(1)[:,None]+(model['z']*model['z']).sum(1)[None,:]-2*cross,0)/z.shape[1]
        kernel=np.exp(-model['param']['gamma']*d)
    return kernel@model['coef']+model['ym']


def main():
    started=time.perf_counter();cv2.setNumThreads(1);specs=make_specs()
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');rid=f'{stamp}__neural_yaw_temporal_information_probe__numpy_cpu__r01'
    out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    sid=f'neural_yaw_temporal_probe__160x48__f000096__dt104ms__v01__t{stamp}';bundle=ROOT/'input/stimuli/selfmotion'/sid;bundle.mkdir(exist_ok=False)
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'];assert all(sha(ROOT/p)==h for p,h in freeze.items())
    parent='20261203_182917__neural_yaw_information_localization__numpy_cpu__r01'
    plan=dict(id=rid,parent_run=parent,source_sha256=sha(Path(__file__)),backend='numpy_cpu',numpy=np.__version__,
        purpose='information-readout diagnostic, not final neural yaw branch; frozen V1 unchanged',
        split_counts=dict(train=12,dev=6,test=12),random_schedules=True,new_texture_seed_blocks=[31000,41000,51000],
        target='same p-5..p-3 mean yaw rate, endpoints24..95 for every model; no GT lag search',
        features='1408 response-only features: spatial32x28 rate fractions and32x16 sign-invariant constraint/time/activity descriptors',
        local_flow_feature_clip='u/v clipped+-5px/frame for conditioning only; predicted yaw never clipped',
        representations=['single','history_mean5','history_concat5'],history='causal responses p,p-1,..p-4; input images support p-12..p vs p-8..p; no future',
        probes=['ridge','rbf'],ridge_alpha=[.01,.1,1,10,100],rbf_gamma=[.1,1,10],rbf_alpha=[.0001,.001,.01],
        selection='train normalization and weights only; dev visible-target macro sequence MAE for tuning; models frozen before test images generated',
        visible_target='all three source images p-5..p-3 textured; masks used only label selection/scoring, never inference features',
        prediction_policy='raw diagnostic estimates all endpoints, no claimed validity detector; unobservable target errors separately reported, not zero-filled',
        capacity_control='repeat-current5 normalized linear kernel equals single; history ridge kernel scaled1/5, RBF distances normalized by feature dimension',
        scope='new instances and event schedules within known procedural families/layouts, no independent acceptance, no GRU/STDP claims',freeze=freeze)
    dump(out/'plan.json',plan);dump(out/'split_manifest.json',specs);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    yy,xx=np.indices((H,W));pixels=np.stack([xx,yy],-1);solver=RateConstraints();conditions=[];data={};models={};selection={}
    def generate(s):
        print('GENERATE',s['split'],s['name'],flush=True);atlas=texture(s['family'],s['seed']);atlas=cv2.copyMakeBorder(atlas,512,512,512,512,cv2.BORDER_REFLECT_101);far=np.roll(atlas,(137,79),(0,1))
        path=bundle/(s['name']+'.dat');model=MotionEnergyV1(W,H,DT);features=[];patches=[];labels=[];visible=[];rich9=[];analytic=[];truth=[]
        def textured(p):return s['loss_frames'] is None or not s['loss_frames'][0]<=p<=s['loss_frames'][1]
        with path.open('xb') as stream:
            stream.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,W,H,N))
            for p in range(N):
                world=world_points(s['layout'],s['angles_deg'][p],s['tx']*p*DT,pixels);mx=(world[...,0]*50+1024).astype('f4');my=(world[...,1]*50+1024).astype('f4')
                assert mx.min()>1 and mx.max()<2046 and my.min()>1 and my.max()<2046
                image=np.where(world[...,2]==8,cv2.remap(far,mx,my,cv2.INTER_LINEAR),cv2.remap(atlas,mx,my,cv2.INTER_LINEAR)).astype('uint8')
                if not textured(p):image[:]=127
                stream.write(image.tobytes());raw=model.step(image,p*DT)
                truth.append(dict(frame=p,time_s=p*DT,angle_deg=s['angles_deg'][p],position_x_m=s['tx']*p*DT,texture_available=textured(p)))
                if p<20:continue
                patch=np.stack([raw[0,:,y,x] for x,y in SAMPLE_XY]).reshape(32,9,28);feature,a=response_features(patch,solver)
                patches.append(patch);features.append(feature);analytic.append(np.nan if a is None else a)
                labels.append((s['angles_deg'][p-3]-s['angles_deg'][p-5])/(2*DT));visible.append(all(textured(q) for q in range(p-5,p-2)));rich9.append(all(textured(q) for q in range(p-8,p+1)))
        assert inspect_stimulus(path)['frames']==N;digest=sha(path);folder=out/'sequences'/s['name'];folder.mkdir(parents=True,exist_ok=False)
        x=np.asarray(features,dtype='f4');d=dict(x=x,y=np.asarray(labels),visible=np.asarray(visible),rich9=np.asarray(rich9),analytic=np.asarray(analytic))
        np.savez_compressed(folder/'features_labels.npz',**d);np.savez_compressed(folder/'local_v1_rates.npz',rates=np.asarray(patches,dtype='f4'),source_frames=np.arange(20,N),positions=np.array(SAMPLE_XY).reshape(32,9,2))
        dump(folder/'recording_metadata.json',dict(schema='v1-sparse-patch-rates-v1',layout='T_location_patch_filter',scale_index=0,units='Hz',source_frames=list(range(20,N)),timestamps_s=[p*DT for p in range(20,N)],input_sha256=digest,provenance=model.provenance()))
        dump(bundle/(s['name']+'_poses.json'),truth);conditions.append(dict(name=s['name'],split=s['split'],dat=path.name,sha256=digest,poses=s['name']+'_poses.json',seed=s['seed'],response_path=folder.relative_to(ROOT).as_posix()))
        append_registry(ROOT/'input/registry.csv',dict(path=path.relative_to(ROOT).as_posix(),width=W,height=H,frames=N,channels=1,sha256=digest,scope='reusable'))
        dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='running'));data[s['name']]=d
    for s in specs:
        if s['split']!='test':generate(s)
    def collect(split,representation):
        xx=[];yy=[];gg=[]
        for i,s in enumerate(specs):
            if s['split']!=split:continue
            d=data[s['name']];mask=d['visible'][4:];xx.append(designs(d['x'])[representation][mask]);yy.append(d['y'][4:][mask]);gg.extend([i]*int(mask.sum()))
        return np.asarray(np.concatenate(xx),dtype=float),np.concatenate(yy),np.asarray(gg)
    for representation in plan['representations']:
        x,y,g=collect('train',representation);dx,dy,dg=collect('dev',representation);blocks=5 if representation=='history_concat5' else 1
        for family in plan['probes']:
            name=representation+'__'+family;print('FIT',name,x.shape,flush=True)
            model,chosen=fit_probe(x,y,dx,dy,dg,blocks,family);models[name]=model;selection[name]=chosen
            folder=out/'models'/name;folder.mkdir(parents=True,exist_ok=False)
            np.savez_compressed(folder/'weights.npz',mu=model['mu'],sd=model['sd'],z=model['z'],coef=model['coef'],ym=np.array(model['ym']))
            dump(folder/'config.json',dict(family=family,blocks=blocks,param=model['param'],representation=representation))
    dump(out/'model_selection.json',selection)
    model_hashes={p.relative_to(out).as_posix():sha(p) for p in (out/'models').rglob('*') if p.is_file()}
    dump(out/'models_frozen_before_test.json',model_hashes)
    # Repeat-current dimensionality control, exact at the standardized-kernel level.
    current,y,_=collect('train','single');sd=current.std(0);sd[sd<1e-8]=1;z=(current-current.mean(0))/sd;z=z[:20]
    repeated=np.tile(z,(1,5));difference=float(np.max(abs(repeated@repeated.T/5-z@z.T)));assert difference<1e-7
    dump(out/'repeat_current_control.json',dict(kernel_max_difference=difference,meaning='repeating current features5times adds dimension but no new information; normalized prediction equals single for both kernels'))
    for s in specs:
        if s['split']=='test':generate(s)
    results={name:[] for name in models};predictions=[]
    for s in specs:
        if s['split']!='test':continue
        d=data[s['name']];inputs=designs(d['x']);target=d['y'][4:];vis=d['visible'][4:];rich=d['rich9'][4:]
        pred={name:predict(model,inputs[name.split('__')[0]]) for name,model in models.items()}
        for name,prediction in pred.items():
            results[name].append(dict(sequence=s['name'],metrics_visible=metrics(prediction[vis],target[vis]),
                metrics_history_mixed=None if not np.any(vis&~rich) else metrics(prediction[vis&~rich],target[vis&~rich]),
                visible_frames=int(vis.sum()),unobservable_frames=int((~vis).sum())))
        for i,p in enumerate(range(24,N)):
            predictions.append(dict(sequence=s['name'],frame=p,gt=float(target[i]),target_visible=bool(vis[i]),v1_history9_rich=bool(rich[i]),analytic=None if not np.isfinite(d['analytic'][i+4]) else float(d['analytic'][i+4]),**{k:float(v[i]) for k,v in pred.items()}))
    summary={}
    for name in models:
        summary[name]={}
        for subset in ['visible','mixed_history','unobservable','all']:
            rr=[r for r in predictions if subset=='all' or (subset=='visible' and r['target_visible']) or (subset=='mixed_history' and r['target_visible'] and not r['v1_history9_rich']) or (subset=='unobservable' and not r['target_visible'])]
            summary[name][subset]=None if not rr else metrics(np.array([r[name] for r in rr]),np.array([r['gt'] for r in rr]))
        summary[name]['test_macro_mae']=float(np.mean([r['metrics_visible']['mae'] for r in results[name]]))
    dump(out/'test_results.json',summary);dump(out/'per_test_sequence.json',results);dump(out/'test_predictions.json',predictions)
    for path,h in model_hashes.items():assert sha(out/path)==h
    assert all(sha(ROOT/p)==h for p,h in freeze.items());dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='completed'))
    lines=['# 冻结V1的单帧与因果时间历史读出探针','',
       '训练12/开发6/测试12序列，纹理实例、事件时刻和轨迹随机种子分离；先冻结模型，再生成测试图像。',
       '全部模型预测同一p-5..p-3标签、相同端点24..95。历史输入为当前及过去4个V1响应；没有未来响应或GT对齐搜索。',
       '推理只接收V1率响应衍生特征，无帧号、场景标签、可见性标签或真实运动。训练仅在目标区间有视觉线索时使用标签，测试不可观测区间另报，未宣称自动有效性判断。','',
       '| 表示/探针 | 测试可见区间MAE | P95 | 最大误差 | 混合历史MAE | 测试序列宏MAE |','|---|---:|---:|---:|---:|---:|']
    for name,ss in summary.items():
        a=ss['visible'];b=ss['mixed_history'];lines.append(f"| {name} | {a['mae']:.4f} | {a['p95']:.4f} | {a['maximum']:.4f} | {None if b is None else b['mae']} | {ss['test_macro_mae']:.4f} |")
    lines+=['','过去5帧平均与单帧维度相同；拼接历史维度5倍，因此不将改善全归因为某种神经机制。重复当前帧5次的标准化核与单帧等价，不能仅靠复制维度改善。',
       'Ridge/RBF都是监督诊断，不是最终MSTd、GRU或STDP旋转模型。若未提升，不等于已证明V1缺失必要信息。',
       '这些测试仍是同类合成静态平面组件，有限纹理实例和已知水平平移先验；没有正式独立验收或完整真实场景泛化结论。',
       '不可观测目标的预测仍保存，但其数值误差不作为图像信息充分的证据。旧V1、MT、平移航向入口未变。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,sequences=30,train=12,dev=6,test=12,models_frozen_before_test=True,frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    for path,art in [(bundle,dict(id=sid,kind='stimulus_bundle',input_paths=[],input_sha256=sha(bundle/'manifest.json'))),(out,dict(id=rid,kind='validation',input_paths=[bundle.relative_to(ROOT).as_posix()],input_sha256=sha(bundle/'manifest.json')))]:
        art.update(schema='mstd-artifact-v1',status='completed',parent_run_ids=[parent],stimulus_ids=[sid],notes='Frozen V1 single/causal-history supervised information probes; new seeds and event schedules,models frozen before test; no frontend changes.')
        dump(path/'artifact.json',art)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=parent,stimulus_ids=sid,notes='Single/history response information probes; train/dev/test seeds and trajectories separated; no default changes.'))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
