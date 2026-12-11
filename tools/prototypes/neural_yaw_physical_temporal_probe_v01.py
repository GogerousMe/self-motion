"""Compact physical residual probes with fresh trajectories after parameter freeze."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
import shutil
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
from neural_yaw_temporal_information_probe_v01 import response_features,fit_probe,predict,DT,N
from neural_yaw_reliability_filter_audit_v01 import SAMPLE_XY
from mstd.v1 import MotionEnergyV1
from mstd.constraint_direction_readout import RateConstraints
from mstd.calibration import STIM_SIGNATURE,inspect_stimulus


def compact(x,analytic):
    physical=x[:,896:].reshape(len(x),32,16)
    # Only local velocity/constraint quality and temporal energy, no rate fingerprints/activity.
    local=physical[:,:,[6,7,8,9]].reshape(len(x),-1)
    temporal=physical[:,:,10:14].mean(1)
    baseline=np.nan_to_num(analytic,nan=0.)[:,None];available=np.isfinite(analytic).astype(float)[:,None]
    result=np.concatenate([local,temporal,baseline,available],axis=1)
    assert result.shape==(len(x),134) and np.isfinite(result).all()
    return result


def inputs(x,analytic):
    c=compact(x,analytic)
    history=np.concatenate([c[4-i:len(c)-i] for i in range(5)],axis=1)
    scalar=c[:,-2:]
    return dict(physical_current=c[4:],physical_history5=history,
                rate_history5=np.concatenate([scalar[4-i:len(c)-i] for i in range(5)],axis=1))


def fresh_specs():
    rng=np.random.default_rng(61073);specs=[]
    for fi,family in enumerate(FAMILIES):
        for li,layout in enumerate(['plane6','near_stripes']):
            for instance in range(2):
                seed=61000+100*fi+10*li+instance;speed=[.25,.5,2.][(fi+li+instance)%3];other=[.25,.5,2.][(fi+li+instance+2)%3]
                sign=int(rng.choice([-1,1]));rates=np.zeros(N-1);cursor=int(rng.integers(17,26));events=[]
                for value in [sign*speed,0.,-sign*speed,sign*other,0.]:
                    events.append(dict(frame=cursor,rate=float(value)));end=min(N-1,cursor+int(rng.integers(7,15)));rates[cursor:end]=value;cursor=end
                initial=float(rng.uniform(-6,6));angles=np.r_[initial,initial+np.cumsum(rates)*DT]
                loss=(fi+li+instance)%2==0;start=int(rng.integers(31,53));duration=int(rng.integers(7,15))
                specs.append(dict(name=f'fresh_{family}_{layout}_i{instance}_seed{seed}',seed=seed,family=family,layout=layout,
                    angles_deg=angles.tolist(),rate_intervals=rates.tolist(),events=events,tx=0. if instance==0 else (.12 if fi%2==0 else -.12),
                    loss_frames=[start,min(95,start+duration-1)] if loss else None))
    return specs


def main():
    started=time.perf_counter();cv2.setNumThreads(1)
    parent=ROOT/'experiments/validation/20261203_185249__neural_yaw_temporal_information_probe__numpy_cpu__r01'
    old_specs=load(parent/'split_manifest.json');specs=fresh_specs();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid=f'{stamp}__neural_yaw_physical_temporal_probe__numpy_cpu__r01';out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    sid=f'neural_yaw_physical_probe__160x48__f000096__dt104ms__v01__t{stamp}';bundle=ROOT/'input/stimuli/selfmotion'/sid;bundle.mkdir(exist_ok=False)
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'];assert all(sha(ROOT/p)==h for p,h in freeze.items())
    plan=dict(id=rid,parent_run=parent.name,source_sha256=sha(Path(__file__)),backend='numpy_cpu',numpy=np.__version__,
        train_dev='reuse parent12train/6dev only; parent12test not used to fit or select parameters',
        fresh_test='12 new seed61000..61211,event seed61073,all new trajectories; generated only after models freeze',
        target='same interval p-5..p-3,endpoints24..95; no future or GT delay adjustment',
        features='134 compact physical descriptors:32x(u,v,conditioning,logresidual),mean4 temporal energies,analytic yaw and response-valid flag',
        missing_history='past unavailable analytic values filled0 with explicit validity flag; current unavailable staysnull for every residual model',
        methods=['fixed_analytic','physical_current_residual','physical_history5_residual','rate_history5_residual','causal_median3'],
        training='linear ridge learns yaw minus analytic baseline; alpha .01,.1,1,10,100 selected on dev visible+analytic-valid sequence macro MAE',
        representation='remove896 rate-fraction texture descriptors and texture activity/phase channels; infer from response-derived physics only',
        scope='supervised diagnostic with geometric prior,not final MSTd/STDP; no test-based choice or shared frontend modification',
        observable_scoring='render visibility for train/scoring only,not inference; report all missing current analytic estimates',freeze=freeze)
    dump(out/'plan.json',plan);dump(out/'fresh_test_manifest.json',specs);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    def collect(split,rep):
        xx=[];yy=[];gg=[]
        for i,s in enumerate(old_specs):
            if s['split']!=split:continue
            d=np.load(parent/'sequences'/s['name']/'features_labels.npz');mask=d['visible'][4:]&np.isfinite(d['analytic'][4:])
            xx.append(inputs(d['x'],d['analytic'])[rep][mask]);yy.append((d['y'][4:]-d['analytic'][4:])[mask]);gg.extend([i]*int(mask.sum()))
        return np.asarray(np.concatenate(xx),dtype=float),np.concatenate(yy),np.asarray(gg)
    models={};selection={}
    for rep in ['physical_current','physical_history5','rate_history5']:
        x,y,g=collect('train',rep);dx,dy,dg=collect('dev',rep);blocks=5 if rep.endswith('history5') else 1
        print('FIT',rep,x.shape,flush=True);model,selected=fit_probe(x,y,dx,dy,dg,blocks,'ridge');models[rep]=model;selection[rep]=selected
        folder=out/'models'/rep;folder.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(folder/'weights.npz',mu=model['mu'],sd=model['sd'],z=model['z'],coef=model['coef'],ym=np.array(model['ym']))
        dump(folder/'config.json',dict(blocks=blocks,family='ridge',param=model['param']))
    dump(out/'model_selection.json',selection);frozen_models={p.relative_to(out).as_posix():sha(p) for p in (out/'models').rglob('*') if p.is_file()};dump(out/'models_frozen_before_test.json',frozen_models)
    yy,xx=np.indices((H,W));pixels=np.stack([xx,yy],-1);solver=RateConstraints();conditions=[];predictions=[];per_sequence=[]
    for j,s in enumerate(specs):
        print('FRESH',j+1,len(specs),s['name'],flush=True)
        atlas=texture(s['family'],s['seed']);atlas=cv2.copyMakeBorder(atlas,512,512,512,512,cv2.BORDER_REFLECT_101);far=np.roll(atlas,(137,79),(0,1));path=bundle/(s['name']+'.dat');model=MotionEnergyV1(W,H,DT)
        features=[];analytic=[];patches=[];labels=[];visible=[];rich9=[];poses=[]
        def textured(p):return s['loss_frames'] is None or not s['loss_frames'][0]<=p<=s['loss_frames'][1]
        with path.open('xb') as stream:
            stream.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,W,H,N))
            for p in range(N):
                world=world_points(s['layout'],s['angles_deg'][p],s['tx']*p*DT,pixels);mx=(world[...,0]*50+1024).astype('f4');my=(world[...,1]*50+1024).astype('f4')
                assert mx.min()>1 and mx.max()<2046 and my.min()>1 and my.max()<2046
                image=np.where(world[...,2]==8,cv2.remap(far,mx,my,cv2.INTER_LINEAR),cv2.remap(atlas,mx,my,cv2.INTER_LINEAR)).astype('uint8')
                if not textured(p):image[:]=127
                stream.write(image.tobytes());raw=model.step(image,p*DT)
                poses.append(dict(frame=p,time_s=p*DT,angle_deg=s['angles_deg'][p],position_x_m=s['tx']*p*DT,texture_available=textured(p)))
                if p<20:continue
                patch=np.stack([raw[0,:,y,x] for x,y in SAMPLE_XY]).reshape(32,9,28);feature,a=response_features(patch,solver)
                features.append(feature);analytic.append(np.nan if a is None else a);patches.append(patch);labels.append((s['angles_deg'][p-3]-s['angles_deg'][p-5])/(2*DT))
                visible.append(all(textured(q) for q in range(p-5,p-2)));rich9.append(all(textured(q) for q in range(p-8,p+1)))
        assert inspect_stimulus(path)['frames']==96;digest=sha(path);folder=out/'sequences'/s['name'];folder.mkdir(parents=True,exist_ok=False)
        x=np.asarray(features,dtype='f4');a=np.asarray(analytic);target=np.asarray(labels)[4:];vis=np.asarray(visible)[4:];rich=np.asarray(rich9)[4:];available=np.isfinite(a[4:]);valid=vis&available
        designs=inputs(x,a);pred=dict(fixed_analytic=a[4:].copy())
        for rep,regressor in models.items():pred[rep+'_residual']=a[4:]+predict(regressor,designs[rep])
        med=[]
        for i in range(4,len(a)):
            previous=a[i-2:i+1];good=previous[np.isfinite(previous)];med.append(float(np.median(good)) if np.isfinite(a[i]) and len(good) else np.nan)
        pred['causal_median3']=np.asarray(med)
        scored={}
        for name,value in pred.items():
            scored[name]=dict(visible_and_available=metrics(value[valid],target[valid]),
               mixed_history=None if not np.any(valid&~rich) else metrics(value[valid&~rich],target[valid&~rich]),visible_frames=int(vis.sum()),available_visible_frames=int(valid.sum()))
        per_sequence.append(dict(sequence=s['name'],family=s['family'],layout=s['layout'],tx=s['tx'],metrics=scored))
        for i,p in enumerate(range(24,N)):
            predictions.append(dict(sequence=s['name'],frame=p,gt=float(target[i]),visible=bool(vis[i]),history9_rich=bool(rich[i]),analytic_available=bool(available[i]),**{k:None if not np.isfinite(v[i]) else float(v[i]) for k,v in pred.items()}))
        np.savez_compressed(folder/'features_labels.npz',x=x,analytic=a,y=np.asarray(labels),visible=np.asarray(visible),rich9=np.asarray(rich9))
        np.savez_compressed(folder/'local_v1_rates.npz',rates=np.asarray(patches,dtype='f4'),source_frames=np.arange(20,N),positions=np.array(SAMPLE_XY).reshape(32,9,2))
        dump(folder/'recording_metadata.json',dict(schema='v1-sparse-patch-rates-v1',layout='T_location_patch_filter',scale_index=0,units='Hz',source_frames=list(range(20,N)),timestamps_s=[p*DT for p in range(20,N)],input_sha256=digest,provenance=model.provenance()))
        dump(bundle/(s['name']+'_poses.json'),poses);conditions.append(dict(name=s['name'],dat=path.name,sha256=digest,poses=s['name']+'_poses.json',seed=s['seed'],response_path=folder.relative_to(ROOT).as_posix()))
        append_registry(ROOT/'input/registry.csv',dict(path=path.relative_to(ROOT).as_posix(),width=W,height=H,frames=N,channels=1,sha256=digest,scope='reusable'))
        dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='running'));dump(out/'per_sequence_results.json',per_sequence)
    names=list(pred.keys());summary={}
    for name in names:
        summary[name]={}
        for subset in ['visible','mixed_history','unobservable','all']:
            rr=[r for r in predictions if r[name] is not None and (subset=='all' or (subset=='visible' and r['visible']) or (subset=='mixed_history' and r['visible'] and not r['history9_rich']) or (subset=='unobservable' and not r['visible']))]
            summary[name][subset]=None if not rr else metrics(np.array([r[name] for r in rr]),np.array([r['gt'] for r in rr]))
        summary[name]['macro_sequence_mae']=float(np.mean([r['metrics'][name]['visible_and_available']['mae'] for r in per_sequence]))
    dump(out/'test_results.json',summary);dump(out/'test_predictions.json',predictions);dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='completed'))
    assert all(sha(out/path)==h for path,h in frozen_models.items());assert all(sha(ROOT/p)==h for p,h in freeze.items())
    lines=['# 物理约束表示的时序残差探针','',
       '沿用12训练/6开发轨迹，只学习相对于固定解析估计的误差；旧测试轨迹未参与训练/选参。模型冻结后生成12条新种子、新事件时刻测试轨迹。',
       '输入去掉纹理率指纹，仅局部速度/条件/残差、时间能量、解析估计及其可用标志。当前不可观测不补0为估计；过去缺失输入有显式标志。',
       '固定解析方法和因果3帧中值为非学习对照。预测区间均p-5..p-3，历史只用当前及过去响应，不移动GT。','',
       '| 读出 | 可见且可用MAE°/s | P95 | 最大误差 | 混合历史MAE | 逐序列宏MAE |','|---|---:|---:|---:|---:|---:|']
    for name,ss in summary.items():
        a=ss['visible'];b=ss['mixed_history'];lines.append(f"| {name} | {a['mae']:.4f} | {a['p95']:.4f} | {a['maximum']:.4f} | {None if b is None else b['mae']} | {ss['macro_sequence_mae']:.4f} |")
    lines+=['','主表以目标可见且当前解析方法可用的共同端点评分；全部其他端点的可用状态及原始预测仍保存，不当作已实现有效性检测。',
       '残差探针使用监督标签及解析几何先验，不是最终神经分支。改善可作为V1响应可利用信息的证据，失败不能证明必要信息已丢失。',
       '全部测试仍限合成水平平移、静态平面组件和已见纹理类别的新实例，不是正式独立验收。共享V1、MT、平移航向入口未修改。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,new_sequences=12,reused_training_sequences=12,reused_dev_sequences=6,models_frozen_before_test=True,frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    for path,art in [(bundle,dict(id=sid,kind='stimulus_bundle',input_paths=[],input_sha256=sha(bundle/'manifest.json'))),(out,dict(id=rid,kind='validation',input_paths=[bundle.relative_to(ROOT).as_posix(),parent.relative_to(ROOT).as_posix()],input_sha256=sha(bundle/'manifest.json')))]:
        art.update(schema='mstd-artifact-v1',status='completed',parent_run_ids=[parent.name],stimulus_ids=[sid],notes='Compact response-derived physical residual/history probes,new test after freeze; no frontend changes or acceptance.')
        dump(path/'artifact.json',art)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=parent.name,stimulus_ids=sid,notes='Physical residual/history probes with new seeds and event schedules; no default change.'))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
