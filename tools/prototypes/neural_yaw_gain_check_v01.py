"""Gain normalization and nonlinear readout diagnostics, with locked image controls."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import shutil
import struct
import sys
import time
from pathlib import Path
from datetime import datetime,timedelta,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'cache/time_acceptance_python_deps'),str(ROOT/'src'),str(ROOT/'tools/prototypes')]
import numpy as np
from neural_relative_yaw_probe_v01 import load,dump,sha,fit_path,metrics
from neural_yaw_texture_check_v01 import pool,append_registry,W,H,DT,FX,FAMILIES
from mstd.v1 import MotionEnergyV1
from mstd.v1_recording import RawWriter,iter_raw,iter_stimulus
from mstd.calibration import STIM_SIGNATURE,inspect_stimulus


def normalize(x):
    z=np.asarray(x).reshape(len(x),8,3,28)
    return (z/np.maximum(z.sum(-1,keepdims=True),1e-12)).reshape(len(x),-1)


def fit(x,y,kind,param):
    mean=x.mean(0);scale=x.std(0);scale[scale<1e-8]=1
    z=(x-mean)/scale;ym=y.mean()
    if kind=='linear':
        val,vec=np.linalg.eigh(z.T@z)
        coef=vec@((vec.T@(z.T@(y-ym)))/(np.maximum(val,0)+len(y)*param[0]))
        return dict(kind=kind,mean=mean,scale=scale,ym=ym,coef=coef,param=param)
    gamma,alpha=param
    k=np.exp(-gamma*distance(z,z))
    coef=np.linalg.solve(k+np.eye(len(y))*len(y)*alpha,y-ym)
    return dict(kind=kind,mean=mean,scale=scale,ym=ym,coef=coef,train=z,param=param)


def distance(a,b):
    return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T,0)/a.shape[1]


def predict(model,x):
    z=(x-model['mean'])/model['scale']
    design=z if model['kind']=='linear' else np.exp(-model['param'][0]*distance(z,model['train']))
    return design@model['coef']+model['ym']


def grouped(x,y,g,seen,kind):
    params=[(a,) for a in [.1,1.,10.]] if kind=='linear' else [(gamma,a) for gamma in [.1,1.,10.] for a in [.0001,.001,.01]]
    predictions=np.zeros(len(y));models={};choices={}
    for held in range(3):
        train=(g!=held)&seen;loss=[]
        for param in params:
            errors=[]
            for inner in range(3):
                if inner==held:continue
                a=train&(g!=inner);b=train&(g==inner)
                errors.extend(abs(predict(fit(x[a],y[a],kind,param),x[b])-y[b]))
            loss.append(float(np.mean(errors)))
        best=int(np.argmin(loss));model=fit(x[train],y[train],kind,params[best]);models[held]=model
        predictions[g==held]=predict(model,x[g==held]);choices[FAMILIES[held]]=dict(param=params[best],inner_mae=loss)
    return predictions,models,choices


def summarize(pred,y,records):
    return dict(all=metrics(pred,y),
                per_motion={motion:metrics(pred[np.array([r['motion']==motion for r in records])],y[np.array([r['motion']==motion for r in records])]) for motion in sorted({r['motion'] for r in records})},
                unseen_speed=metrics(pred[np.array([abs(float(r['rate'])) in (.5,2.) for r in records])],y[np.array([abs(float(r['rate'])) in (.5,2.) for r in records])]))


def main():
    start=time.perf_counter()
    parent=ROOT/'experiments/validation/20261201_105524__neural_yaw_texture_160x48_f002640__py_rate_cpu__r01'
    pp=load(parent/'plan.json');bundle=ROOT/'input/stimuli/selfmotion'/pp['stimulus_id'];manifest=load(bundle/'manifest.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid=f'{stamp}__neural_yaw_gain_readout_controls__py_rate_cpu__r01';out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    sid=f'neural_yaw_gain_controls__160x48__mixed__dt104ms__v01__t{stamp}';stimuli=ROOT/'input/stimuli/selfmotion'/sid;stimuli.mkdir(exist_ok=False)
    if shutil.disk_usage(ROOT).free<4_500_000_000:raise RuntimeError('Need space for new controls; never delete old experiments')
    plan=dict(id=rid,parent_run=parent.name,backend='numpy_cpu',source_sha256=sha(Path(__file__)),numpy_version=np.__version__,
              original_features_sha256=sha(parent/'features_and_scoring_labels.npz'),normalization='per cell and per V1 scale, divide 28 rates by their sum; floor 1e-12',
              methods=['raw_linear','fraction_linear','fraction_rbf'],
              split='same held complete texture family and unseen speeds as parent; grouped inner-family tuning',
              linear_alphas=[.1,1.,10.],rbf_gamma=[.1,1.,10.],rbf_alpha=[.0001,.001,.01],
              controls='after model freeze: contrast 0.5 on yaw -1/+1 and right translation, all6 textures, 40 frames; repeat image at p30 from yaw -2/+2, all6 textures,28 frames',
              input_controls=sid,target='mean yaw interval p-5 to p-3, .208sec; constant rates; all valid',
              limitations=['development data','single planar depth','not capacity matched','contrast changes only tested at 0.5','new controls not used for training or parameter choice'],
              v1_source_sha256=sha(ROOT/'src/mstd/v1.py'))
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    f=np.load(parent/'features_and_scoring_labels.npz');x=f['v1'];y=f['y'];g=f['family'];seen=f['seen_speed']
    with (parent/'predictions.csv').open() as stream:records=list(csv.DictReader(stream))
    raw=x.reshape(len(x),-1);fraction=normalize(x)
    assert np.allclose(normalize(x),normalize(x*7.3),atol=1e-10)
    all_models={};preds={};results={};saved={}
    for name,design,kind in [('raw_linear',raw,'linear'),('fraction_linear',fraction,'linear'),('fraction_rbf',fraction,'rbf')]:
        print('FIT',name,flush=True)
        pred,models,choices=grouped(design,y,g,seen,kind);preds[name]=pred;all_models[name]=models
        results[name]=dict(original=summarize(pred,y,records),choices=choices,
                           per_family={family:metrics(pred[g==i],y[g==i]) for i,family in enumerate(FAMILIES)})
        for held,model in models.items():
            for key,val in model.items():saved[name+'__'+str(held)+'__'+key]=np.array(val)
    np.savez(out/'frozen_readout_weights.npz',**saved)
    dump(out/'model_freeze.json',dict(sha256=sha(out/'frozen_readout_weights.npz'),controls_started=False))
    controls=[];cx=[];cy=[];cg=[];conditions=[]
    for c in manifest['conditions']:
        rate=c['rate'];motion='translation' if c['translation_m_s'] else ('static' if rate==0 else 'yaw')
        modes=[]
        if rate in (-1.,1.) or c['name'].endswith('translation_right'):modes.append('half_contrast')
        if rate in (-2.,2.):modes.append('matched_static')
        for mode in modes:
            name=c['name']+'__'+mode;print('CONTROL',name,flush=True)
            source=bundle/c['dat'];assert sha(source)==c['sha256']
            images=[im.copy() for _,im in iter_stimulus(source)]
            if mode=='matched_static':images=[images[30]]*28
            else:images=[np.rint(127.5+.5*(im.astype(float)-127.5)).clip(0,255).astype('uint8') for im in images]
            n=len(images);data=stimuli/(name+'.dat');folder=out/'responses'/name
            model=MotionEnergyV1(W,H,DT);writer=RawWriter(folder/'v1',W,H,DT,dict(model.provenance(),parent_stimulus_sha256=c['sha256'],input_path=data.relative_to(ROOT).as_posix()))
            truth=[]
            with data.open('xb') as stream:
                stream.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,W,H,n))
                for p,image in enumerate(images):
                    stream.write(image.tobytes());v1=model.step(image,p*DT);writer.append(v1)
                    target=0. if mode=='matched_static' else rate
                    truth.append(dict(frame=p,time_s=p*DT,yaw_rate_deg_s=target,
                                      yaw_deg=rate*30*DT if mode=='matched_static' else rate*p*DT,
                                      translation_m=c['translation_m_s']*p*DT if mode!='matched_static' else 0))
                    if p>=20:
                        cx.append(pool(v1));cy.append(target);cg.append(FAMILIES.index(c['family']))
                        controls.append(dict(sequence=name,parent_sequence=c['name'],frame=p,family=c['family'],
                                             mode=mode,motion='static' if mode=='matched_static' else motion,rate=target))
            writer.close();assert inspect_stimulus(data)['frames']==n
            digest=sha(data);meta=load(folder/'v1/metadata.json');meta['provenance']['input_sha256']=digest
            meta.update(sample_indices=list(range(n)),timestamps_s=[p*DT for p in range(n)]);dump(folder/'v1/metadata.json',meta)
            assert sum(1 for _ in iter_raw(folder/'v1'))==n
            dump(stimuli/(name+'_truth.json'),truth)
            conditions.append(dict(name=name,dat=data.name,sha256=digest,truth=name+'_truth.json',parent_stimulus=c['dat'],parent_sha256=c['sha256'],mode=mode,frames=n,
                                   response_path=folder.relative_to(ROOT).as_posix(),response_sha256=sha(folder/'v1/rates.f32')))
            append_registry(ROOT/'input/registry.csv',dict(path=data.relative_to(ROOT).as_posix(),width=W,height=H,frames=n,channels=1,sha256=digest,scope='reusable'))
    cx=np.asarray(cx);cy=np.asarray(cy);cg=np.asarray(cg);cpreds={}
    np.savez(out/'control_features_and_labels.npz',v1=cx,y=cy,family=cg)
    for name,models in all_models.items():
        design=cx.reshape(len(cx),-1) if name=='raw_linear' else normalize(cx);pred=np.zeros(len(cy))
        for held,model in models.items():pred[cg==held]=predict(model,design[cg==held])
        cpreds[name]=pred
        results[name]['controls']={mode:metrics(pred[np.array([r['mode']==mode for r in controls])],cy[np.array([r['mode']==mode for r in controls])]) for mode in ['half_contrast','matched_static']}
        results[name]['half_contrast_translation']=metrics(pred[np.array([r['mode']=='half_contrast' and r['motion']=='translation' for r in controls])],cy[np.array([r['mode']=='half_contrast' and r['motion']=='translation' for r in controls])])
    for filename,rr,ppreds in [('original_predictions.csv',records,preds),('control_predictions.csv',controls,cpreds)]:
        with (out/filename).open('w',newline='',encoding='utf-8') as stream:
            w=csv.DictWriter(stream,fieldnames=[*rr[0],*ppreds]);w.writeheader()
            for i,r in enumerate(rr):w.writerow(dict(r,**{k:float(v[i]) for k,v in ppreds.items()}))
    dump(out/'results.json',results)
    dump(stimuli/'manifest.json',dict(plan=plan,conditions=conditions,status='completed'))
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json');assert all(sha(ROOT/p)==h for p,h in freeze['files_sha256'].items())
    dump(out/'completion.json',dict(complete=True,control_sequences=len(conditions),control_frames=sum(c['frames'] for c in conditions),frozen_files_unchanged=True,
                                    normalization_gain_invariance=True,weights_unchanged_after_controls=sha(out/'frozen_readout_weights.npz')==load(out/'model_freeze.json')['sha256'],elapsed_s=time.perf_counter()-start))
    lines=['# V1纹理增益与非线性读出检查','',
           '复用66段受控序列，完整纹理家族留出，未见速度仍不训练。读出参数先冻结，再评分半对比度和匹配静态视角。',
           '归一化按每个空间格/尺度的28个通道总和进行；RBF核岭回归是监督诊断，不是神经旋转分支。','',
           '| 方法 | 原图MAE | 未见转速MAE | 原纯平移误报 | 半对比度MAE | 匹配静态误报 |',
           '|---|---:|---:|---:|---:|---:|']
    for name,r in results.items():
        a=r['original'];tr=a['per_motion']['translation'];st=r['controls']['matched_static']
        lines.append(f"| {name} | {a['all']['mae']:.4f} | {a['unseen_speed']['mae']:.4f} | {tr['false_rotation_frames']}/{tr['frames']} | {r['controls']['half_contrast']['mae']:.4f} | {st['false_rotation_frames']}/{st['frames']} |")
    lines+=['','单位度/秒。误报阈值0.3度/秒，所有帧评分，无拒绝、回退或测试集再校准。',
            '原图速度和半对比度测试的运动构成不同，不能直接比较两列均值归因于对比度；配对差异见预测CSV。',
            'matched_static重复原±2度/秒序列第30帧，但真实运动为0；测试仅检查这些视角能否骗过读出器。',
            '原图同一初始朝向的潜在混淆没有全面排除；还需随机初始视角、多深度、混合运动和真实场景。',
            '归一化与非线性读出容量不同；不能把所有差异归因为生物机制或证明V1信息充分。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for path,artifact in [(stimuli,dict(id=sid,kind='stimulus_bundle',parent_run_ids=[parent.name],input_paths=[bundle.relative_to(ROOT).as_posix()],input_sha256=sha(bundle/'manifest.json'))),
                          (out,dict(id=rid,kind='validation',parent_run_ids=[parent.name],input_paths=[stimuli.relative_to(ROOT).as_posix()],input_sha256=sha(stimuli/'manifest.json')))]:
        artifact.update(schema='mstd-artifact-v1',status='completed',stimulus_ids=[sid],notes='Development gain/readout diagnostics; held-out controls not used for tuning; frozen V1 unchanged.')
        dump(path/'artifact.json',artifact)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=parent.name,stimulus_ids=sid,notes='V1 gain normalization and RBF development probes; locked half-contrast/static controls; no integration.'))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
