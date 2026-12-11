"""Controlled image-to-frozen-V1 cross-texture development experiment."""
import csv
import os
import shutil
import struct
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'cache/time_acceptance_python_deps'),str(ROOT/'src'),str(ROOT/'tools/prototypes')]
import numpy as np
import cv2
from neural_relative_yaw_probe_v01 import dump,load,sha,fit_path,metrics
from mstd.v1 import MotionEnergyV1
from mstd.v1_recording import RawWriter,iter_raw
from mstd.calibration import STIM_SIGNATURE,inspect_stimulus

W,H,N,DT=160,48,40,.104
FX=92.02946662902832
FAMILIES=['fine_noise','coarse_noise','oriented_waves']


def texture(family,seed):
    rng=np.random.default_rng(seed)
    if family!='oriented_waves':
        x=cv2.GaussianBlur(rng.normal(size=(1024,1024)).astype('f4'),(0,0),2 if family=='fine_noise' else 6)
    else:
        yy,xx=np.indices((1024,1024));x=np.zeros((1024,1024))
        for _ in range(8):
            angle=rng.uniform(0,2*np.pi);period=rng.uniform(16,48)
            x+=np.sin((xx*np.cos(angle)+yy*np.sin(angle))*2*np.pi/period+rng.uniform(0,2*np.pi))
    return np.clip(127.5+45*(x-x.mean())/x.std(),0,255).astype('uint8')


def maps(angle,tx):
    yy,xx=np.indices((H,W),dtype='f8');x=(xx-(W-1)/2)/FX;y=(yy-(H-1)/2)/FX
    a=np.deg2rad(angle);rz=np.cos(a)-np.sin(a)*x;rx=np.cos(a)*x+np.sin(a)
    # Static frontoparallel world plane Z=6m, optical X right/Y down/Z forward.
    assert np.min(rz)>0
    return ((6*rx/rz+tx)*50+512).astype('f4'),(6*y/rz*50+512).astype('f4')


def pool(raw):
    x=raw.reshape(84,H,W)
    return np.stack([x[:,y:y+24,z:z+40].mean((1,2)) for y in (0,24) for z in (0,40,80,120)])


def append_registry(path,row):
    with path.open(encoding='utf-8-sig',newline='') as f:keys=csv.DictReader(f).fieldnames
    with path.open('a',encoding='utf-8',newline='') as f:csv.DictWriter(f,fieldnames=keys).writerow(row)


def main():
    start=time.perf_counter();cv2.setNumThreads(1)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid=f'{stamp}__neural_yaw_texture_160x48_f002640__py_rate_cpu__r01'
    out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    sid=f'neural_yaw_texture__160x48__f000040__dt104ms__v01__t{stamp}'
    bundle=ROOT/'input/stimuli/selfmotion'/sid;bundle.mkdir(exist_ok=False)
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')
    assert all(sha(ROOT/p)==h for p,h in freeze['files_sha256'].items())
    required=66*N*84*H*W*4+3_000_000_000
    if shutil.disk_usage(ROOT).free<required:raise RuntimeError('Insufficient free space; old experiments will not be removed')
    specs=[dict(name='yaw_'+str(rate).replace('-','m').replace('.','p'),rate=rate,tx_speed=0.)
           for rate in [-2.,-1.,-.5,-.25,0.,.25,.5,1.,2.]]
    specs += [dict(name='translation_'+s,rate=0.,tx_speed=v) for s,v in [('left',-.15),('right',.15)]]
    plan=dict(schema='neural-yaw-texture-development-v1',id=rid,stimulus_id=sid,backend='numpy_cpu',
              numpy=np.__version__,opencv=cv2.__version__,source_sha256=sha(Path(__file__)),
              parent_run='20261201_104833__neural_relative_yaw_probe__numpy_cpu__r01',
              dimensions=[W,H],frames=N,frame_ms=104,intrinsics=dict(fx_px=FX,fy_px=FX,cx_px=79.5,cy_px=23.5),
              renderer='static plane Z=6m; pinhole ray intersection; texture 50pixels/m; bilinear sampling; no wrap within used view',
              axes='optical X right Y down Z forward; positive yaw camera right; translation X only',
              textures=FAMILIES,instances_per_family=2,seed_rule='7100+100*family+instance',
              cases=specs,training_rates=[-1.,-.25,0.,.25,1.],unseen_rates=[-2.,-.5,.5,2.],
              score_frames=list(range(20,40)),target='mean yaw p-5 to p-3, .208sec; constant camera yaw rate',
              split='outer held texture family including all its instances; alpha selected leave-one-remaining-family-out, using seen speeds only',
              alphas=[.1,1.,10.],readouts=['v1_spatial_2x4','v1_global_average'],
              scope='controlled development; different geometry from road160/320; readouts retrained, old road weights not transferred',
              limitations=['single plane/depth','constant rates','no mixed translation+rotation','no natural texture','two instances per family; no broad statistical claim'],
              frozen_files=freeze['files_sha256'],command='Python312/python.exe tools/prototypes/neural_yaw_texture_check_v01.py')
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py')
    print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    # Analytic renderer checks before any model or fitting.
    x0,y0=maps(0,0);xr,yr=maps(1,0);xt,yt=maps(0,.1)
    assert np.allclose(xt-x0,5,atol=1e-4) and np.array_equal(yt,y0)
    assert float((xr-x0)[H//2,W//2])>0
    assert np.max(abs(x0-(np.indices((H,W))[1]-(W-1)/2)/FX*300-512))<1e-4
    dump(out/'renderer_checks.json',dict(zero_pose_pinhole=True,lateral_translation_projection=True,right_yaw_projection_sign=True))
    feature=[];labels=[];groups=[];records=[];conditions=[];weights={}
    for fi,family in enumerate(FAMILIES):
        for instance in range(2):
            seed=7100+fi*100+instance;atlas=texture(family,seed)
            cv2.imwrite(str(bundle/f'{family}_i{instance}_atlas.png'),atlas)
            for spec in specs:
                name=f'{family}_i{instance}_{spec["name"]}'
                print('SEQUENCE',name,flush=True)
                data=bundle/(name+'.dat');folder=out/'responses'/name
                model=MotionEnergyV1(W,H,DT,backend='numpy',device='cpu')
                writer=RawWriter(folder/'v1',W,H,DT,dict(model.provenance(),input_path=data.relative_to(ROOT).as_posix()))
                truth=[]
                with data.open('xb') as stream:
                    stream.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,W,H,N))
                    for frame in range(N):
                        t=frame*DT;angle=spec['rate']*t;tx=spec['tx_speed']*t
                        mx,my=maps(angle,tx)
                        assert mx.min()>1 and mx.max()<1022 and my.min()>1 and my.max()<1022
                        image=cv2.remap(atlas,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                        stream.write(image.tobytes())
                        raw=model.step(image,t);writer.append(raw)
                        truth.append(dict(frame=frame,time_s=t,yaw_deg=angle,position_m=[tx,0.,0.],yaw_rate_deg_s=spec['rate']))
                        if frame>=20:
                            feature.append(pool(raw));labels.append(spec['rate']);groups.append(fi)
                            records.append(dict(sequence=name,family=family,instance=instance,frame=frame,rate=spec['rate'],
                                                motion='translation' if spec['tx_speed'] else ('static' if spec['rate']==0 else 'yaw'),
                                                speed_seen=abs(spec['rate']) in (0.,.25,1.)))
                writer.close();info=inspect_stimulus(data);assert info['frames']==N
                dat_hash=sha(data);meta=load(folder/'v1/metadata.json');meta['provenance']['input_sha256']=dat_hash
                meta['sample_indices']=list(range(N));meta['timestamps_s']=[i*DT for i in range(N)]
                dump(folder/'v1/metadata.json',meta)
                # Native loader checks every saved response frame, not just in-memory values.
                assert sum(1 for _ in iter_raw(folder/'v1'))==N
                dump(bundle/(name+'_truth.json'),truth)
                cond=dict(name=name,dat=data.name,sha256=dat_hash,truth=name+'_truth.json',seed=seed,family=family,instance=instance,
                          rate=spec['rate'],translation_m_s=spec['tx_speed'],width=W,height=H,frames=N,channels=1,
                          response_path=folder.relative_to(ROOT).as_posix(),response_sha256=sha(folder/'v1/rates.f32'))
                conditions.append(cond)
                dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='running'))
                append_registry(ROOT/'input/registry.csv',dict(path=data.relative_to(ROOT).as_posix(),width=W,height=H,frames=N,channels=1,sha256=dat_hash,scope='reusable'))
    x=np.asarray(feature,dtype='f8');y=np.asarray(labels);g=np.asarray(groups);seen=np.array([r['speed_seen'] for r in records])
    np.savez(out/'features_and_scoring_labels.npz',v1=x,y=y,family=g,seen_speed=seen)
    results={};predictions={}
    for name,design in [('v1_spatial',x.reshape(len(y),-1)),('v1_gap',x.mean(1))]:
        pred=np.zeros(len(y));choices={}
        for held in range(3):
            training=(g!=held)&seen;test=g==held;loss=np.zeros(3);count=0
            for inner in range(3):
                if inner==held:continue
                a=training&(g!=inner);b=training&(g==inner)
                prediction=fit_path(design[a],y[a],design[b],[.1,1.,10.])
                loss+=abs(prediction-y[b,None]).sum(0);count+=b.sum()
            alpha=[.1,1.,10.][int(loss.argmin())];choices[FAMILIES[held]]=dict(alpha=alpha,inner_mae=(loss/count).tolist())
            pred[test]=fit_path(design[training],y[training],design[test],[alpha])[:,0]
            mean=design[training].mean(0);scale=design[training].std(0);scale[scale<1e-8]=1
            z=(design[training]-mean)/scale;ym=y[training].mean();val,vec=np.linalg.eigh(z.T@z)
            coef=vec@((vec.T@(z.T@(y[training]-ym)))/(np.maximum(val,0)+training.sum()*alpha))
            assert np.max(abs((design[test]-mean)/scale@coef+ym-pred[test]))<1e-8
            prefix=name+'_'+str(held)+'_';weights.update({prefix+'mean':mean,prefix+'scale':scale,prefix+'coef':coef,prefix+'intercept':np.array(ym)})
        predictions[name]=pred
        results[name]=dict(all=metrics(pred,y),seen_speeds=metrics(pred[seen],y[seen]),unseen_speeds=metrics(pred[~seen],y[~seen]),alphas=choices,
                           per_family={f:metrics(pred[g==i],y[g==i]) for i,f in enumerate(FAMILIES)},
                           per_rate={str(rate):metrics(pred[y==rate],y[y==rate]) for rate in sorted(set(y))},
                           per_sequence={r['sequence']:metrics(pred[np.array([s['sequence']==r['sequence'] for s in records])],y[np.array([s['sequence']==r['sequence'] for s in records])]) for r in records[::20]})
    np.savez(out/'readout_weights.npz',**weights);dump(out/'results.json',results)
    with (out/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=[*records[0],*predictions]);w.writeheader()
        for i,r in enumerate(records):w.writerow(dict(r,**{k:float(v[i]) for k,v in predictions.items()}))
    dump(out/'split_manifest.json',dict(records=records,outer_group='family',training_speed_mask=seen.tolist(),independent_acceptance=False))
    dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='completed'))
    assert all(sha(ROOT/p)==h for p,h in freeze['files_sha256'].items())
    lines=['# 冻结V1：跨纹理、未见转速的受控检查','',
           '66段合成图像，每段40帧，160×48、104ms。静态平面6米深；三类纹理各两个独立实例；完整经过冻结V1。',
           '每轮整类纹理留出；±0.5和±2度/秒全部不训练。正则参数仅在另外两类纹理、已见速度中选择。',
           '这是新训练的合成图像读出，不是上轮道路权重的迁移测试；没有自然场景、混合运动或多深度验证。','',
           '| 方法 | 全部MAE °/s | 未见速度MAE °/s | P95 °/s | 左右正确率 | 零旋转误报 |',
           '|---|---:|---:|---:|---:|---:|']
    for name,r in results.items():
        a=r['all'];lines.append(f"| {name} | {a['mae']:.4f} | {r['unseen_speeds']['mae']:.4f} | {a['p95']:.4f} | {a['sign_accuracy']:.3f} | {a['false_rotation_frames']}/{a['zero_frames']} |")
    lines+=['','全部保留预测，无拒绝和几何回退。误报定义|估计率|≥0.3度/秒；符号统计只使用|GT|≥0.3度/秒。',
            '完整单序列、单纹理、单速度结果见results.json；不能用总体平均覆盖退步。',
            '空间平均与全局平均特征维度不同，尚非严格容量匹配的空间消融。此实验不测试新MT或STDP。',
            '全部2640帧原生V1录制均重新加载；保存输入、真值、相机参数、种子、权重及哈希。冻结99项源码/配置未改。',
            '下一步由跨纹理误差与纯平移误报决定；本实验不是正式独立验收，不能据此替换几何观察器。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    stimulus_artifact=dict(schema='mstd-artifact-v1',id=sid,kind='stimulus_bundle',status='completed',stimulus_ids=[sid],input_paths=[],input_sha256=sha(bundle/'manifest.json'),parent_run_ids=[],notes='Controlled pinhole images, procedural texture seeds and analytic poses; no external data.')
    dump(bundle/'artifact.json',stimulus_artifact)
    artifact=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',stimulus_ids=[sid],input_paths=[bundle.relative_to(ROOT).as_posix()],input_sha256=sha(bundle/'manifest.json'),parent_run_ids=[plan['parent_run']],notes='Frozen V1 cross-texture and held-speed ridge diagnostic; synthetic constant-motion plane only; no geometric observer replacement.')
    dump(out/'artifact.json',artifact);dump(out/'completion.json',dict(complete=True,sequences=len(conditions),frames=len(conditions)*N,frozen_files_unchanged=True,elapsed_s=time.perf_counter()-start))
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=plan['parent_run'],stimulus_ids=sid,notes=artifact['notes']))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
