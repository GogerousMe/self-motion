"""Three complementary development checks; never modifies the frozen frontend."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import shutil
import struct
import sys
import time
from datetime import datetime,timedelta,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'cache/time_acceptance_python_deps'),str(ROOT/'src'),str(ROOT/'tools/prototypes')]
import numpy as np
import cv2
from neural_relative_yaw_probe_v01 import load,dump,sha,metrics
from neural_yaw_texture_check_v01 import W,H,DT,FX,FAMILIES,texture,maps,append_registry
from neural_yaw_gain_check_v01 import grouped
from neural_yaw_local_field_check_v01 import recover,fit_field,true_field,POSITIONS
from mstd.v1 import MotionEnergyV1,ArrayOps
from mstd.v1_recording import RawWriter,iter_raw
from mstd.calibration import STIM_SIGNATURE,inspect_stimulus
from mstd.learned_mt import LearnedDirectionMT,LearnedMTConfig
from mstd.constraint_direction_readout import RateConstraints

SAMPLES=[20,25,30,35]


def pool_channels(x):
    return np.stack([x[:,y:y+24,z:z+40].mean((1,2)) for y in (0,24) for z in (0,40,80,120)]).reshape(-1)


def field_scores(pred,true):
    e=pred-true;norm=np.linalg.norm(true,axis=-1)
    den=float(np.sum(true*true))
    return dict(vector_mae_px_frame=float(np.linalg.norm(e,axis=-1).mean()),
                vector_p95_px_frame=float(np.percentile(np.linalg.norm(e,axis=-1),95)),
                bias_u_px_frame=float(e[...,0].mean()),bias_v_px_frame=float(e[...,1].mean()),
                magnitude_gain=None if den<1e-20 else float(np.sum(pred*true)/den),
                max_true_speed_px_frame=float(norm.max()),max_estimated_speed_px_frame=float(np.linalg.norm(pred,axis=-1).max()))


def main():
    started=time.perf_counter();cv2.setNumThreads(1)
    parent=ROOT/'experiments/validation/20261201_105524__neural_yaw_texture_160x48_f002640__py_rate_cpu__r01'
    pp=load(parent/'plan.json');bundle=ROOT/'input/stimuli/selfmotion'/pp['stimulus_id'];manifest=load(bundle/'manifest.json')
    localparent=ROOT/'experiments/validation/20261201_110820__neural_yaw_local_field_check__numpy_cpu__r01'
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid=f'{stamp}__neural_yaw_three_checks__py_rate_cpu__r01';out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    sid=f'neural_yaw_scale_matched__160x48__f000040__dt104ms__v01__t{stamp}'
    stimuli=ROOT/'input/stimuli/selfmotion'/sid;stimuli.mkdir(exist_ok=False)
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    assert all(sha(ROOT/p)==h for p,h in freeze.items())
    if shutil.disk_usage(ROOT).free<1_500_000_000:raise RuntimeError('Need space for new sampled recordings; no old files will be removed')
    plan=dict(id=rid,source_sha256=sha(Path(__file__)),backend='numpy_cpu',numpy=np.__version__,parents=[parent.name,localparent.name],
              stage1='local fields over existing .25,.5,1,2deg/s plus new +/-4,8,16; per signed rate and texture EPE, bias, magnitude gain and yaw error; no calibration fit',
              stage2='matched mean horizontal flow at +/-1deg/s, translation adjusted analytically; preserved, global averaged/rebroadcast, fixed seed42 shuffled positions',
              stage3='frozen MT, raw V1, frozen 32 V1 constraint features; identical endpoints20,30,39 and complete texture-family/speed split from parent; nested ridge alpha .1,1,10',
              samples_new=SAMPLES,source_frames_processed=list(range(40)),raw_recording='selected endpoints only, uniformly sampled .52sec; original frame indices/timestamps retained; not a complete history replay',
              unseen_speed_mask='for representation probes: .5 and2 excluded from training; local analytic method has no training',
              extended_initial_angle='-rate*DT*19.5 to keep sweep symmetric around world plane normal; not random',
              extended_texture='original1024 atlas reflect padded512 each side to2048, center1024; no wrap or invalid rays',
              matched_criterion='equal signed mean u to numerical precision; RMS vector strength reported separately, not claimed equal',
              scope='development synthetic single plane; analytical geometry prior; no natural or mixed-motion validation',freeze=freeze,
              source_manifest_sha256=sha(bundle/'manifest.json'))
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    # 3. Same images, endpoints, splits and ridge method for all three representations.
    cfg=load(ROOT/'configs/model_constraint_residual_reliable_v01.json')['mt_direction_readout']
    head=LearnedDirectionMT(ArrayOps(),W,H,104,LearnedMTConfig(**cfg))
    features={k:[] for k in ['mt','v1','v1_constraints']};labels=[];groups=[];seen=[];records=[]
    for c in manifest['conditions']:
        print('REPRESENTATION',c['name'],flush=True)
        folder=ROOT/c['response_path']/'v1';assert sha(folder/'rates.f32')==c['response_sha256'];head.reset()
        for p,raw in enumerate(iter_raw(folder)):
            if p not in (20,30,39):continue
            mt=head.step(raw)
            features['mt'].append(pool_channels(mt['activity']))
            features['v1'].append(pool_channels(raw.reshape(84,H,W)))
            features['v1_constraints'].append(pool_channels(np.moveaxis(mt['direction_constraints'],-1,0)))
            labels.append(c['rate']);groups.append(FAMILIES.index(c['family']));seen.append(abs(c['rate']) in (0.,.25,1.))
            records.append(dict(sequence=c['name'],family=c['family'],frame=p,motion='translation' if c['translation_m_s'] else ('static' if c['rate']==0 else 'yaw'),rate=c['rate']))
    features={k:np.asarray(v,dtype='f8') for k,v in features.items()};y=np.asarray(labels);g=np.asarray(groups);seen=np.asarray(seen)
    comparison={};preds={};weights={}
    for name,x in features.items():
        prediction,models,choices=grouped(x,y,g,seen,'linear');preds[name]=prediction
        comparison[name]=dict(feature_dimension=x.shape[1],all=metrics(prediction,y),unseen=metrics(prediction[~seen],y[~seen]),
                              translation=metrics(prediction[np.array([r['motion']=='translation' for r in records])],y[np.array([r['motion']=='translation' for r in records])]),
                              per_family={f:metrics(prediction[g==i],y[g==i]) for i,f in enumerate(FAMILIES)},choices=choices)
        for held,model in models.items():
            for k,v in model.items():weights[name+'__'+str(held)+'__'+k]=np.array(v)
    np.savez(out/'representation_features.npz',**features,y=y,family=g,training_speed_mask=seen)
    np.savez(out/'representation_weights.npz',**weights);dump(out/'representation_comparison.json',comparison)
    with (out/'representation_predictions.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=[*records[0],*preds]);w.writeheader()
        for i,r in enumerate(records):w.writerow(dict(r,**{k:float(v[i]) for k,v in preds.items()}))
    dump(out/'split_manifest.json',dict(records=records,outer_group='family',training_speed_mask=seen.tolist(),no_independent_acceptance=True))
    # 1 & 2. Wider rates and explicitly motion-matched conditions, never used above.
    solver=RateConstraints();conditions=[];observations=[];estimated=[];actual=[];seq_index=[]
    permutation=np.random.default_rng(42).permutation(32)
    reference=true_field(1.,0.,30)
    matched_translation=-float(reference[:,0].mean())*6/(FX*DT)
    for fi,family in enumerate(FAMILIES):
        for instance in range(2):
            atlas=texture(family,7100+100*fi+instance)
            padded=cv2.copyMakeBorder(atlas,512,512,512,512,cv2.BORDER_REFLECT_101)
            specs=[dict(kind='extended',name='yaw_'+str(rate).replace('-','m'),rate=rate,tx=0.,initial=-rate*DT*19.5) for rate in [-16.,-8.,-4.,4.,8.,16.]]
            for sign in [-1.,1.]:
                specs.extend([dict(kind='matched',name='rotation_'+str(sign),rate=sign,tx=0.,initial=0.),
                              dict(kind='matched',name='translation_'+str(sign),rate=0.,tx=sign*matched_translation,initial=0.)])
            for spec in specs:
                name=f'{family}_i{instance}_'+spec['kind']+'_'+spec['name'].replace('-','m').replace('.','p')
                print('NEW',name,flush=True)
                path=stimuli/(name+'.dat');folder=out/'responses'/name;model=MotionEnergyV1(W,H,DT)
                writer=RawWriter(folder/'v1',W,H,DT*5,dict(model.provenance(),source_frame_ms=104,monitor_every_n_frames=5,recording_start_frame=20,input_path=path.relative_to(ROOT).as_posix()))
                truth_rows=[];raw_max=[]
                with path.open('xb') as stream:
                    stream.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,W,H,40))
                    for p in range(40):
                        angle=spec['initial']+spec['rate']*p*DT;mx,my=maps(angle,spec['tx']*p*DT);mx+=512;my+=512
                        assert mx.min()>1 and mx.max()<2046 and my.min()>1 and my.max()<2046
                        image=cv2.remap(padded,mx,my,cv2.INTER_LINEAR);stream.write(image.tobytes());raw=model.step(image,p*DT)
                        truth_rows.append(dict(frame=p,time_s=p*DT,yaw_deg=angle,position_x_m=spec['tx']*p*DT,yaw_rate_deg_s=spec['rate']))
                        if p not in SAMPLES:continue
                        writer.append(raw);field,q=recover(raw,solver);gt=true_field(spec['rate'],spec['tx'],p)
                        full,_=fit_field(field);average,_=fit_field(np.broadcast_to(field.mean(0),field.shape));shuffled,_=fit_field(field[permutation])
                        observations.append(dict(sequence=name,kind=spec['kind'],family=family,instance=instance,frame=p,
                                                 rate=spec['rate'],translation_m_s=spec['tx'],full=float(full[2]),global_average=float(average[2]),shuffled=float(shuffled[2]),
                                                 gt_mean_u=float(gt[:,0].mean()),gt_rms_vector=float(np.sqrt((gt*gt).sum(1).mean())),raw_max_hz=float(raw.max())))
                        estimated.append(field);actual.append(gt);seq_index.append(len(conditions));raw_max.append(float(raw.max()))
                writer.close();assert inspect_stimulus(path)['frames']==40
                meta=load(folder/'v1/metadata.json');meta.update(sample_indices=SAMPLES,timestamps_s=[p*DT for p in SAMPLES],monitor_every_n_frames=5)
                digest=sha(path);meta['provenance']['input_sha256']=digest;dump(folder/'v1/metadata.json',meta)
                assert sum(1 for _ in iter_raw(folder/'v1'))==4
                dump(stimuli/(name+'_truth.json'),truth_rows)
                condition=dict(name=name,kind=spec['kind'],dat=path.name,sha256=digest,rate=spec['rate'],translation_m_s=spec['tx'],initial_angle=spec['initial'],family=family,instance=instance,
                               truth=name+'_truth.json',response_path=folder.relative_to(ROOT).as_posix(),response_sha256=sha(folder/'v1/rates.f32'))
                conditions.append(condition);dump(stimuli/'manifest.json',dict(plan=plan,conditions=conditions,status='running'))
                append_registry(ROOT/'input/registry.csv',dict(path=path.relative_to(ROOT).as_posix(),width=W,height=H,frames=40,channels=1,sha256=digest,scope='reusable'))
    ef=np.asarray(estimated);tf=np.asarray(actual)
    np.savez(out/'new_fields_and_scoring_truth.npz',estimated=ef,true=tf,sequence=np.array(seq_index),positions=POSITIONS)
    with (out/'new_per_frame.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(observations[0]));w.writeheader();w.writerows(observations)
    # Existing fields keep the lower rates; score all recorded rate signs, not just correlation.
    old=np.load(localparent/'fields_and_scoring_truth.npz')
    with (localparent/'per_frame.csv').open() as f:oldrows=list(csv.DictReader(f))
    scale_rows=[]
    for rate in [-16.,-8.,-4.,-2.,-1.,-.5,-.25,.25,.5,1.,2.,4.,8.,16.]:
        new=abs(rate)>2
        rr=observations if new else oldrows;fields=ef if new else old['estimated'];true=tf if new else old['scoring_true']
        mask=np.array([float(r['rate'] if new else r['gt_rate_deg_s'])==rate for r in rr]);stat=field_scores(fields[mask],true[mask])
        predicted=np.array([float(r['full'] if new else r['unweighted_rate_deg_s']) for r in rr])[mask]
        scale_rows.append(dict(rate=rate,**stat,yaw=metrics(predicted,np.full(mask.sum(),rate))))
    dump(out/'local_scale_and_bias.json',scale_rows)
    matched=np.array([r['kind']=='matched' for r in observations]);truth_rate=np.array([r['rate'] for r in observations]);matched_results={}
    for key in ['full','global_average','shuffled']:
        pred=np.array([r[key] for r in observations]);trans=matched&(truth_rate==0)
        matched_results[key]=dict(all=metrics(pred[matched],truth_rate[matched]),translation=metrics(pred[trans],truth_rate[trans]))
    strength=[]
    for family in FAMILIES:
        for instance in range(2):
            for sign in [-1.,1.]:
                rot=[r for r in observations if r['kind']=='matched' and r['family']==family and r['instance']==instance and r['rate']==sign]
                tr=[r for r in observations if r['kind']=='matched' and r['family']==family and r['instance']==instance and r['translation_m_s']*sign>0]
                strength.append(dict(family=family,instance=instance,sign=sign,mean_u_difference=max(abs(a['gt_mean_u']-b['gt_mean_u']) for a,b in zip(rot,tr)),rms_relative_difference=float(np.mean([abs(a['gt_rms_vector']-b['gt_rms_vector'])/a['gt_rms_vector'] for a,b in zip(rot,tr)]))))
    dump(out/'matched_spatial_results.json',dict(results=matched_results,strength_matching=strength,shuffle_seed=42,permutation=permutation.tolist()))
    dump(stimuli/'manifest.json',dict(plan=plan,conditions=conditions,status='completed'))
    assert all(sha(ROOT/p)==h for p,h in freeze.items())
    lines=['# 三项补充检查','',
           '所有结果为开发诊断，使用已知相机内参与解析物理先验。未改冻结V1/MT，不接入正常模型。','',
           '## 1 局部速度尺度、偏差与高转速压缩','',
           '低转速复用原场，高转速新增±4/8/16度每秒。高转速对称改变初始角以避免无效射线，纹理反射扩边，均须披露；这不是严格只改变速度的独立验收。',
           'gain为预测向量在真值方向上的总体增益，只作评分，不用于推理校准；误差单位像素/帧。',
           '| 转速°/s | 局部向量MAE | gain | u偏差 | 偏航MAE°/s |','|---|---:|---:|---:|---:|']
    for r in scale_rows:lines.append(f"| {r['rate']} | {r['vector_mae_px_frame']:.4f} | {r['magnitude_gain']:.3f} | {r['bias_u_px_frame']:.4f} | {r['yaw']['mae']:.4f} |")
    lines+=['','误差压缩不单独证明神经饱和：还可能来自采样、局部常流近似和固定时间滤波；原始响应峰值见逐帧文件。','',
            '## 2 运动强度相近的空间三方对照','',
            '匹配有符号平均水平位移；矢量RMS未强行匹配，其差异另存。全局平均将同一局部场求均值后广播，再执行完全相同空间拟合，因此失去非均匀模式的可辨信息。',
            '| 方法 | 偏航MAE°/s | 纯平移误报 |','|---|---:|---:|']
    for k,r in matched_results.items():lines.append(f"| {k} | {r['all']['mae']:.4f} | {r['translation']['false_rotation_frames']}/{r['translation']['frames']} |")
    lines+=['','## 3 同数据同划分三种表示','',
            '每段固定端点20/30/39，66段共198样本；恒速窗口不视为198独立试次。整类纹理留出，±0.5/±2不训练。相同嵌套岭回归、参数预算；特征维度不同，未做容量匹配。',
            'MT来自冻结LearnedDirectionMT；V1约束是该冻结头输出的32通道，非上一轮局部速度+解析分解。模型原校准分辨率/帧率不等于本轮配置，结果只能描述此次外推。',
            '| 表示 | 特征维度 | MAE°/s | 未见转速MAE | 纯平移误报 |','|---|---:|---:|---:|---:|']
    for k,r in comparison.items():lines.append(f"| {k} | {r['feature_dimension']} | {r['all']['mae']:.4f} | {r['unseen']['mae']:.4f} | {r['translation']['false_rotation_frames']}/{r['translation']['frames']} |")
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,new_sequences=len(conditions),new_processed_frames=len(conditions)*40,new_saved_raw_samples=len(conditions)*4,representation_samples=198,frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    for path,art in [(stimuli,dict(id=sid,kind='stimulus_bundle',input_paths=[bundle.relative_to(ROOT).as_posix()],input_sha256=sha(bundle/'manifest.json'))),(out,dict(id=rid,kind='validation',input_paths=[stimuli.relative_to(ROOT).as_posix(),bundle.relative_to(ROOT).as_posix()],input_sha256=sha(stimuli/'manifest.json')))]:
        art.update(schema='mstd-artifact-v1',status='completed',stimulus_ids=[sid,pp['stimulus_id']],parent_run_ids=plan['parents'],notes='Three development checks: local scale/bias, matched spatial ablations and common-split MT/V1/constraints. No formal acceptance or integration.')
        dump(path/'artifact.json',art)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=';'.join(plan['parents']),stimulus_ids=sid+';'+pp['stimulus_id'],notes='Local scale/bias, matched spatial ablations, same-split representations; frozen model unchanged.'))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
