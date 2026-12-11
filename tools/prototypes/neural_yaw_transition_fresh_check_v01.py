"""New-seed/no-loss/shifted-loss verification of frozen transition guard settings."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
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
from neural_yaw_texture_check_v01 import W,H,texture,append_registry
from neural_yaw_fresh_dynamic_check_v01 import DT,N,trajectory,interval_gt,score
from neural_yaw_depth_time_check_v01 import world_points
from neural_yaw_observability_moment_check_v01 import protection,SAMPLE_XY
from neural_yaw_transition_guard_v01 import TransitionGuard,extract
from mstd.v1 import MotionEnergyV1
from mstd.constraint_direction_readout import RateConstraints
from mstd.calibration import STIM_SIGNATURE,inspect_stimulus


def main():
    started=time.perf_counter();cv2.setNumThreads(1)
    parent=ROOT/'experiments/validation/20261201_172805__neural_yaw_transition_guard__numpy_cpu__r01'
    settings=load(parent/'frozen_guard_settings.json')['old']
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');rid=f'{stamp}__neural_yaw_transition_fresh__numpy_cpu__r01'
    out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    sid=f'neural_yaw_transition_fresh__160x48__f000096__dt104ms__v01__t{stamp}';bundle=ROOT/'input/stimuli/selfmotion'/sid;bundle.mkdir(exist_ok=False)
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'];assert all(sha(ROOT/p)==h for p,h in freeze.items())
    plan=dict(id=rid,parent_run=parent.name,source_sha256=sha(Path(__file__)),backend='numpy_cpu',settings=settings,settings_sha256=sha(parent/'frozen_guard_settings.json'),
              families=['fine_noise','oriented_waves'],seeds=[25300,25500],initial_seed=2521,initial_range=[-6,6],layouts=['plane6','near_stripes'],speeds=[.5,2.],translation_m_s=.12,
              paired_controls='same pose/texture: no texture loss vs loss starting35, duration10 at.5deg/s or14 at2deg/s; old loss32..43 not reused',
              guards=['base','instant','hold8_clean2'],no_calibration_or_parameter_selection=True,estimator='frozen original V1 only; isolate response guard, no moment reference',
              target='angles p-5..p-3 over .208s',recording='sparse scale0 local patch rates, continuous endpoints20..95',
              scope='fresh development verification of previously chosen guard; not independent acceptance or candidate promotion',freeze=freeze)
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    yy,xx=np.indices((H,W));pixels=np.stack([xx,yy],-1);rng=np.random.default_rng(2521);solver=RateConstraints();conditions=[];summaries=[];all_rows=[]
    specs=[]
    for fi,family in enumerate(plan['families']):
        for layout in plan['layouts']:
            for speed in plan['speeds']:
                initial=float(rng.uniform(-6,6))
                for loss in [False,True]:specs.append(dict(fi=fi,family=family,layout=layout,speed=speed,initial=initial,loss=loss))
    dump(out/'sequence_plan.json',specs)
    for j,s in enumerate(specs):
        name=f"{s['family']}_{s['layout']}_s{s['speed']}_{'shifted_loss' if s['loss'] else 'no_loss'}".replace('.','p')
        print('SEQUENCE',j+1,len(specs),name,flush=True)
        interval_rates,angles=trajectory(s['speed'],s['initial']);start=35;end=start+(10 if s['speed']==.5 else 14)-1
        atlas=texture(s['family'],plan['seeds'][s['fi']]);atlas=cv2.copyMakeBorder(atlas,512,512,512,512,cv2.BORDER_REFLECT_101);far=np.roll(atlas,(137,79),(0,1))
        model=MotionEnergyV1(W,H,DT);guards=dict(instant=TransitionGuard(settings,0),hold8_clean2=TransitionGuard(settings,8))
        records={k:[] for k in ['base',*guards]};patches=[];prev_feature=None;prev_vector=None;truth=[];path=bundle/(name+'.dat')
        with path.open('xb') as stream:
            stream.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,W,H,N))
            for p in range(N):
                world=world_points(s['layout'],angles[p],.12*p*DT,pixels);mx=(world[...,0]*50+1024).astype('f4');my=(world[...,1]*50+1024).astype('f4')
                assert mx.min()>1 and mx.max()<2046 and my.min()>1 and my.max()<2046
                image=np.where(world[...,2]==8,cv2.remap(far,mx,my,cv2.INTER_LINEAR),cv2.remap(atlas,mx,my,cv2.INTER_LINEAR)).astype('uint8')
                blank=s['loss'] and start<=p<=end
                if blank:image[:]=127
                stream.write(image.tobytes());raw=model.step(image,p*DT)
                truth.append(dict(frame=p,time_s=p*DT,angle_deg=float(angles[p]),position_x_m=.12*p*DT,texture_available=not blank))
                if p<20:
                    for k in records:records[k].append(dict(frame=p,valid=False,reason='warmup',rate=None,gt=None,rich_support=False,blank_support=False,zero_control=False))
                    continue
                patch=np.stack([raw[0,:,y,x] for x,y in SAMPLE_XY]).reshape(32,9,28);patches.append(patch)
                feature,vector=extract(patch,solver)
                feature['activity_jump']=0. if prev_feature is None else float(abs(np.log((feature['activity']+1e-9)/(prev_feature['activity']+1e-9))))
                feature['pattern_change']=0. if prev_vector is None else float(np.clip(1-np.dot(vector,prev_vector),0,1))
                base=protection(raw,solver);support=range(p-8,p+1)
                rich=all(not(s['loss'] and start<=q<=end) for q in support);full_blank=all(s['loss'] and start<=q<=end for q in support)
                for k in records:
                    valid,reason=(base['valid'],base['reason']) if k=='base' else guards[k].update(feature,base['valid'])
                    row=dict(frame=p,valid=valid,reason=reason,rate=base['yaw_rate_deg_s'] if valid else None,gt=interval_gt(angles,p),rich_support=rich,blank_support=full_blank,
                             zero_control=bool(np.all(interval_rates[p-5:p-3]==0)))
                    records[k].append(row);all_rows.append(dict(row,guard=k,sequence=name,loss=s['loss'],speed=s['speed'],family=s['family'],layout=s['layout']))
                prev_feature=feature;prev_vector=vector
        assert inspect_stimulus(path)['frames']==N;digest=sha(path);folder=out/'sequences'/name;folder.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(folder/'local_v1_rates.npz',rates=np.asarray(patches,dtype='f4'),source_frames=np.arange(20,N),positions_xy=np.array(SAMPLE_XY).reshape(32,9,2))
        for k,rows in records.items():dump(folder/(k+'_intervals.json'),rows)
        dump(folder/'recording_metadata.json',dict(schema='v1-sparse-patch-rates-v1',layout='T_location_patch_filter',scale_index=0,units='Hz',source_frames=list(range(20,N)),timestamps_s=[p*DT for p in range(20,N)],input_sha256=digest,provenance=model.provenance()))
        # Texture-resume valid/accurate recovery, capped before next aligned angular event.
        restoration={}
        if s['loss']:
            begin=end+1+4;next_events=[event+4 for event in [20,32,44,56,68] if event+4>begin];stop=min(next_events) if next_events else N
            for k,rows in records.items():
                result={}
                for label,accuracy in [('valid',False),('accurate',True)]:
                    found=None
                    for p in range(begin,stop-2):
                        if all(r['valid'] and (not accuracy or abs(r['rate']-r['gt'])<=.2) for r in rows[p:p+3]):found=p-begin;break
                    result[label]=found
                restoration[k]=dict(begin=begin,end_exclusive=stop,**result)
        summaries.append(dict(sequence=name,**s,blank_frames=[start,end] if s['loss'] else None,metrics={k:score(rows) for k,rows in records.items()},restoration=restoration))
        dump(bundle/(name+'_poses.json'),truth);conditions.append(dict(name=name,dat=path.name,sha256=digest,poses=name+'_poses.json',seed=plan['seeds'][s['fi']],blank_frames=[start,end] if s['loss'] else None,response_path=folder.relative_to(ROOT).as_posix()))
        dump(out/'per_sequence_results.json',summaries);dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='running'))
        append_registry(ROOT/'input/registry.csv',dict(path=path.relative_to(ROOT).as_posix(),width=W,height=H,frames=N,channels=1,sha256=digest,scope='reusable'))
    aggregate={}
    for loss in [False,True]:
        aggregate['shifted_loss' if loss else 'no_loss']={}
        for k in ['base','instant','hold8_clean2']:
            rr=[r for r in all_rows if r['loss']==loss and r['guard']==k];vv=[r for r in rr if r['valid']]
            ss=[r['metrics'][k] for r in summaries if r['loss']==loss]
            aggregate['shifted_loss' if loss else 'no_loss'][k]=dict(samples=len(rr),valid=len(vv),coverage=len(vv)/len(rr),
                valid_metrics=None if not vv else metrics(np.array([r['rate'] for r in vv]),np.array([r['gt'] for r in vv])),
                rich_invalid=sum(r['rich_support'] and not r['valid'] for r in rr),rich_total=sum(r['rich_support'] for r in rr),
                false_rotation=sum(r['false_rotation_frames'] for r in ss),zero_control_frames=sum(r['zero_control_frames'] for r in ss),
                worst_false_run=max(r['longest_false_rotation_frames'] for r in ss))
    dump(out/'aggregate.json',aggregate);dump(out/'predictions.json',all_rows);dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='completed'))
    assert all(sha(ROOT/p)==h for p,h in freeze.items())
    lines=['# 过渡保护固定参数新数据验证','',
           '新纹理种子、随机初始角、0.5/2度每秒混合运动；8组配对场景：无遮挡与改在35帧开始的10/14帧遮挡。',
           '只测试旧V1，保护参数逐字复用父实验；不因本批结果选择瞬时或长等待版本。原始速度不裁剪，所有拒绝保留null。','',
           '| 场景 | 保护 | 有效/总数 | 有效MAE | P95 | 纹理完整无效 | 假旋转 |','|---|---|---:|---:|---:|---:|---:|']
    for scene,rr in aggregate.items():
        for guard,a in rr.items():
            q=a['valid_metrics'];lines.append(f"| {scene} | {guard} | {a['valid']}/{a['samples']} | {q['mae'] if q else None} | {q['p95'] if q else None} | {a['rich_invalid']}/{a['rich_total']} | {a['false_rotation']}/{a['zero_control_frames']} |")
    lines+=['','遮挡恢复逐序列限定下一角速度事件之前，完整记录是否及时恢复有效输出及准确输出；N=96且中心延迟4，不在GT上搜索最优对齐。',
            'score中原有32帧遮挡事件命名不适用于本批新遮挡时刻；本批遮挡恢复请使用restoration字段，角速度启停/反向窗口仍按原固定事件。',
            '仍是合成开发验证，不代表低速已通过，也不代表通用有效性检测。没有修改共享V1、平移航向或冻结协议。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,sequences=16,processed_frames=16*N,scored_samples_per_guard=16*76,frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    for path,art in [(bundle,dict(id=sid,kind='stimulus_bundle',input_paths=[],input_sha256=sha(bundle/'manifest.json'))),(out,dict(id=rid,kind='validation',input_paths=[bundle.relative_to(ROOT).as_posix()],input_sha256=sha(bundle/'manifest.json')))]:
        art.update(schema='mstd-artifact-v1',status='completed',parent_run_ids=[parent.name],stimulus_ids=[sid],notes='Fresh-seed matched no-loss/shifted-loss verification of fixed neural response guards; old V1 unchanged.')
        dump(path/'artifact.json',art)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=parent.name,stimulus_ids=sid,notes='Fresh fixed-guard paired no-loss/shifted-loss verification; no parameter changes or integration.'))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
