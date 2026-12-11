"""Fresh-texture low-speed dynamic comparison with frozen inference settings."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import shutil
import sys
import struct
import time
from datetime import datetime,timedelta,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'cache/time_acceptance_python_deps'),str(ROOT/'src'),str(ROOT/'tools/prototypes')]
import numpy as np
import cv2
from neural_relative_yaw_probe_v01 import load,dump,sha,metrics
from neural_yaw_texture_check_v01 import W,H,FAMILIES,texture,append_registry
from neural_yaw_depth_time_check_v01 import world_points
from neural_yaw_observability_moment_check_v01 import moment_reference_kernels,reference_rates,protection,SAMPLE_XY
from mstd.v1 import MotionEnergyV1
from mstd.v1_recording import iter_stimulus
from mstd.constraint_direction_readout import RateConstraints
from mstd.calibration import STIM_SIGNATURE,inspect_stimulus

DT=.104
N=96
EVENTS=[dict(frame=20,name='start'),dict(frame=32,name='stop_with_texture_loss'),dict(frame=44,name='texture_resume_negative_start'),dict(frame=56,name='reverse'),dict(frame=68,name='stop')]


def trajectory(speed,initial):
    rates=np.zeros(N-1);rates[20:32]=speed;rates[44:56]=-speed;rates[56:68]=speed
    angles=np.r_[initial,initial+np.cumsum(rates)*DT]
    return rates,angles


def interval_gt(angles,p):
    return float((angles[p-3]-angles[p-5])/(2*DT))


def recovery(rows,start):
    # Fixed rule: first3 consecutive valid endpoints within0.2deg/s; never GT delay-search.
    for i in range(start,len(rows)-2):
        rr=rows[i:i+3]
        if all(r['valid'] and abs(r['rate']-r['gt'])<=.2 for r in rr):return i-start
    return None


def longest(flags):
    run=maximum=0
    for value in flags:
        run=run+1 if value else 0;maximum=max(maximum,run)
    return maximum


def score(rows):
    selected=rows[20:];valid=[r for r in selected if r['valid']]
    result=dict(frames=len(selected),valid=len(valid),coverage=len(valid)/len(selected),
                valid_metrics=None if not valid else metrics(np.array([r['rate'] for r in valid]),np.array([r['gt'] for r in valid])),
                rich_support_frames=sum(r['rich_support'] for r in selected),rich_support_invalid=sum(r['rich_support'] and not r['valid'] for r in selected),
                blank_full_support_frames=sum(r['blank_support'] for r in selected),blank_full_support_valid=sum(r['blank_support'] and r['valid'] for r in selected))
    false=[r['valid'] and r['zero_control'] and abs(r['rate'])>=.3 for r in selected]
    result.update(zero_control_frames=sum(r['zero_control'] for r in selected),false_rotation_frames=sum(false),longest_false_rotation_frames=longest(false),longest_false_rotation_duration_s=longest(false)*DT,
                  longest_invalid_frames=longest([not r['valid'] for r in selected]))
    result['events']=[]
    for event in EVENTS:
        start=event['frame']+4;rr=rows[start:start+8];vv=[r for r in rr if r['valid']]
        result['events'].append(dict(event=event['name'],source_event=event['frame'],endpoints=[start,start+7],valid=len(vv),
            mae=None if not vv else float(np.mean([abs(r['rate']-r['gt']) for r in vv])),
            recovery_delay_from_center_aligned_event_frames=recovery(rows,start)))
    # Nonoverlapping label intervals p-5..p-3 anchored at source frame15; gaps restart segments.
    cumulative=0.;max_prefix=0.;missing=segments=0;active=False
    for p in range(20,N,2):
        r=rows[p]
        if not r['valid']:missing+=1;cumulative=0.;active=False;continue
        if not active:segments+=1;active=True
        cumulative+=(r['rate']-r['gt'])*2*DT;max_prefix=max(max_prefix,abs(cumulative))
    result['nonoverlap']=dict(anchor_source_frame=15,last_source_frame=91,missing_blocks=missing,valid_segments=segments,max_valid_segment_prefix_error_deg=max_prefix,
                              cumulative_across_gaps=False)
    return result


def main():
    started=time.perf_counter();cv2.setNumThreads(1)
    parent=ROOT/'experiments/validation/20261201_134525__neural_yaw_observability_moment_reference__numpy_cpu__r01'
    frozen_settings=load(parent/'plan.json');kernels=moment_reference_kernels()
    assert all(np.allclose(kernels[k],frozen_settings['kernels_reference'][str(k)],atol=1e-15) for k in kernels)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');rid=f'{stamp}__neural_yaw_fresh_dynamic__numpy_cpu__r01'
    out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    sid=f'neural_yaw_fresh_dynamic__160x48__f000096__dt104ms__v01__t{stamp}';bundle=ROOT/'input/stimuli/selfmotion'/sid;bundle.mkdir(exist_ok=False)
    if shutil.disk_usage(ROOT).free<600_000_000:raise RuntimeError('Need space for fresh diagnostic inputs; no old results removed')
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'];assert all(sha(ROOT/p)==h for p,h in freeze.items())
    plan=dict(id=rid,parent_run=parent.name,source_sha256=sha(Path(__file__)),backend='numpy_cpu',numpy=np.__version__,
              settings_parent_sha256=sha(parent/'plan.json'),kernels={str(k):v.tolist() for k,v in kernels.items()},
              texture_seed_rule='15300+100*family; previously unused seed instances',initial_angle_seed=15021,initial_range=[-6,6],
              layouts=['plane6','near_stripes'],motions=['yaw_only','mixed_constant_lateral_plus012','translation_control'],
              speed_magnitudes=[.25,.5,2.],N=N,dt_s=DT,interval_trajectory='0[0:20],+speed[20:32],0[32:44],-speed[44:56],+speed[56:68],0[68:95]',
              texture_loss_frames=[32,43],events=EVENTS,event_score='endpoint event+4..event+11,8frames fixed',
              recovery='first3 consecutive valid endpoints with error<=.2; delay from event+4, not output latency',
              gt='actual synthesized angle p-5..p-3 over .208sec; no inferred delay adjustment',
              settings='same guard thresholds, local decoder, robust spatial integration and offline moment kernels as parent; no tuning on these inputs',
              rich_support='all source images p-8..p textured; invalid count is diagnostic, not a proof every such frame must be observable',
              recording='continuous sparse scale0 V1 local patch rates (T,32,9,28) for endpoints20..95, unitsHz, not full native SFYX recording',
              cumulative='nonoverlap intervals with endpoint20,22,..94; source15..91, restart at invalid gaps',
              scope='fresh development verification, not independent acceptance; procedural families reused with new seeds; horizontal translation only',freeze=freeze)
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    rng=np.random.default_rng(15021);specs=[]
    for fi,family in enumerate(FAMILIES):
        for layout in plan['layouts']:
            initial=float(rng.uniform(-6,6))
            for motion in ['yaw_only','mixed_constant_lateral_plus012']:
                for speed in [.25,.5,2.]:specs.append(dict(family=family,fi=fi,layout=layout,initial=initial,motion=motion,speed=speed,tx=0. if motion=='yaw_only' else .12))
            specs.append(dict(family=family,fi=fi,layout=layout,initial=initial,motion='translation_control',speed=0.,tx=.12))
    dump(out/'sequence_plan.json',specs);solver=RateConstraints();all_results=[];conditions=[]
    yy,xx=np.indices((H,W));pixels=np.stack([xx,yy],-1)
    for j,s in enumerate(specs):
        name=f"{s['family']}_{s['layout']}_{s['motion']}_s{s['speed']}".replace('.','p');print('SEQUENCE',j+1,len(specs),name,flush=True)
        interval_rates,angles=trajectory(s['speed'],s['initial']);atlas=texture(s['family'],15300+s['fi']*100)
        atlas=cv2.copyMakeBorder(atlas,512,512,512,512,cv2.BORDER_REFLECT_101);far=np.roll(atlas,(137,79),(0,1))
        model=MotionEnergyV1(W,H,DT);path=bundle/(name+'.dat');per_method={m:[] for m in ['old','reference']};patches={m:[] for m in per_method};truth=[]
        with path.open('xb') as stream:
            stream.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,W,H,N))
            for p in range(N):
                world=world_points(s['layout'],angles[p],s['tx']*p*DT,pixels);mx=(world[...,0]*50+1024).astype('f4');my=(world[...,1]*50+1024).astype('f4')
                assert mx.min()>1 and mx.max()<2046 and my.min()>1 and my.max()<2046
                image=np.where(world[...,2]==8,cv2.remap(far,mx,my,cv2.INTER_LINEAR),cv2.remap(atlas,mx,my,cv2.INTER_LINEAR)).astype('uint8')
                if 32<=p<=43:image[:]=127
                stream.write(image.tobytes());raw=model.step(image,p*DT)
                truth.append(dict(frame=p,time_s=p*DT,yaw_deg=float(angles[p]),position_x_m=s['tx']*p*DT,texture_available=not 32<=p<=43))
                if p<20:
                    for method in per_method:per_method[method].append(dict(frame=p,valid=False,reason='warmup_not_scored',rate=None,gt=None,rich_support=False,blank_support=False,zero_control=False))
                    continue
                ref,_=reference_rates(model,kernels)
                for method,rates in [('old',raw),('reference',ref)]:
                    result=protection(rates,solver);gt=interval_gt(angles,p)
                    support=range(p-8,p+1);blank=all(32<=q<=43 for q in support);rich=all(not 32<=q<=43 for q in support)
                    per_method[method].append(dict(frame=p,valid=result['valid'],reason=result['reason'],rate=result['yaw_rate_deg_s'],gt=gt,rich_support=rich,blank_support=blank,
                                                  zero_control=bool(np.all(interval_rates[p-5:p-3]==0)),positions=result['supported_positions']))
                    patches[method].append(np.stack([rates[0,:,y,x] for x,y in SAMPLE_XY]).reshape(32,9,28))
        assert inspect_stimulus(path)['frames']==N;digest=sha(path);folder=out/'sequences'/name;folder.mkdir(parents=True,exist_ok=False)
        for method in per_method:
            dump(folder/(method+'_intervals.json'),per_method[method]);array=np.asarray(patches[method],dtype='f4');assert array.shape==(76,32,9,28) and np.isfinite(array).all()
            np.savez_compressed(folder/(method+'_local_rates.npz'),rates=array,source_frames=np.arange(20,N),positions_xy=np.array(SAMPLE_XY).reshape(32,9,2))
        dump(folder/'recording_metadata.json',dict(schema='v1-sparse-patch-rates-v1',dtype='float32',layout='T_location_patch_filter',scale_index=0,units='Hz',
           source_geometry=[W,H],source_frame_indices=list(range(20,N)),timestamps_s=[p*DT for p in range(20,N)],input_sha256=digest,base_provenance=model.provenance(),reference_kernels=plan['kernels']))
        dump(bundle/(name+'_poses.json'),truth)
        result=dict(sequence=name,**s,old=score(per_method['old']),reference=score(per_method['reference']));all_results.append(result)
        conditions.append(dict(name=name,dat=path.name,sha256=digest,poses=name+'_poses.json',seed=15300+s['fi']*100,
                               initial=s['initial'],layout=s['layout'],motion=s['motion'],speed_magnitude=s['speed'],translation_m_s=s['tx'],response_path=folder.relative_to(ROOT).as_posix()))
        dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='running'));dump(out/'per_sequence_results.json',all_results)
        append_registry(ROOT/'input/registry.csv',dict(path=path.relative_to(ROOT).as_posix(),width=W,height=H,frames=N,channels=1,sha256=digest,scope='reusable'))
    aggregate={}
    for method in ['old','reference']:
        rows=[]
        for s in all_results:rows.extend(load(ROOT/conditions[[c['name'] for c in conditions].index(s['sequence'])]['response_path']/(method+'_intervals.json'))[20:])
        valid=[r for r in rows if r['valid']];aggregate[method]=dict(samples=len(rows),valid=len(valid),coverage=len(valid)/len(rows),
            valid_metrics=metrics(np.array([r['rate'] for r in valid]),np.array([r['gt'] for r in valid])),
            false_rotation_frames=sum(r['valid'] and r['zero_control'] and abs(r['rate'])>=.3 for r in rows),zero_control_frames=sum(r['zero_control'] for r in rows),
            rich_support_invalid=sum(r['rich_support'] and not r['valid'] for r in rows),rich_support_frames=sum(r['rich_support'] for r in rows),
            blank_support_valid=sum(r['blank_support'] and r['valid'] for r in rows),blank_support_frames=sum(r['blank_support'] for r in rows),
            worst_sequence_false_run=max(s[method]['longest_false_rotation_frames'] for s in all_results))
    dump(out/'aggregate.json',aggregate);dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='completed'))
    assert all(sha(ROOT/p)==h for p,h in freeze.items())
    lines=['# 新纹理低速启停/反向与保护恢复验证','',
       '42段连续96帧图像，新纹理种子，单平面/多深度，纯偏航/混合/纯平移；0.25/0.5/2度每秒均含左右。',
       '32..43帧固定全屏无纹理遮挡；这是显式压力条件，不应与正常停止窗口混为一谈。估计器不接收遮挡标签，评分才使用该标签。',
       '原V1与离线时间矩参考使用相同已冻结保护和读出，没有按本批结果调参。','',
       '| 方法 | 有效/总数 | 有效MAE | P95 | 零旋转误报 | 纹理完整但无效 | 纯空白仍有效 |','|---|---:|---:|---:|---:|---:|---:|']
    for k,r in aggregate.items():
        a=r['valid_metrics'];lines.append(f"| {k} | {r['valid']}/{r['samples']} | {a['mae']:.4f} | {a['p95']:.4f} | {r['false_rotation_frames']}/{r['zero_control_frames']} | {r['rich_support_invalid']}/{r['rich_support_frames']} | {r['blank_support_valid']}/{r['blank_support_frames']} |")
    lines+=['','全部无效保留null、原因和帧号。纹理完整但无效只作为误拒诊断，并非每处纹理必定可观测；覆盖率包括遮挡和过渡困难帧。',
       '逐序列固定事件窗、中心对齐恢复延迟、误报最长连续帧和时长、不重叠块缺口及有效段前缀累计误差见per_sequence_results.json。',
       '恢复起点固定为源事件帧+4，不是搜索GT对齐；不是实测计算延迟。累计遇到无效块重置局部参考，不能跨遮挡宣称完整角度累计。',
       '这是新种子的开发验证，程序纹理类别、运动先验和渲染器已见；不是正式独立验收，不代表完整0..2和真实场景已支持。',
       '仅保存连续局部scale0脉冲前率响应，非完整三尺度原生录制。原共享V1、MT、平移航向入口未改。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,sequences=42,processed_frames=42*N,scored_samples_per_method=42*76,frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    for path,art in [(bundle,dict(id=sid,kind='stimulus_bundle',input_paths=[],input_sha256=sha(bundle/'manifest.json'))),(out,dict(id=rid,kind='validation',input_paths=[bundle.relative_to(ROOT).as_posix()],input_sha256=sha(bundle/'manifest.json')))]:
        art.update(schema='mstd-artifact-v1',status='completed',parent_run_ids=[parent.name],stimulus_ids=[sid],notes='Fresh-seed dynamic development check; continuous sparse V1 rates; fixed old/reference inference settings; no default changes.')
        dump(path/'artifact.json',art)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=parent.name,stimulus_ids=sid,notes='Fresh texture .25/.5/2deg/s start-stop-reverse/blank recovery; unchanged thresholds; not independent acceptance.'))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
