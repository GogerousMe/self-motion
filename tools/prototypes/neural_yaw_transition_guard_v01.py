"""Causal response-only transition guards, calibrated on two texture families."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
import shutil
import time
from pathlib import Path
from datetime import datetime,timedelta,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'cache/time_acceptance_python_deps'),str(ROOT/'src'),str(ROOT/'tools/prototypes')]
import numpy as np
from neural_relative_yaw_probe_v01 import load,dump,sha
from neural_yaw_texture_check_v01 import append_registry
from neural_yaw_fresh_dynamic_check_v01 import score,EVENTS
from mstd.constraint_direction_readout import RateConstraints
from mstd.v1_tensor_probe import EXPONENTS


class TransitionGuard:
    def __init__(self,thresholds,hold=0):
        self.thresholds=thresholds;self.hold=hold;self.remaining=0;self.clean=2

    def update(self,feature,base_valid):
        anomaly=(feature['spatial_energy']<self.thresholds['min_energy'] or feature['activity_jump']>self.thresholds['activity_jump'] or feature['pattern_change']>self.thresholds['pattern_change'])
        if not base_valid or anomaly:
            self.remaining=self.hold;self.clean=0
            return False,('base_unobservable' if not base_valid else 'response_transition')
        if self.remaining:
            self.remaining-=1;self.clean=0;return False,'history_cooldown'
        if self.hold:
            self.clean+=1
            if self.clean<2:return False,'recovery_confirmation'
        return True,'accepted'


def extract(patches,solver):
    tensor,residual=solver.recover(patches.reshape(-1,28))
    tensor/=np.maximum(np.linalg.norm(tensor,axis=1,keepdims=True),1e-30)
    ids={e:i for i,e in enumerate(EXPONENTS)};orders=[(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
    a=np.stack([tensor[:,ids[(x+1,y,z)]] for x,y,z in orders],-1)
    b=np.stack([tensor[:,ids[(x,y+1,z)]] for x,y,z in orders],-1);w=np.array([1,2,1,2,2,1])
    energy=np.sum(w*(a*a+b*b),axis=1).reshape(32,9).mean(1)
    activity=float(np.median(patches.sum(2).mean(1)))
    vector=patches.mean(1).reshape(-1).astype(float);vector/=max(float(np.linalg.norm(vector)),1e-20)
    return dict(spatial_energy=float(np.median(energy)),activity=activity,reconstruction_residual=float(np.mean(residual))),vector


def transition_features(features,vectors):
    for i,f in enumerate(features):
        f['activity_jump']=0. if i==0 else float(abs(np.log((f['activity']+1e-9)/(features[i-1]['activity']+1e-9))))
        f['pattern_change']=0. if i==0 else float(np.clip(1-np.dot(vectors[i],vectors[i-1]),0,1))
    return features


def truncated_recovery(rows):
    result=[]
    for j,event in enumerate(EVENTS):
        start=event['frame']+4;end=EVENTS[j+1]['frame']+4 if j+1<len(EVENTS) else len(rows)
        times={}
        for label,require_accuracy in [('valid',False),('accurate',True)]:
            found=None
            for p in range(start,end-2):
                if all(r['valid'] and (not require_accuracy or abs(r['rate']-r['gt'])<=.2) for r in rows[p:p+3]):found=p-start;break
            times[label]=found
        result.append(dict(event=event['name'],start=start,end_exclusive=end,**times))
    return result


def main():
    started=time.perf_counter();parent=ROOT/'experiments/validation/20261201_135639__neural_yaw_fresh_dynamic__numpy_cpu__r01'
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');rid=f'{stamp}__neural_yaw_transition_guard__numpy_cpu__r01'
    out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'];assert all(sha(ROOT/p)==h for p,h in freeze.items())
    plan=dict(id=rid,parent_run=parent.name,source_sha256=sha(Path(__file__)),backend='numpy_cpu',numpy=np.__version__,
              calibration_families=['fine_noise','coarse_noise'],held_family='oriented_waves',
              threshold_fit='only consecutive fully textured calibration endpoints: energy lower0.5% capped at0.1; logactivity jump upper99.5% floored atlog2; pattern change upper99.5% floored at0.1',
              calibration_labels='texture availability used offline to define normal controls; no motion GT errors for threshold choice; no labels at inference',
              inputs='current/past sparse V1 scale0 rates only; no absolute frame index, GT, texture masks, scene labels or speed at inference',
              guards=['base','instant','hold8_clean2'],hold_rule='last anomaly or base invalid restarts8 endpoint cooldown, then2 clean confirmations; no angle clipping or zero fill',
              scope='post-failure development guard; held family not used for thresholds, but all families were previously seen under parent model; not independent acceptance',
              metrics='full coverage and invalids, valid errors, missed bad endpoints, rejected accurate endpoints, events before next event',freeze=freeze)
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    manifest=load(ROOT/load(parent/'artifact.json')['input_paths'][0]/'manifest.json');solver=RateConstraints();dataset={};thresholds={}
    sequence_info={r['sequence']:r for r in load(parent/'per_sequence_results.json')}
    for c in manifest['conditions']:
        print('FEATURES',c['name'],flush=True);folder=ROOT/c['response_path'];dataset[c['name']]={}
        for method in ['old','reference']:
            path=folder/(method+'_local_rates.npz');data=np.load(path);patches=data['rates'];rows=load(folder/(method+'_intervals.json'));fs=[];vectors=[]
            for patch in patches:
                feature,vector=extract(patch,solver);fs.append(feature);vectors.append(vector)
            transition_features(fs,vectors);dataset[c['name']][method]=dict(features=fs,rows=rows,family=sequence_info[c['name']]['family'],motion=c['motion'],source_hash=sha(path))
    # Fit before looking at the held family performance.
    for method in ['old','reference']:
        normal=[]
        for seq,ss in dataset.items():
            d=ss[method]
            if d['family'] not in plan['calibration_families']:continue
            for i,f in enumerate(d['features']):
                p=i+20
                if i and d['rows'][p]['rich_support'] and d['rows'][p-1]['rich_support']:normal.append(f)
        thresholds[method]=dict(min_energy=min(.1,float(np.quantile([f['spatial_energy'] for f in normal],.005))),
                               activity_jump=max(float(np.log(2)),float(np.quantile([f['activity_jump'] for f in normal],.995))),
                               pattern_change=max(.1,float(np.quantile([f['pattern_change'] for f in normal],.995))),normal_calibration_endpoints=len(normal))
    dump(out/'frozen_guard_settings.json',thresholds)
    summaries=[];recovery_records=[];predictions=[]
    for name,ss in dataset.items():
        for method,d in ss.items():
            guards={'instant':TransitionGuard(thresholds[method],0),'hold8_clean2':TransitionGuard(thresholds[method],8)}
            processed={k:[dict(r) for r in d['rows'][:20]] for k in ['base','instant','hold8_clean2']}
            for i,feature in enumerate(d['features']):
                p=i+20;base=d['rows'][p]
                for guard in processed:
                    valid,reason=(base['valid'],base['reason']) if guard=='base' else guards[guard].update(feature,base['valid'])
                    row=dict(base,valid=valid,rate=base['rate'] if valid else None,reason=reason)
                    processed[guard].append(row)
                    predictions.append(dict(sequence=name,method=method,guard=guard,frame=p,valid=valid,rate=row['rate'],gt=row['gt'],reason=reason,family=d['family'],rich_support=row['rich_support'],blank_support=row['blank_support'],base_valid=base['valid'],base_rate=base['rate']))
            for guard,rows in processed.items():
                scored=score(rows);base=d['rows'][20:];new=rows[20:]
                scored.update(rejected_previously_accurate=sum(b['valid'] and abs(b['rate']-b['gt'])<=.2 and not n['valid'] for b,n in zip(base,new)),
                              retained_bad=sum(n['valid'] and abs(n['rate']-n['gt'])>.5 for n in new),
                              base_bad=sum(b['valid'] and abs(b['rate']-b['gt'])>.5 for b in base))
                summaries.append(dict(sequence=name,method=method,guard=guard,family=d['family'],motion=d['motion'],partition='held' if d['family']==plan['held_family'] else 'calibration',metrics=scored))
                recovery_records.append(dict(sequence=name,method=method,guard=guard,family=d['family'],motion=d['motion'],events=truncated_recovery(rows)))
    aggregate={}
    from neural_relative_yaw_probe_v01 import metrics
    for method in ['old','reference']:
        aggregate[method]={}
        for guard in ['base','instant','hold8_clean2']:
            rr=[r for r in predictions if r['method']==method and r['guard']==guard and r['family']==plan['held_family']];vv=[r for r in rr if r['valid']]
            sr=[s['metrics'] for s in summaries if s['method']==method and s['guard']==guard and s['partition']=='held']
            aggregate[method][guard]=dict(samples=len(rr),valid=len(vv),coverage=len(vv)/len(rr),
                valid_metrics=None if not vv else metrics(np.array([r['rate'] for r in vv]),np.array([r['gt'] for r in vv])),
                rich_invalid=sum(r['rich_support'] and not r['valid'] for r in rr),rich_total=sum(r['rich_support'] for r in rr),
                retained_bad=sum(s['retained_bad'] for s in sr),base_bad=sum(s['base_bad'] for s in sr),
                rejected_previously_accurate=sum(s['rejected_previously_accurate'] for s in sr),
                longest_false=max(s['longest_false_rotation_frames'] for s in sr),
                false_rotation=sum(s['false_rotation_frames'] for s in sr),zero_controls=sum(s['zero_control_frames'] for s in sr))
    dump(out/'held_results.json',aggregate);dump(out/'per_sequence_results.json',summaries);dump(out/'censored_recovery.json',recovery_records)
    dump(out/'predictions.json',predictions);dump(out/'response_features.json',dataset)
    assert all(sha(ROOT/p)==h for p,h in freeze.items())
    lines=['# 神经响应过渡保护：开发与留出纹理回放','',
       '用fine/coarse两类的正常连续纹理响应拟合阈值；oriented_waves不参与参数选择。此前该类在旧模型评估中已见，因此不是新的独立验收集。',
       '只用当前/过去V1活动、恢复空间能量、活动跳变及响应模式变化；无帧号定时拒绝，无GT速度或遮挡标签输入。',
       '瞬时拒绝与8帧等待+2次干净确认均完整报告，不按留出成绩选择胜者。','',
       '| 前端 | 保护 | 有效/总数 | 有效MAE | P95 | 纹理完整误拒诊断 | 残留大误差端点 | 最长假旋转 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for method,gg in aggregate.items():
        for guard,a in gg.items():
            q=a['valid_metrics'];lines.append(f"| {method} | {guard} | {a['valid']}/{a['samples']} | {None if q is None else q['mae']} | {None if q is None else q['p95']} | {a['rich_invalid']}/{a['rich_total']} | {a['retained_bad']}/{a['base_bad']} | {a['longest_false']} |")
    lines+=['','大误差定义|估计−GT|>0.5度/秒，只用于评分。拒绝不会删除帧：rate为null、原因和覆盖率均保留。',
       '因拒绝而减少大误差不等于估准；须同时看误拒、恢复和缺口。所有拒绝阈值均未用留出纹理GT调参。',
       '逐事件恢复限定下一事件之前；有效输出恢复和误差≤0.2的准确恢复分别报告，不能混称。',
       '没有修改V1、空间读出或平移航向入口；没有建立通用有效性概率。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,source_sequences=42,held_sequences=14,frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    art=load(parent/'artifact.json');artifact=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=[parent.name],stimulus_ids=art['stimulus_ids'],input_paths=art['input_paths'],input_sha256=art['input_sha256'],notes='Causal V1 response transition guard development; two families calibrate,third replay held; rejection/coverage/recovery retained, no frontend changes.')
    dump(out/'artifact.json',artifact)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=parent.name,stimulus_ids=';'.join(art['stimulus_ids']),notes=artifact['notes']))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
