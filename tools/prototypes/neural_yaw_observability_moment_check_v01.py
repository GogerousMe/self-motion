"""Offline 2x2 observability/temporal-moment experiment; shared V1 unchanged."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import shutil
import sys
import time
from datetime import datetime,timedelta,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'cache/time_acceptance_python_deps'),str(ROOT/'src'),str(ROOT/'tools/prototypes')]
import numpy as np
from neural_relative_yaw_probe_v01 import load,dump,sha,metrics
from neural_yaw_texture_check_v01 import W,H,append_registry
from neural_yaw_local_field_check_v01 import recover,POSITIONS
from neural_yaw_reliability_filter_audit_v01 import temporal_kernel,weighted_solve,quality_weights,SAMPLE_XY
from mstd.v1 import MotionEnergyV1,GAUSS,DIFF
from mstd.v1_recording import iter_stimulus,iter_raw,RawWriter
from mstd.constraint_direction_readout import RateConstraints
from mstd.v1_tensor_probe import EXPONENTS


def moment_reference_kernels():
    kernels={order:temporal_kernel(order,9) for order in range(4)}
    for order in [2,3]:
        k=kernels[order];t=np.arange(-4,5,dtype=float)
        a=np.stack([t**p for p in range(order+1)])
        target=np.zeros(order+1);target[order]=a[order]@k
        kernels[order]=k+a.T@np.linalg.solve(a@a.T,target-a@k)
    return kernels


def reference_rates(model,kernels):
    """Read same9 input frames; only effective temporal kernels2/3 differ.

    No patched model state, no changed source entry point, gains or spatial kernels.
    """
    op=model.ops;cfg=model.config;history=model.history
    spatial=op.correlate(op.correlate(history,GAUSS,-1),GAUSS,-2)
    temporal={}
    for order,k in kernels.items():
        value=op.zeros((model.height,model.width))
        for i,w in enumerate(k.astype('f4')):value+=spatial[i]*w
        temporal[order]=value
    base=op.zeros((28,model.height,model.width))
    for ox,oy,ot,multiple,coeff in model.terms:
        term=temporal[ot]
        if ox:term=op.correlate(term,DIFF[ox],-1)
        if oy:term=op.correlate(term,DIFF[oy],-2)
        base+=(term*multiple)[None]*coeff
    linear=base[None]*model.edge[:,None]
    scaled=op.float32(op.float64(linear)*cfg.linear_gain)
    rectified=op.float32(op.float64(scaled*scaled)*cfg.rect_gain)
    population=op.zeros((3,model.height,model.width))
    for i in range(28):population+=rectified[:,i]
    population=population/28
    population=op.correlate(op.correlate(population,model_norm(),-1),model_norm(),-2)*cfg.norm_strength
    population=op.float32(op.float64(population)*model.compensation)
    rates=op.float32(op.float64(rectified*cfg.complex_gain)/(op.float64(population[:,None])+cfg.c50**2))
    return rates,linear


def model_norm():
    from mstd.v1 import NORM
    return NORM


def protection(raw,solver):
    field,q=recover(raw,solver)
    sample=np.stack([raw[0,:,y,x] for x,y in SAMPLE_XY]);tensor,_=solver.recover(sample)
    tensor/=np.maximum(np.linalg.norm(tensor,axis=1,keepdims=True),1e-30)
    ids={e:i for i,e in enumerate(EXPONENTS)};orders=[(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
    a=np.stack([tensor[:,ids[(x+1,y,z)]] for x,y,z in orders],-1)
    b=np.stack([tensor[:,ids[(x,y+1,z)]] for x,y,z in orders],-1);w=np.array([1,2,1,2,2,1])
    energy=np.sum(w*(a*a+b*b),1).reshape(32,9).mean(1)
    activity=sample.sum(1).reshape(32,9).mean(1)
    mask=(energy>=1e-6)&(q['ratio']>=.01)&(activity>=1e-6)
    grid=mask.reshape(4,8)
    valid=mask.sum()>=12 and np.count_nonzero(grid.any(1))>=3 and np.count_nonzero(grid.any(0))>=4
    weights=quality_weights(q)*mask
    rate=weighted_solve(field,weights) if valid else None
    return dict(valid=bool(valid),reason='observable' if valid else 'insufficient_spatial_support',yaw_rate_deg_s=rate,
                supported_positions=int(mask.sum()),median_spatial_energy=float(np.median(energy)),
                median_conditioning=float(np.median(q['ratio'])),field=field,unprotected=weighted_solve(field,quality_weights(q)))


def score(records,method):
    valid=np.array([r[method+'__valid'] for r in records]);y=np.array([r['gt'] for r in records]);pred=np.array([r[method+'__rate'] if r[method+'__valid'] else np.nan for r in records])
    return dict(samples=len(records),valid_samples=int(valid.sum()),coverage=float(valid.mean()),invalid_samples=int((~valid).sum()),
                valid_metrics=None if not valid.any() else metrics(pred[valid],y[valid]),
                zero_samples=int((y==0).sum()),valid_zero_samples=int((valid&(y==0)).sum()),
                false_rotation_samples=int((valid&(y==0)&(abs(pred)>=.3)).sum()))


def main():
    started=time.perf_counter();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid=f'{stamp}__neural_yaw_observability_moment_reference__numpy_cpu__r01';out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    parent=ROOT/'experiments/validation/20261201_124337__neural_yaw_depth_time_limits__py_rate_cpu__r01'
    audit=ROOT/'experiments/validation/20261201_133620__neural_yaw_reliability_filter_audit__numpy_cpu__r01'
    parent_bundle=ROOT/load(parent/'artifact.json')['input_paths'][0];fixtures=ROOT/load(audit/'artifact.json')['input_paths'][1]
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'];assert all(sha(ROOT/p)==h for p,h in freeze.items())
    if shutil.disk_usage(ROOT).free<1_700_000_000:raise RuntimeError('Need sampled reference space; old outputs are retained')
    original={o:temporal_kernel(o,9) for o in range(4)};reference=moment_reference_kernels()
    plan=dict(id=rid,source_sha256=sha(Path(__file__)),parents=[parent.name,audit.name],backend='numpy_cpu',numpy=np.__version__,
              scope='offline temporal-kernel reference only; no registered candidate V1 model or default entry changes',
              intervention='least-L2 correction of effective temporal kernels2/3: lower moments zero, own leading moment preserved; kernels0/1 unchanged',
              same_support='same9 frames and p-4 center; same gains, spatial kernels, normalization and spatial readout',
              protection='normalized spatial-constraint energy>=1e-6, eigen_ratio>=.01, mean filter activity>=1e-6Hz; >=12 positions,>=3 rows,>=4 columns',
              thresholds='fixed exploratory thresholds, not calibrated acceptance; no GT-conditioned selection or speed clipping',
              design='old/reference x unguarded/guarded; full validity/coverage/missing retained; null not zero',
              evaluated='126 previously seen low-speed sequences rates0/+-1 plus10 analytic fixtures; development only',
              zero_rotation_angular_velocity='brightening and flat fixtures are unobservable, should not be forced to zero',
              parity='rerun frozen baseline raw samples must equal saved parent; unchanged-kernel offline implementation compared at linear stage',
              freeze=freeze,kernels_original={str(k):v.tolist() for k,v in original.items()},kernels_reference={str(k):v.tolist() for k,v in reference.items()})
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    methods=['old_unguarded','old_guarded','reference_unguarded','reference_guarded']
    cases=[]
    for c in load(parent_bundle/'manifest.json')['conditions']:
        if c['stage']=='depth':cases.append(dict(c,group='low',bundle=parent_bundle,samples=c['samples'],gt=c['rate'],label=c['motion']))
    for c in load(fixtures/'manifest.json')['conditions']:cases.append(dict(c,group='fixture',bundle=fixtures,samples=[20,25,30],gt=0.,label=c['name']))
    solver=RateConstraints();records=[];max_baseline_delta=0.;max_linear_parity=0.;fixture_records=[]
    for j,c in enumerate(cases):
        print('PAIR',j+1,len(cases),c['name'],flush=True)
        dat=c['bundle']/c['dat'];assert sha(dat)==c['sha256']
        model=MotionEnergyV1(W,H,.104);saved=list(iter_raw(ROOT/c['response_path']/'v1'))
        folder=out/'reference_samples'/c['name'];writer=RawWriter(folder/'v1',W,H,.52,
            dict(source='offline-temporal-moment-reference-v01',base_source=model.provenance(),kernels_reference=plan['kernels_reference'],source_frame_interval_s=.104,input_sha256=c['sha256']))
        for p,image in iter_stimulus(dat):
            selected=p in c['samples'];state=model.step(image,p*.104,return_stages=selected)
            if not selected:continue
            raw=state['rates'];slot=c['samples'].index(p);delta=float(np.max(abs(raw-saved[slot])));max_baseline_delta=max(max_baseline_delta,delta);assert delta<1e-6
            _,identity_linear=reference_rates(model,original)
            max_linear_parity=max(max_linear_parity,float(np.max(abs(identity_linear-state['linear']))))
            rr,_=reference_rates(model,reference);writer.append(rr)
            old=protection(raw,solver);new=protection(rr,solver)
            row=dict(sequence=c['name'],group=c['group'],label=c['label'],family=c.get('family','fixture'),layout=c.get('layout','fixture'),frame=p,gt=float(c['gt']))
            for prefix,result in [('old',old),('reference',new)]:
                row.update({prefix+'_unguarded__valid':True,prefix+'_unguarded__rate':result['unprotected'],prefix+'_guarded__valid':result['valid'],prefix+'_guarded__rate':result['yaw_rate_deg_s'],
                            prefix+'__reason':result['reason'],prefix+'__positions':result['supported_positions'],prefix+'__spatial_energy':result['median_spatial_energy']})
            records.append(row)
        writer.close();meta=load(folder/'v1/metadata.json');meta.update(sample_indices=c['samples'],timestamps_s=[p*.104 for p in c['samples']],monitor_every_n_frames=5);dump(folder/'v1/metadata.json',meta)
        assert sum(1 for _ in iter_raw(folder/'v1'))==len(c['samples'])
    assert max_linear_parity<2e-6
    with (out/'per_sample.json').open('w',encoding='utf-8') as f:
        import json
        json.dump(records,f,indent=2,allow_nan=False)
    summary={}
    for method in methods:
        low=[r for r in records if r['group']=='low'];summary[method]=dict(low=score(low,method),
          per_sequence={name:score([r for r in low if r['sequence']==name],method) for name in sorted({r['sequence'] for r in low})},
          fixtures={name:score([r for r in records if r['group']=='fixture' and r['label']==name],method) for name in sorted({r['label'] for r in records if r['group']=='fixture'})})
    dump(out/'results.json',summary)
    assert all(sha(ROOT/p)==h for p,h in freeze.items())
    dump(out/'parity.json',dict(baseline_vs_saved_max_abs=max_baseline_delta,unchanged_offline_linear_max_abs=max_linear_parity,
                              source_unchanged=True,reference_support_frames=9,center_delay_frames=4))
    lines=['# 可观测性保护与时间核单因素离线参考','',
           '2×2对照：原V1/时间矩参考 × 不保护/可观测性保护。原模型不修改，参考不注册为候选V1，不替换入口。',
           '参考只校正二/三阶时间核的低阶矩，保留各自原有主阶矩；9帧支持、中心、空间核、增益、归一化和读出不变。',
           '保留全部无效样本，无效角速度null，不补0。保护阈值为探索性固定值，尚未独立标定。','',
           '| 方法 | 有效率 | 有效MAE°/s | 有效P95 | 假旋转/全部零旋转 |','|---|---:|---:|---:|---:|']
    for method,result in summary.items():
        a=result['low'];m=a['valid_metrics'];lines.append(f"| {method} | {a['valid_samples']}/{a['samples']} | {None if m is None else m['mae']} | {None if m is None else m['p95']} | {a['false_rotation_samples']}/{a['zero_samples']} |")
    lines+=['','## 控制输入的保护与缺失','', '| 控制 | old有效/总数 | reference有效/总数 |','|---|---:|---:|']
    for case in summary['old_guarded']['fixtures']:
        a=summary['old_guarded']['fixtures'][case];b=summary['reference_guarded']['fixtures'][case]
        lines.append(f"| {case} | {a['valid_samples']}/{a['samples']} | {b['valid_samples']}/{b['samples']} |")
    lines+=['','匀速夹具的gt列用于零旋转而非像素速度评分，不能从该表推断匀速局部速度精度。',
            '静止无纹理/单方向斜坡不充分可观测，无效并非零运动证明；丰富纹理正常样本被拒绝的数量必须同时报告。',
            '仅有旧开发数据和恒速0/±1范围；没有完整0..2、动态恢复、自然场景或独立验收。',
            '只有离线参考显示低速旋转收益，才考虑建立独立候选前端；即使通过，也不自动修改平移通路。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,sequences=len(cases),scored_samples=len(records),frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    art=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=plan['parents'],stimulus_ids=[*load(parent/'artifact.json')['stimulus_ids'],*load(audit/'artifact.json')['stimulus_ids']],input_paths=[parent_bundle.relative_to(ROOT).as_posix(),fixtures.relative_to(ROOT).as_posix()],input_sha256=sha(parent_bundle/'manifest.json'),notes='Offline moment/observability2x2 development comparison; no shared model edits; invalid null and coverage retained.')
    dump(out/'artifact.json',art)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=';'.join(plan['parents']),stimulus_ids=';'.join(art['stimulus_ids']),notes=art['notes']))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
