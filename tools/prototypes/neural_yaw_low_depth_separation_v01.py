"""Low-speed depth-nuisance diagnostic; horizontal camera translation only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import shutil
import sys
import time
from pathlib import Path
from datetime import datetime,timedelta,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'cache/time_acceptance_python_deps'),str(ROOT/'src'),str(ROOT/'tools/prototypes')]
import numpy as np
from neural_relative_yaw_probe_v01 import load,dump,sha,metrics
from neural_yaw_local_field_check_v01 import POSITIONS
from neural_yaw_texture_check_v01 import W,H,FX,append_registry


def solve(flow,dt=.104,robust=False):
    """Infer yaw with per-location translation magnitude eliminated.

    x,y normalized optical coordinates; T_y=0, k=T_z/T_x.
    Remaining translation direction is (-1+k*x,k*y) times unknown magnitude.
    Its normal (k*y,1-k*x) eliminates that magnitude without using depth.
    Thus n dot flow + fx*dt*pi/180*y*(x+k)*yaw = 0.
    """
    flow=np.asarray(flow,dtype=float)
    if flow.shape!=(32,2) or not np.isfinite(flow).all():raise ValueError('finite32x2 flow required')
    if not np.isfinite(dt) or dt<=0:raise ValueError('positive cadence required')
    x=(POSITIONS[:,0]-(W-1)/2)/FX;y=(POSITIONS[:,1]-(H-1)/2)/FX
    c=FX*dt*np.pi/180
    def profile(angles):
        k=np.tan(np.deg2rad(angles))[:,None]
        nx=k*y;ny=1-k*x;norm=np.maximum(np.hypot(nx,ny),1e-12)
        b=(nx*flow[:,0]+ny*flow[:,1])/norm
        a=c*y*(x+k)/norm
        omega=-np.sum(a*b,axis=1)/np.maximum(np.sum(a*a,axis=1),1e-20)
        if robust:
            for _ in range(6):
                residual=b+a*omega[:,None];weights=np.minimum(1.,.02/np.maximum(abs(residual),1e-20))
                omega=-np.sum(weights*a*b,axis=1)/np.maximum(np.sum(weights*a*a,axis=1),1e-20)
        residual=b+a*omega[:,None]
        costs=np.mean(np.where(abs(residual)<=.02,.5*residual**2,.02*(abs(residual)-.01)),axis=1) if robust else np.mean(residual**2,axis=1)
        best=int(np.argmin(costs))
        return float(angles[best]),float(omega[best]),float(costs[best])
    angle,omega,cost=profile(np.linspace(-60,60,241))
    for half in [.5,.05]:
        angle,omega,cost=profile(np.linspace(max(-60,angle-half),min(60,angle+half),21))
    k=np.tan(np.deg2rad(angle));rot=np.stack([-c*(1+x*x),-c*x*y],axis=1)*omega
    remaining=flow-rot;direction=np.stack([-1+k*x,k*y],axis=1)
    nuisance=np.sum(remaining*direction,axis=1)/np.maximum(np.sum(direction*direction,axis=1),1e-20)
    reconstruction=rot+nuisance[:,None]*direction
    return dict(yaw_rate_deg_s=omega,translation_angle_deg=angle,cost=cost,
                reconstruction_rms_px_frame=float(np.sqrt(np.mean((flow-reconstruction)**2))),
                translation_rms_px_frame=float(np.sqrt(np.mean(remaining**2))),
                nuisance_sign_agreement=float(max(np.mean(nuisance>=0),np.mean(nuisance<=0))),
                search_at_boundary=abs(angle)>=59.999)


def main():
    started=time.perf_counter()
    parent=ROOT/'experiments/validation/20261201_124337__neural_yaw_depth_time_limits__py_rate_cpu__r01'
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');rid=f'{stamp}__neural_yaw_low_depth_separation__numpy_cpu__r01'
    out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'];assert all(sha(ROOT/p)==h for p,h in freeze.items())
    input_file=parent/'fields_and_scoring_truth.npz'
    plan=dict(id=rid,parent_run=parent.name,backend='numpy_cpu',source_sha256=sha(Path(__file__)),numpy=np.__version__,
              input_fields_sha256=sha(input_file),input_rows_sha256=sha(parent/'per_frame.csv'),
              development_goal='0..2deg/s: accurate speed and low translation false yaw; no high-speed accuracy work',
              input='existing frozen V1 local fields, intrinsics, cadence; no poses, scene labels or true depth at estimation',
              model='horizontal camera translation Ty=0; free per-position signed magnitude, common Tz/Tx and yaw',
              heading_search_deg=[-60,60],coarse_step_deg=.5,refine_half_widths=[.5,.05],refine_points=21,
              candidates=['least_squares','huber_fixed002'],huber_px_frame=.02,irls_steps=6,
              no_rejection=True,no_rate_clipping=True,no_supervised_training=True,scope='post-failure development replay,126sequences with rates0/+/-1 only; not full0..2 validation',
              quality='residual, boundary and sign agreement are uncalibrated diagnostics, not validity probabilities',
              limitations=['horizontal translation only, no vertical Ty','search range prior','pure rotation translation direction unobservable','possible geometric ambiguity','sampled frames cannot establish contiguous false-yaw duration'],freeze=freeze)
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    data=np.load(input_file)
    with (parent/'per_frame.csv').open() as f:original=list(csv.DictReader(f))
    results=[];predictions={k:[] for k in ['least_squares','huber_fixed002','oracle_least_squares','oracle_huber_fixed002','original_uniform']}
    for i,row in enumerate(original):
        if row['stage']!='depth':continue
        record=dict(sequence=row['sequence'],family=row['family'],layout=row['layout'],motion=row['motion'],frame=int(row['frame']),gt_rate=float(row['rate']))
        for name,robust in [('least_squares',False),('huber_fixed002',True)]:
            estimate=solve(data['estimated'][i],float(row['dt_s']),robust)
            # Score-only oracle; never passed into the estimate above.
            oracle=solve(data['true'][i],float(row['dt_s']),robust)
            for key,value in estimate.items():record[name+'__'+key]=value
            predictions[name].append(estimate['yaw_rate_deg_s']);predictions['oracle_'+name].append(oracle['yaw_rate_deg_s'])
        predictions['original_uniform'].append(float(row['estimated_rate']));results.append(record)
    y=np.array([r['gt_rate'] for r in results]);summary={}
    for method,pp in predictions.items():
        pp=np.asarray(pp);summary[method]=dict(all=metrics(pp,y),
             conditions={layout:{motion:metrics(pp[np.array([r['layout']==layout and r['motion']==motion for r in results])],y[np.array([r['layout']==layout and r['motion']==motion for r in results])])
                         for motion in sorted({r['motion'] for r in results})} for layout in ['plane6','near_left','near_stripes']},
             per_sequence={name:metrics(pp[np.array([r['sequence']==name for r in results])],y[np.array([r['sequence']==name for r in results])]) for name in sorted({r['sequence'] for r in results})})
        for i,record in enumerate(results):record[method+'__prediction']=float(pp[i])
    with (out/'per_frame.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    dump(out/'results.json',summary)
    assert all(sha(ROOT/p)==h for p,h in freeze.items())
    lines=['# 低速多深度：允许局部平移幅度不同的空间分解','',
           '复用上轮126段低速场景的504个采样端点，运动仅0/±1度每秒；新方法推理不使用深度或位姿。',
           '每个位置的平移幅度可不同，共享水平平移方向与偏航；这是解析诊断，Ty=0及方向搜索范围都是先验。',
           '不根据测试标签选阈值，不按低速范围裁剪速度，不拒绝困难样本；LS与固定Huber均完整评分。','',
           '| 方法 | MAE°/s | P95 | 最大误差 | 零旋转误报 |','|---|---:|---:|---:|---:|']
    for method,ss in summary.items():
        a=ss['all'];lines.append(f"| {method} | {a['mae']:.4f} | {a['p95']:.4f} | {a['maximum']:.4f} | {a['false_rotation_frames']}/{a['zero_frames']} |")
    lines+=['','## 逐条件结果','', '| 方法 | 布局 | 运动 | MAE | P95 | 误报 |','|---|---|---|---:|---:|---:|']
    for method in ['original_uniform','least_squares','huber_fixed002']:
        for layout,rr in summary[method]['conditions'].items():
            for motion,a in rr.items():lines.append(f"| {method} | {layout} | {motion} | {a['mae']:.4f} | {a['p95']:.4f} | {a['false_rotation_frames']}/{a['zero_frames']} |")
    lines+=['','每段仅4个间隔5帧的采样端点，不能据此声称连续误报时长或恢复已达标。',
            '残差与方向参数未校准为可信度；纯旋转时平移方向可不唯一，不把其数值当真实运动方向。',
            '仍须新纹理、完整0..2速度档、独立验证和动态测试；不能用此次开发回放宣布低速范围正式通过。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,samples=len(results),sequences=len(summary['least_squares']['per_sequence']),frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    parent_art=load(parent/'artifact.json');artifact=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=[parent.name],stimulus_ids=parent_art['stimulus_ids'],input_paths=[input_file.relative_to(ROOT).as_posix(),(parent/'per_frame.csv').relative_to(ROOT).as_posix()],input_sha256=sha(input_file),notes='Low-speed development replay: depth-nuisance horizontal-translation/yaw diagnostic, no GT depth at inference, no clipping/rejection or production integration.')
    dump(out/'artifact.json',artifact)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=parent.name,stimulus_ids=';'.join(parent_art['stimulus_ids']),notes=artifact['notes']))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
