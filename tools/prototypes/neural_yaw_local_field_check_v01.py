"""Frozen V1 local velocity and yaw-versus-uniform-field diagnostic."""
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
from neural_yaw_texture_check_v01 import FX,DT,W,H,FAMILIES,append_registry
from mstd.constraint_direction_readout import RateConstraints
from mstd.v1_tensor_probe import EXPONENTS
from mstd.v1_recording import iter_raw

POSITIONS=np.array([(x,y) for y in [10,19,28,37] for x in np.linspace(12,147,8).round().astype(int)])


def basis(positions=POSITIONS):
    x=(positions[:,0]-(W-1)/2)/FX;y=(positions[:,1]-(H-1)/2)/FX
    a=np.zeros((len(positions),2,3));a[:,0,0]=1;a[:,1,1]=1
    a[:,0,2]=-FX*(1+x*x)*DT*np.pi/180
    a[:,1,2]=-FX*x*y*DT*np.pi/180
    return a


def fit_field(flow,weights=None):
    a=basis().reshape(-1,3);b=flow.reshape(-1)
    w=np.ones(len(b)) if weights is None else np.repeat(np.clip(weights,.001,.5),2)
    coeff=np.linalg.lstsq(a*np.sqrt(w[:,None]),b*np.sqrt(w),rcond=None)[0]
    return coeff,float(np.sqrt(np.mean((a@coeff-b)**2)))


def recover(raw,solver):
    samples=np.stack([raw[0,:,y+dy,x+dx] for x,y in POSITIONS for dy in [-2,0,2] for dx in [-2,0,2]])
    t,phase=solver.recover(samples)
    t=t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-30)
    ids={e:i for i,e in enumerate(EXPONENTS)};orders=[(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
    a=np.stack([t[:,ids[(x+1,y,z)]] for x,y,z in orders],-1)
    b=np.stack([t[:,ids[(x,y+1,z)]] for x,y,z in orders],-1)
    d=-np.stack([t[:,ids[(x,y,z+1)]] for x,y,z in orders],-1);w=np.array([1,2,1,2,2,1])
    j=np.stack([(w*a*a).sum(-1),(w*a*b).sum(-1),(w*b*b).sum(-1),(w*a*d).sum(-1),(w*b*d).sum(-1),(w*d*d).sum(-1)],-1).reshape(32,9,6).mean(1)
    aa,ab,bb,ac,bc,cc=j.T;trace=aa+bb;ridge=1e-6*np.maximum(trace,1e-12)
    det=np.maximum((aa+ridge)*(bb+ridge)-ab*ab,1e-30)
    u=((bb+ridge)*ac-ab*bc)/det;v=((aa+ridge)*bc-ab*ac)/det
    ratio=(trace-np.sqrt(np.maximum((aa-bb)**2+4*ab*ab,0)))/2/np.maximum(trace,1e-30)
    residual=np.maximum(cc-2*u*ac-2*v*bc+u*u*aa+2*u*v*ab+v*v*bb,0)
    return np.stack([u,v],-1),dict(ratio=ratio,residual=residual,phase=phase.reshape(32,9).mean(1),fallback=solver.fallback_fraction)


def true_field(rate,translation,p):
    # Score-only: intersect the reference ray with world Z=6 and reproject at ±1 frame.
    x=(POSITIONS[:,0]-(W-1)/2)/FX;y=(POSITIONS[:,1]-(H-1)/2)/FX
    t=(p-4)*DT;angle=np.deg2rad(rate*t);rz=np.cos(angle)-np.sin(angle)*x
    worldx=translation*t+6*(np.cos(angle)*x+np.sin(angle))/rz;worldy=6*y/rz
    def project(time):
        a=np.deg2rad(rate*time);xx=worldx-translation*time
        xc=np.cos(a)*xx-np.sin(a)*6;zc=np.sin(a)*xx+np.cos(a)*6
        return np.stack([FX*xc/zc,FX*worldy/zc],-1)
    return (project(t+DT)-project(t-DT))/2


def main():
    start=time.perf_counter();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    parent=ROOT/'experiments/validation/20261201_105524__neural_yaw_texture_160x48_f002640__py_rate_cpu__r01'
    pp=load(parent/'plan.json');bundle=ROOT/'input/stimuli/selfmotion'/pp['stimulus_id'];manifest=load(bundle/'manifest.json')
    rid=f'{stamp}__neural_yaw_local_field_check__numpy_cpu__r01';out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    plan=dict(id=rid,parent_run=parent.name,backend='numpy_cpu',source_sha256=sha(Path(__file__)),numpy=np.__version__,
              input_manifest_sha256=sha(bundle/'manifest.json'),positions_xy=POSITIONS.tolist(),frames=list(range(20,40)),
              local_support='3x3 sample positions spaced2px; average sign-invariant normal equations, no raw-rate averaging',
              estimator='frozen RateConstraints.recover then local constant-flow least squares; pixels/frame uncalibrated',
              spatial_fit='uniform image translation x/y plus known calibrated yaw pattern; least squares, no depth/GT at inference',
              methods=['unweighted','conditioning_weighted'],weights='clip eigen_ratio to .001..0.5; no hard validity rejection',
              scoring='exact pinhole finite-step field at p-4 center; separate oracle fit; no learned speed calibration',
              limitations=['local constant-flow approximation','single plane, constant rates, synthetic textures','not arbitrary mixed motion','speed bias may originate in frozen temporal filters','no training, no formal acceptance'],
              freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'])
    assert all(sha(ROOT/p)==h for p,h in plan['freeze'].items())
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    solver=RateConstraints();rows=[];estimates=[];truth=[];qualities=[];oracle=[]
    for c in manifest['conditions']:
        folder=ROOT/c['response_path']/'v1';assert sha(folder/'rates.f32')==c['response_sha256']
        print('FIELD',c['name'],flush=True)
        for p,raw in enumerate(iter_raw(folder)):
            if p<20:continue
            field,q=recover(raw,solver);gt=true_field(c['rate'],c['translation_m_s'],p)
            plain,r=fit_field(field);weighted,wr=fit_field(field,q['ratio']);ideal,ir=fit_field(gt)
            assert np.isfinite(field).all() and np.isfinite(plain).all() and np.isfinite(weighted).all()
            rows.append(dict(sequence=c['name'],family=c['family'],instance=c['instance'],frame=p,
                             motion='translation' if c['translation_m_s'] else ('static' if c['rate']==0 else 'yaw'),
                             gt_rate_deg_s=c['rate'],unweighted_rate_deg_s=float(plain[2]),weighted_rate_deg_s=float(weighted[2]),
                             oracle_rate_deg_s=float(ideal[2]),local_vector_error_px_frame=float(np.linalg.norm(field-gt,axis=1).mean()),
                             local_u_error_px_frame=float(abs(field[:,0]-gt[:,0]).mean()),local_v_error_px_frame=float(abs(field[:,1]-gt[:,1]).mean()),
                             median_conditioning=float(np.median(q['ratio'])),conditioning_ge001=int((q['ratio']>=.01).sum()),
                             spatial_residual_px_frame=r,weighted_spatial_residual_px_frame=wr,oracle_residual_px_frame=ir,
                             tensor_recovery_mean_residual=float(q['phase'].mean()),fallback=q['fallback']))
            estimates.append(field);truth.append(gt);qualities.append(q['ratio']);oracle.append(ideal)
    np.savez(out/'fields_and_scoring_truth.npz',estimated=np.asarray(estimates),scoring_true=np.asarray(truth),conditioning=np.asarray(qualities),scoring_oracle=np.asarray(oracle),positions=POSITIONS)
    with (out/'per_frame.csv').open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    y=np.array([r['gt_rate_deg_s'] for r in rows]);results={}
    for name,key in [('unweighted','unweighted_rate_deg_s'),('weighted','weighted_rate_deg_s'),('oracle','oracle_rate_deg_s')]:
        pred=np.array([r[key] for r in rows]);results[name]=dict(all=metrics(pred,y),
             per_family={f:metrics(pred[np.array([r['family']==f for r in rows])],y[np.array([r['family']==f for r in rows])]) for f in FAMILIES},
             per_motion={m:metrics(pred[np.array([r['motion']==m for r in rows])],y[np.array([r['motion']==m for r in rows])]) for m in ['static','translation','yaw']},
             per_rate={str(rate):metrics(pred[y==rate],y[y==rate]) for rate in sorted(set(y))})
    field_stats={f:dict(mean_local_vector_error_px_frame=float(np.mean([r['local_vector_error_px_frame'] for r in rows if r['family']==f])),
                       median_conditioning=float(np.median([r['median_conditioning'] for r in rows if r['family']==f]))) for f in FAMILIES}
    dump(out/'results.json',dict(yaw=results,local_fields=field_stats))
    assert all(sha(ROOT/p)==h for p,h in plan['freeze'].items())
    lines=['# 冻结V1局部速度与空间运动分布检查','',
           '复用66段图像的完整V1录制，各20评分帧。每帧32个位置，每位置9个局部样本恢复时空约束。',
           '先恢复局部速度，再用均匀平移与偏航空间模式拟合。内参已知，但推理不接收运动标签、深度或真值。',
           'oracle只对真实像素运动场执行同一空间拟合，是评分诊断，不是可部署输出。','',
           '| 方法 | 偏航MAE °/s | P95 °/s | 纯平移误报 | 静止误报 |',
           '|---|---:|---:|---:|---:|']
    for k,r in results.items():
        a=r['all'];tr=r['per_motion']['translation'];st=r['per_motion']['static']
        lines.append(f"| {k} | {a['mae']:.4f} | {a['p95']:.4f} | {tr['false_rotation_frames']}/{tr['frames']} | {st['false_rotation_frames']}/{st['frames']} |")
    lines+=['','全部帧计分，不删除病态位置导致的困难帧；条件权重按预定公式，未用GT调阈值。',
            '局部速度仍是冻结算子下的诊断量，未经速度标定；偏差不能直接归因于神经信息已丢失。',
            '均匀平移基仅适用于当前控制的横向平移平面场景，不是通用深度/混合运动分解器。',
            '本轮未引入新的速度通道、未训练模型，也未替换几何观察器。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,frames=len(rows),source_sequences=66,frozen_files_unchanged=True,elapsed_s=time.perf_counter()-start))
    artifact=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=[parent.name],stimulus_ids=[pp['stimulus_id']],input_paths=[bundle.relative_to(ROOT).as_posix()],input_sha256=sha(bundle/'manifest.json'),notes='Frozen V1 local constant-flow and spatial yaw/uniform-field diagnostic; oracle scoring separate; no learned calibration or integration.')
    dump(out/'artifact.json',artifact)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=parent.name,stimulus_ids=pp['stimulus_id'],notes=artifact['notes']))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
