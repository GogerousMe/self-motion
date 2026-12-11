"""Development limits of frozen V1 spatial yaw diagnosis: depth, mixture and cadence."""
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
from neural_yaw_texture_check_v01 import W,H,DT,FX,FAMILIES,texture,append_registry
from neural_yaw_local_field_check_v01 import recover,fit_field,POSITIONS
from neural_yaw_three_checks_v01 import field_scores
from mstd.v1 import MotionEnergyV1
from mstd.v1_recording import RawWriter,iter_raw
from mstd.calibration import STIM_SIGNATURE,inspect_stimulus
from mstd.constraint_direction_readout import RateConstraints
from mstd.v1_tensor_probe import TensorProbe,EXPONENTS


def world_points(layout,angle,tx,positions):
    x=(positions[...,0]-(W-1)/2)/FX;y=(positions[...,1]-(H-1)/2)/FX
    a=np.deg2rad(angle);rz=np.cos(a)-np.sin(a)*x;rx=np.cos(a)*x+np.sin(a)
    assert rz.min()>0
    nearx=tx+3*rx/rz
    if layout=='plane6':z=np.full_like(x,6.)
    else:
        near=nearx<0 if layout=='near_left' else np.floor(nearx).astype(int)%2==0
        z=np.where(near,3.,8.)
    return np.stack([tx+z*rx/rz,z*y/rz,z],-1)


def true_field(layout,initial,rate,translation,p,dt):
    t=(p-4)*dt;world=world_points(layout,initial+rate*t,translation*t,POSITIONS)
    def project(time):
        a=np.deg2rad(initial+rate*time);x=world[:,0]-translation*time;z=world[:,2]
        xc=np.cos(a)*x-np.sin(a)*z;zc=np.sin(a)*x+np.cos(a)*z
        return np.stack([FX*xc/zc,FX*world[:,1]/zc],-1)
    return (project(t+dt)-project(t-dt))/2


def signed_flow(linear,probe):
    sample=np.stack([linear[0,:,y+dy,x+dx] for x,y in POSITIONS for dy in [-2,0,2] for dx in [-2,0,2]])
    t=probe.linear(sample);t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-30)
    ids={e:i for i,e in enumerate(EXPONENTS)};orders=[(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
    a=np.stack([t[:,ids[(x+1,y,z)]] for x,y,z in orders],-1)
    b=np.stack([t[:,ids[(x,y+1,z)]] for x,y,z in orders],-1)
    d=-np.stack([t[:,ids[(x,y,z+1)]] for x,y,z in orders],-1);w=np.array([1,2,1,2,2,1])
    j=np.stack([(w*a*a).sum(-1),(w*a*b).sum(-1),(w*b*b).sum(-1),(w*a*d).sum(-1),(w*b*d).sum(-1)],-1).reshape(32,9,5).mean(1)
    aa,ab,bb,ac,bc=j.T;ridge=1e-6*np.maximum(aa+bb,1e-12);det=np.maximum((aa+ridge)*(bb+ridge)-ab*ab,1e-30)
    return np.stack([((bb+ridge)*ac-ab*bc)/det,((aa+ridge)*bc-ab*ac)/det],-1)


def main():
    started=time.perf_counter();cv2.setNumThreads(1)
    parent='20261201_122047__neural_yaw_three_checks__py_rate_cpu__r01'
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid=f'{stamp}__neural_yaw_depth_time_limits__py_rate_cpu__r01';out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    sid=f'neural_yaw_depth_time__160x48__mixed__v01__t{stamp}';bundle=ROOT/'input/stimuli/selfmotion'/sid;bundle.mkdir(exist_ok=False)
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'];assert all(sha(ROOT/p)==h for p,h in freeze.items())
    if shutil.disk_usage(ROOT).free<2_000_000_000:raise RuntimeError('Need space for new sampled recordings; old outputs are retained')
    plan=dict(id=rid,parent_run=parent,backend='numpy_cpu',numpy=np.__version__,source_sha256=sha(Path(__file__)),
              depth_layouts=['plane6','near_left','near_stripes'],depth_m=[3,6,8],
              scene='opaque near Z3 panel(s) and full far Z8 plane; choose nearest valid surface; plane6 reference',
              texture_seeds=[8300,8400,8500],initial_angle_seed=9021,initial_angles='two uniform[-8,8] per texture/layout, reused across all motion types',
              low_motions=[['static',0,0],['yaw_left',-1,0],['yaw_right',1,0],['translation_left',0,-.15],['translation_right',0,.15],['mixed_left',-1,-.15],['mixed_right',1,.15]],
              low_frames=40,low_dt_s=.104,low_samples=[20,25,30,35],
              high_diagnostic='same16deg/s, cadence104/52/26ms; both signs, all3 textures, plane6; fixed V1 operators, no gains changed',
              high_frames=28,high_samples=[20,25],high_initial='-rate*dt*18.5; not random; physical support narrows with faster sampling',
              signed_branch='existing V1 return_stages linear responses -> exact steering inverse -> same normal-equation motion; diagnostic only, not production API',
              scoring='mean yaw p-5..p-3; exact same-world-point finite-step image motion; depth/pose used only rendering/scoring',
              inference='raw frozen V1 rates and calibrated intrinsics only; uniform-translation plus yaw spatial fit; no depth or motion labels',
              recording='sampled native V1 responses with original frame indices, timestamps, cadence and stride; not complete history replay',
              scope='controlled development only; occlusion boundaries may violate local constant flow; no adapting or GT filtering',freeze=freeze)
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    yy,xx=np.indices((H,W));pixels=np.stack([xx,yy],-1)
    rng=np.random.default_rng(9021);specs=[]
    for fi,family in enumerate(FAMILIES):
        for layout in plan['depth_layouts']:
            for ai,initial in enumerate(rng.uniform(-8,8,2)):
                for motion,rate,tx in plan['low_motions']:
                    specs.append(dict(stage='depth',family=family,fi=fi,layout=layout,angle_id=ai,initial=float(initial),motion=motion,rate=rate,tx=tx,dt=.104,n=40,samples=[20,25,30,35]))
        for dt in [.104,.052,.026]:
            for rate in [-16.,16.]:specs.append(dict(stage='cadence',family=family,fi=fi,layout='plane6',angle_id=0,initial=-rate*dt*18.5,motion='yaw',rate=rate,tx=0.,dt=dt,n=28,samples=[20,25]))
    dump(out/'sequence_plan.json',specs)
    solver=RateConstraints();probe=TensorProbe();conditions=[];rows=[];fields=[];truths=[]
    for i,s in enumerate(specs):
        name=f"{s['stage']}_{s['family']}_{s['layout']}_a{s['angle_id']}_{s['motion']}_r{s['rate']}_dt{s['dt']}".replace('-','m').replace('.','p')
        print('SEQUENCE',i+1,len(specs),name,flush=True)
        atlas=texture(s['family'],8300+100*s['fi']);atlas=cv2.copyMakeBorder(atlas,512,512,512,512,cv2.BORDER_REFLECT_101)
        faratlas=np.roll(atlas,(137,79),(0,1))
        path=bundle/(name+'.dat');folder=out/'responses'/name;model=MotionEnergyV1(W,H,s['dt'])
        writer=RawWriter(folder/'v1',W,H,s['dt']*5,dict(model.provenance(),source_frame_interval_s=s['dt'],monitor_every_n_frames=5,recording_start_frame=20,input_path=path.relative_to(ROOT).as_posix()))
        poses=[]
        with path.open('xb') as stream:
            stream.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,W,H,s['n']))
            for p in range(s['n']):
                t=p*s['dt'];angle=s['initial']+s['rate']*t;tx=s['tx']*t
                world=world_points(s['layout'],angle,tx,pixels);mx=(world[...,0]*50+1024).astype('f4');my=(world[...,1]*50+1024).astype('f4')
                assert mx.min()>1 and mx.max()<2046 and my.min()>1 and my.max()<2046
                nearimage=cv2.remap(atlas,mx,my,cv2.INTER_LINEAR);farimage=cv2.remap(faratlas,mx,my,cv2.INTER_LINEAR)
                image=np.where(world[...,2]==8,farimage,nearimage).astype('uint8');stream.write(image.tobytes())
                diagnostic=s['stage']=='cadence' and p in s['samples']
                result=model.step(image,t,return_stages=diagnostic);raw=result['rates'] if diagnostic else result
                poses.append(dict(frame=p,time_s=t,yaw_deg=angle,position_x_m=tx,rate_deg_s=s['rate']))
                if p not in s['samples']:continue
                writer.append(raw);field,q=recover(raw,solver);gt=true_field(s['layout'],s['initial'],s['rate'],s['tx'],p,s['dt'])
                # Normalize pixel/frame to the .104s reference before applying the same fixed yaw basis.
                factor=DT_REFERENCE/s['dt'];coeff,residual=fit_field(field*factor);ideal,oracle_residual=fit_field(gt*factor)
                stat=field_scores(field,gt)
                row=dict(sequence=name,stage=s['stage'],family=s['family'],layout=s['layout'],motion=s['motion'],initial_angle=s['initial'],frame=p,dt_s=s['dt'],
                         rate=s['rate'],estimated_rate=float(coeff[2]),oracle_rate=float(ideal[2]),spatial_residual_px_reference_frame=residual,
                         oracle_residual_px_reference_frame=oracle_residual,local_vector_mae=stat['vector_mae_px_frame'],local_gain=stat['magnitude_gain'],
                         signed_rate=None,signed_vector_mae=None,rate_signed_difference=None)
                if diagnostic:
                    signed=signed_flow(result['linear'],probe);signed_coeff,_=fit_field(signed*factor)
                    row.update(signed_rate=float(signed_coeff[2]),signed_vector_mae=float(np.linalg.norm(signed-gt,axis=1).mean()),
                               rate_signed_difference=float(np.linalg.norm(field-signed,axis=1).mean()))
                rows.append(row);fields.append(field);truths.append(gt)
        writer.close();assert inspect_stimulus(path)['frames']==s['n'];digest=sha(path)
        meta=load(folder/'v1/metadata.json');meta.update(sample_indices=s['samples'],timestamps_s=[p*s['dt'] for p in s['samples']],monitor_every_n_frames=5)
        meta['provenance']['input_sha256']=digest;dump(folder/'v1/metadata.json',meta);assert sum(1 for _ in iter_raw(folder/'v1'))==len(s['samples'])
        dump(bundle/(name+'_poses.json'),poses)
        conditions.append(dict(s,name=name,dat=path.name,sha256=digest,poses=name+'_poses.json',response_path=folder.relative_to(ROOT).as_posix(),response_sha256=sha(folder/'v1/rates.f32')))
        dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='running'))
        append_registry(ROOT/'input/registry.csv',dict(path=path.relative_to(ROOT).as_posix(),width=W,height=H,frames=s['n'],channels=1,sha256=digest,scope='reusable'))
    np.savez(out/'fields_and_scoring_truth.npz',estimated=np.asarray(fields),true=np.asarray(truths),positions=POSITIONS)
    with (out/'per_frame.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def score(rr,key='estimated_rate'):
        pred=np.array([r[key] for r in rr]);y=np.array([r['rate'] for r in rr]);return metrics(pred,y)
    results=dict(depth={layout:{motion:dict(estimated=score([r for r in rows if r['stage']=='depth' and r['layout']==layout and r['motion']==motion]),
                                           oracle=score([r for r in rows if r['stage']=='depth' and r['layout']==layout and r['motion']==motion],'oracle_rate'))
                               for motion in ['static','yaw_left','yaw_right','translation_left','translation_right','mixed_left','mixed_right']}
                        for layout in plan['depth_layouts']},
                 cadence={str(dt):dict(rate=score([r for r in rows if r['stage']=='cadence' and r['dt_s']==dt]),
                                      signed=score([r for r in rows if r['stage']=='cadence' and r['dt_s']==dt],'signed_rate'),
                                      rate_signed_vector_difference=float(np.mean([r['rate_signed_difference'] for r in rows if r['stage']=='cadence' and r['dt_s']==dt])),
                                      vector_gain=float(np.mean([r['local_gain'] for r in rows if r['stage']=='cadence' and r['dt_s']==dt]))) for dt in [.104,.052,.026]})
    dump(out/'results.json',results);dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='completed'))
    assert all(sha(ROOT/p)==h for p,h in freeze.items())
    lines=['# 冻结V1：深度、混合运动、初始朝向和高速时间采样检查','',
           '低速使用新纹理种子、随机初始朝向，126段图像；高速用18段图像检查16度/秒在104/52/26ms下表现。所有序列都独立重置V1。',
           '深度、位姿仅用于渲染和评分；推理沿用原均匀平移+偏航解析拟合，没有使用真实深度。',
           'oracle为精确投影运动场的同一空间拟合，反映分解假设的局限；并非神经输出。','',
           '| 深度布局 | 运动 | MAE°/s | oracle MAE | 零旋转误报 |','|---|---|---:|---:|---:|']
    for layout,rr in results['depth'].items():
        for motion,r in rr.items():
            a=r['estimated'];lines.append(f"| {layout} | {motion} | {a['mae']:.4f} | {r['oracle']['mae']:.4f} | {a['false_rotation_frames']}/{a['zero_frames']} |")
    lines+=['','| 采样间隔 | 率读出MAE | signed诊断MAE | 局部速度gain | 率与signed局部差 |','|---|---:|---:|---:|---:|']
    for dt,r in results['cadence'].items():lines.append(f"| {dt}s | {r['rate']['mae']:.4f} | {r['signed']['mae']:.4f} | {r['vector_gain']:.3f} | {r['rate_signed_vector_difference']:.6f} |")
    lines+=['','全部样本计分，无GT筛选、拒绝或重新校准。局部遮挡边界可能破坏常流假设；该因素未单独消融。',
            '提高采样率同时缩短九帧物理时间支持，不是只改变某一个内部算子的实验。signed诊断使用现有中间响应，不修改冻结V1。',
            '场景仍是合成静态平面组件，仅横向平移与偏航，没有真实自然场景、前向平移或完整三维运动。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,sequences=len(conditions),scoring_frames=len(rows),frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    for path,art in [(bundle,dict(id=sid,kind='stimulus_bundle',input_paths=[],input_sha256=sha(bundle/'manifest.json'))),
                     (out,dict(id=rid,kind='validation',input_paths=[bundle.relative_to(ROOT).as_posix()],input_sha256=sha(bundle/'manifest.json')))]:
        art.update(schema='mstd-artifact-v1',status='completed',parent_run_ids=[parent],stimulus_ids=[sid],notes='Development depth/mixed/random-angle and fixed-speed cadence diagnostics; no frontend modification or acceptance claim.')
        dump(path/'artifact.json',art)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=parent,stimulus_ids=sid,notes='Frozen V1 depth/mixed/random-angle and high-speed cadence limits; oracle and signed diagnostics separately scored.'))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


DT_REFERENCE=.104
if __name__=='__main__':main()
