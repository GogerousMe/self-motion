"""Paired local reliability and frozen-filter localization audit; no V1 edits."""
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
from neural_relative_yaw_probe_v01 import load,dump,sha,metrics
from neural_yaw_texture_check_v01 import W,H,FX,append_registry
from neural_yaw_local_field_check_v01 import POSITIONS,recover
from neural_yaw_low_depth_separation_v01 import solve
from neural_yaw_depth_time_check_v01 import signed_flow
from mstd.v1 import MotionEnergyV1,ArrayOps,GAUSS,DIFF
from mstd.v1_recording import RawWriter,iter_raw
from mstd.constraint_direction_readout import RateConstraints
from mstd.v1_tensor_probe import TensorProbe,EXPONENTS,steering_matrix
from mstd.calibration import STIM_SIGNATURE


def quality_weights(q):
    return np.clip((q['ratio']/.5)/(1+q['residual']/.01),.05,1.)


def weighted_solve(flow,weights):
    x=(POSITIONS[:,0]-(W-1)/2)/FX;y=(POSITIONS[:,1]-(H-1)/2)/FX;c=FX*.104*np.pi/180
    def profile(angles):
        k=np.tan(np.deg2rad(angles))[:,None];nx=k*y;ny=1-k*x;norm=np.maximum(np.hypot(nx,ny),1e-12)
        a=c*y*(x+k)/norm;b=(nx*flow[:,0]+ny*flow[:,1])/norm
        ww=np.broadcast_to(weights,a.shape)
        omega=-np.sum(ww*a*b,1)/np.maximum(np.sum(ww*a*a,1),1e-20)
        for _ in range(6):
            residual=b+a*omega[:,None];w=ww*np.minimum(1.,.02/np.maximum(abs(residual),1e-20))
            omega=-np.sum(w*a*b,1)/np.maximum(np.sum(w*a*a,1),1e-20)
        residual=b+a*omega[:,None];loss=np.mean(ww*np.where(abs(residual)<=.02,.5*residual**2,.02*(abs(residual)-.01)),1)
        index=int(np.argmin(loss));return float(angles[index]),float(omega[index])
    angle,omega=profile(np.linspace(-60,60,241))
    for half in [.5,.05]:angle,omega=profile(np.linspace(max(-60,angle-half),min(60,angle+half),21))
    return omega


def temporal_kernel(order,length):
    op=ArrayOps();matrix=np.eye(length,dtype='f4');value=op.correlate(matrix,GAUSS,0)
    if order:value=op.correlate(value,DIFF[order],0)
    return value[length//2].astype(float)


WAVES=[(2*np.pi/18,0.,25.),(0.,2*np.pi/23,20.),(2*np.pi/31,2*np.pi/29,15.)]
SAMPLE_XY=[(x+dx,y+dy) for x,y in POSITIONS for dy in [-2,0,2] for dx in [-2,0,2]]


def fixture(name,p):
    yy,xx=np.indices((H,W));u,v=0.,0.
    if name=='uniform':im=np.full((H,W),128.)
    elif name=='linear_brightness':im=np.full((H,W),80.+2*p)
    elif name=='quadratic_brightness':im=np.full((H,W),60.+.15*p*p)
    elif name=='static_spatial_ramp':im=40.+xx
    else:
        velocities={'static_waves':(0.,0.),'right_015':(.15,0.),'right_030':(.3,0.),'left_030':(-.3,0.),'diagonal':(.2,.1),'brightening_right':(.3,0.)}
        u,v=velocities[name];im=np.full((H,W),127.5)
        for kx,ky,a in WAVES:im+=a*np.sin(kx*(xx-u*p)+ky*(yy-v*p))
        if name=='brightening_right':im+=p
    return np.rint(im).clip(0,255).astype('uint8'),u,v


def ideal_flow(p,u,v,probe):
    xy=np.asarray(SAMPLE_XY);tensor=np.zeros((len(xy),10))
    for kx,ky,amp in WAVES:
        kt=-kx*u-ky*v;phase=kx*(xy[:,0]-u*(p-4))+ky*(xy[:,1]-v*(p-4))
        tensor+=(-amp*np.cos(phase))[:,None]*np.array([kx**ox*ky**oy*kt**ot for ox,oy,ot in EXPONENTS])[None,:]
    linear=np.zeros((3,28,H,W));values=tensor@steering_matrix().T
    for i,(x,y) in enumerate(SAMPLE_XY):linear[0,:,y,x]=values[i]
    return signed_flow(linear,probe)


def main():
    started=time.perf_counter();stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    rid=f'{stamp}__neural_yaw_reliability_filter_audit__numpy_cpu__r01';out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    parent=ROOT/'experiments/validation/20261201_124337__neural_yaw_depth_time_limits__py_rate_cpu__r01'
    baseline=ROOT/'experiments/validation/20261201_132632__neural_yaw_low_depth_separation__numpy_cpu__r01'
    art=load(parent/'artifact.json');parent_bundle=ROOT/art['input_paths'][0];manifest=load(parent_bundle/'manifest.json')
    sid=f'v1_filter_localization__160x48__f000032__dt104ms__v01__t{stamp}';bundle=ROOT/'input/stimuli/selfmotion'/sid;bundle.mkdir(exist_ok=False)
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'];assert all(sha(ROOT/p)==h for p,h in freeze.items())
    plan=dict(id=rid,source_sha256=sha(Path(__file__)),backend='numpy_cpu',parents=[parent.name,baseline.name],
              quality='clip((eigen_ratio/.5)/(1+normal_equation_residual/.01),.05,1); all response-only, no GT filtering',
              spatial='fixed Huber .02 + quality weights vs same Huber unweighted; heading+-60, same grid/refinement as parent',
              reliability_scoring='quality tertiles determined from other two texture families without labels; held-family local EPE/P95 per bin',
              filter_cases=['uniform','linear_brightness','quadratic_brightness','static_spatial_ramp','static_waves','right_015','right_030','left_030','diagonal','brightening_right'],
              fixture_frames=32,fixture_samples=[20,25,30],frame_ms=104,
              stages='analytic sinusoid derivatives; signed V1 linear coefficients; final rates -> magnitude recovery; identical local solver',
              kernel_diagnostic='actual truncated9 support vs full13 support impulse responses; moments0..3; full13 only diagnostic, not applied to model',
              scope='development audit, same old low-speed replay; no frontend modification/candidate or acceptance',freeze=freeze)
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    source_fields=np.load(parent/'fields_and_scoring_truth.npz')
    with (parent/'per_frame.csv').open() as f:source_rows=list(csv.DictReader(f))
    lookup={(r['sequence'],int(r['frame'])):i for i,r in enumerate(source_rows)}
    solver=RateConstraints();probe=TensorProbe();local=[];frame_results=[]
    for c in manifest['conditions']:
        if c['stage']!='depth':continue
        print('QUALITY',c['name'],flush=True)
        folder=ROOT/c['response_path']/'v1';assert sha(folder/'rates.f32')==c['response_sha256']
        for frame,raw in zip(c['samples'],iter_raw(folder)):
            index=lookup[c['name'],frame];field,q=recover(raw,solver)
            assert np.max(abs(field-source_fields['estimated'][index]))<1e-6
            weights=quality_weights(q);prediction=weighted_solve(field,weights);old=solve(field,robust=True)['yaw_rate_deg_s']
            frame_results.append(dict(sequence=c['name'],family=c['family'],layout=c['layout'],motion=c['motion'],frame=frame,
                                      gt=c['rate'],unweighted=old,weighted=prediction))
            errors=np.linalg.norm(field-source_fields['true'][index],axis=1)
            for position in range(32):local.append(dict(family=c['family'],sequence=c['name'],frame=frame,position=position,
                            quality=float(weights[position]),error=float(errors[position]),conditioning=float(q['ratio'][position]),residual=float(q['residual'][position])))
    y=np.array([r['gt'] for r in frame_results]);spatial={}
    for method in ['unweighted','weighted']:
        pred=np.array([r[method] for r in frame_results]);spatial[method]=dict(all=metrics(pred,y),
          per_sequence={name:metrics(pred[np.array([r['sequence']==name for r in frame_results])],y[np.array([r['sequence']==name for r in frame_results])]) for name in sorted({r['sequence'] for r in frame_results})})
    bins=[];families=sorted({r['family'] for r in local})
    for family in families:
        boundaries=np.quantile([r['quality'] for r in local if r['family']!=family],[1/3,2/3])
        for level in range(3):
            selected=[r for r in local if r['family']==family and int(np.searchsorted(boundaries,r['quality'],side='right'))==level]
            errors=np.array([r['error'] for r in selected]);bins.append(dict(family=family,quality_bin=['low','middle','high'][level],label_free_boundaries=boundaries.tolist(),positions=len(selected),
                 local_mae=None if not len(errors) else float(errors.mean()),local_p95=None if not len(errors) else float(np.percentile(errors,95)),
                 fraction_above002=None if not len(errors) else float(np.mean(errors>.02))))
    dump(out/'spatial_results.json',spatial);dump(out/'held_family_quality_bins.json',bins)
    for filename,rr in [('local_quality.csv',local),('spatial_predictions.csv',frame_results)]:
        with (out/filename).open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    # Frozen filter localization, without applying any candidate correction.
    kernel_rows=[]
    for length in [9,13]:
        for order in range(4):
            kernel=temporal_kernel(order,length);t=np.arange(length)-length//2
            kernel_rows.append(dict(length=length,order=order,weights=kernel.tolist(),moments=[float(np.sum(kernel*t**i)) for i in range(4)]))
    dump(out/'temporal_kernel_moments.json',kernel_rows)
    fixture_results=[];conditions=[]
    for name in plan['filter_cases']:
        print('FILTER',name,flush=True)
        path=bundle/(name+'.dat');folder=out/'fixtures'/name;model=MotionEnergyV1(W,H,.104)
        writer=RawWriter(folder/'v1',W,H,.52,dict(model.provenance(),source_frame_interval_s=.104,monitor_every_n_frames=5,recording_start_frame=20))
        stage_samples={k:[] for k in ['linear','rectified','normalization_population','before_normalization','rates']}
        with path.open('xb') as f:
            f.write(struct.pack('<ifiBiii',STIM_SIGNATURE,1.,5,1,W,H,32))
            for p in range(32):
                image,u,v=fixture(name,p);f.write(image.tobytes());selected=p in [20,25,30]
                result=model.step(image,p*.104,return_stages=selected)
                if not selected:continue
                writer.append(result['rates']);signed=signed_flow(result['linear'],probe);rate,q=recover(result['rates'],solver)
                expected=np.broadcast_to([u,v],(32,2));analytic=ideal_flow(p,u,v,probe) if name not in ['uniform','linear_brightness','quadratic_brightness','static_spatial_ramp'] else None
                linear_samples=np.stack([result['linear'][0,:,y,x] for x,y in SAMPLE_XY]);tensor=probe.linear(linear_samples)
                by_order={str(order):float(np.mean(abs(tensor[:,np.array([e[2]==order for e in EXPONENTS])]))) for order in range(4)}
                fixture_results.append(dict(case=name,frame=p,expected_u=u,expected_v=v,
                    signed_flow_error=float(np.linalg.norm(signed-expected,axis=1).mean()),rate_flow_error=float(np.linalg.norm(rate-expected,axis=1).mean()),
                    rate_signed_difference=float(np.linalg.norm(rate-signed,axis=1).mean()),
                    ideal_solver_error=None if analytic is None else float(np.linalg.norm(analytic-expected,axis=1).mean()),
                    temporal_tensor_abs_by_order=by_order,linear_rms=float(np.sqrt(np.mean(linear_samples**2)))))
                for key in stage_samples:
                    value=result[key]
                    stage_samples[key].append(np.stack([value[...,y,x] for x,y in SAMPLE_XY]))
        writer.close();np.savez_compressed(folder/'sampled_stages.npz',**{k:np.asarray(v) for k,v in stage_samples.items()},samples_xy=np.array(SAMPLE_XY),source_frames=np.array([20,25,30]))
        digest=sha(path);meta=load(folder/'v1/metadata.json');meta.update(sample_indices=[20,25,30],timestamps_s=[p*.104 for p in [20,25,30]],monitor_every_n_frames=5);meta['provenance']['input_sha256']=digest;dump(folder/'v1/metadata.json',meta)
        assert sum(1 for _ in iter_raw(folder/'v1'))==3
        conditions.append(dict(name=name,dat=path.name,sha256=digest,frames=32,response_path=folder.relative_to(ROOT).as_posix(),response_sha256=sha(folder/'v1/rates.f32'),
                               units='moving velocities pixels/frame; brightness slopes uint8/frame; generated values rounded to uint8',source_truth='fixture(name,p) and plan; no depth or scene labels at estimator'))
        append_registry(ROOT/'input/registry.csv',dict(path=path.relative_to(ROOT).as_posix(),width=W,height=H,frames=32,channels=1,sha256=digest,scope='fixture'))
    dump(out/'filter_stage_results.json',fixture_results);dump(bundle/'manifest.json',dict(plan=plan,conditions=conditions,status='completed'))
    assert all(sha(ROOT/p)==h for p,h in freeze.items())
    lines=['# 低速局部可靠性与冻结V1滤波器定位','',
           '空间部分复用126序列、504端点；固定响应质量权重，与原Huber配对。无GT筛点、不拒绝、不裁剪速度。',
           '滤波部分新增10个控制序列，冻结V1逐级记录；未实施任何滤波器修正。','',
           '| 空间方法 | MAE°/s | P95 | 假旋转 |','|---|---:|---:|---:|']
    for k,r in spatial.items():
        a=r['all'];lines.append(f"| {k} | {a['mae']:.4f} | {a['p95']:.4f} | {a['false_rotation_frames']}/{a['zero_frames']} |")
    lines+=['','## 位置可靠性','',
            '其他两类纹理的无标签分位数划分质量等级，再评分留出纹理。分组指标不等于可信概率，也不直接决定拒绝。','',
            '| 留出纹理 | 等级 | 位置数 | 局部MAE px/frame | P95 |','|---|---|---:|---:|---:|']
    for r in bins:lines.append(f"| {r['family']} | {r['quality_bin']} | {r['positions']} | {r['local_mae']} | {r['local_p95']} |")
    lines+=['','## 时间核定位','', '| 历史长度 | 导数阶数 | DC | 一阶矩 |','|---|---:|---:|---:|']
    for r in kernel_rows:lines.append(f"| {r['length']} | {r['order']} | {r['moments'][0]:.8f} | {r['moments'][1]:.8f} |")
    lines+=['','13点完整支持仅用于分析核截断，没有替换9帧V1，也未验证候选修正的旋转收益。','',
            '## 速度求解阶段对照','', '| 控制 | signed误差 px/frame | rate误差 | 两阶段差 | 解析导数求解误差 |','|---|---:|---:|---:|---:|']
    for name in plan['filter_cases']:
        rr=[r for r in fixture_results if r['case']==name]
        avg=lambda key:None if rr[0][key] is None else float(np.mean([r[key] for r in rr]))
        lines.append(f"| {name} | {avg('signed_flow_error'):.6f} | {avg('rate_flow_error'):.6f} | {avg('rate_signed_difference'):.8f} | {avg('ideal_solver_error')} |")
    lines+=['','亮度与空间斜坡控制理论上高阶时间导数应为零；实际分阶张量幅度见filter_stage_results.json。',
            '匀速多正弦的解析导数满足常流约束；解析导数未经过采样滤波，和signed的差还包含空间差分、时间截断、图像量化等，不能唯一归因于某一时间核。',
            '静止输入速度接近零不代表内部时间导数合格；需要同时查看理论应为零的张量分量。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,spatial_samples=504,fixture_sequences=10,fixture_frames=320,filter_modified=False,frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    for path,art in [(bundle,dict(id=sid,kind='stimulus_bundle',input_paths=[],input_sha256=sha(bundle/'manifest.json'))),(out,dict(id=rid,kind='validation',input_paths=[(parent/'fields_and_scoring_truth.npz').relative_to(ROOT).as_posix(),bundle.relative_to(ROOT).as_posix()],input_sha256=sha(bundle/'manifest.json')))]:
        art.update(schema='mstd-artifact-v1',status='completed',parent_run_ids=plan['parents'],stimulus_ids=[sid,*load(parent/'artifact.json')['stimulus_ids']],notes='Read-only frozen frontend reliability and stage localization audit; no filter candidate or normal-entry modification.')
        dump(path/'artifact.json',art)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=';'.join(plan['parents']),stimulus_ids=sid,notes='Paired response-only quality weighting and stage-wise frozen V1 filter audit; no frontend modification.'))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
