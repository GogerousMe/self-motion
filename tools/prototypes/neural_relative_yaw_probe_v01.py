"""Development-only grouped yaw probes on frozen recordings; no online replacement."""
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'cache/time_acceptance_python_deps'), str(ROOT/'src'), str(ROOT/'tools')]
import numpy as np
from mstd.v1_recording import raw_info, iter_raw
from mstd.constraint_direction_readout import RateConstraints
from mstd.v1_tensor_probe import EXPONENTS
from run_holdout_yaw_observer import truth_delta


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def dump(p,d):
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def spatial_mean(x):
    # Two rows, four columns; channels first. No image/GT in features.
    return np.stack([x[:, y:y+48, z:z+80].mean(axis=(1,2))
                     for y in (0,48) for z in (0,80,160,240)])


def constraints(raw,solver):
    # Four interior sample locations per spatial cell, no false 9x9 pooling on a subsampled map.
    xy=[(y+dy,x+dx) for y in (0,48) for x in (0,80,160,240)
        for dy in (16,32) for dx in (27,53)]
    rates=np.stack([raw[0,:,y,x] for y,x in xy])
    t,phase=solver.recover(rates)
    t=t/np.maximum(np.linalg.norm(t,axis=-1,keepdims=True),1e-30)
    ids={e:i for i,e in enumerate(EXPONENTS)}
    order=[(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
    a=np.stack([t[:,ids[(x+1,y,z)]] for x,y,z in order],-1)
    b=np.stack([t[:,ids[(x,y+1,z)]] for x,y,z in order],-1)
    d=-np.stack([t[:,ids[(x,y,z+1)]] for x,y,z in order],-1)
    w=np.array([1,2,1,2,2,1])
    terms=np.stack([(w*a*a).sum(-1),(w*a*b).sum(-1),(w*b*b).sum(-1),
                    (w*a*d).sum(-1),(w*b*d).sum(-1),(w*d*d).sum(-1)],-1)
    aa,ab,bb,ac,bc,cc=terms.T
    trace=aa+bb;ridge=1e-6*np.maximum(trace,1e-12)
    det=np.maximum((aa+ridge)*(bb+ridge)-ab*ab,1e-30)
    u=((bb+ridge)*ac-ab*bc)/det; v=((aa+ridge)*bc-ab*ac)/det
    ratio=(trace-np.sqrt(np.maximum((aa-bb)**2+4*ab*ab,0)))/2/np.maximum(trace,1e-30)
    residual=np.maximum(cc-2*u*ac-2*v*bc+u*u*aa+2*u*v*ab+v*v*bb,0)
    feature=np.column_stack([terms/np.maximum((trace+cc)[:,None],1e-12),
                             np.clip(u,-20,20),np.clip(v,-20,20),ratio,
                             np.log1p(residual),np.log1p(phase),(np.linalg.norm(rates,axis=1)>1e-14)])
    return feature.reshape(8,4,12).mean(axis=1), solver.fallback_fraction


def fit_path(x,y,test,alphas):
    mean=x.mean(0);scale=x.std(0);scale[scale<1e-8]=1
    z=(x-mean)/scale;zt=(test-mean)/scale;ym=y.mean();target=y-ym
    # alpha is regularization per training example, fixed candidate grid.
    gram=z.T@z;val,vec=np.linalg.eigh(gram)
    val=np.maximum(val,0); projection=vec.T@(z.T@target)
    return np.column_stack([zt@(vec@(projection/(val+len(y)*a)))+ym for a in alphas])


def nested_predictions(x,y,groups):
    pred=np.zeros(len(y));choices={};alphas=[.1,1.,10.]
    for held in np.unique(groups):
        outer=groups!=held;inner_groups=np.unique(groups[outer]);loss=np.zeros(len(alphas));count=0
        for fold in range(3):
            validation=outer & np.isin(groups,inner_groups[fold::3]);training=outer & ~validation
            p=fit_path(x[training],y[training],x[validation],alphas)
            loss+=np.sum(abs(p-y[validation,None]),axis=0);count+=validation.sum()
        chosen=int(np.argmin(loss/count))
        pred[~outer]=fit_path(x[outer],y[outer],x[~outer],[alphas[chosen]])[:,0]
        choices[int(held)]=dict(alpha=alphas[chosen],inner_mae=(loss/count).tolist())
    return pred,choices


def metrics(pred,y):
    err=pred-y;nonzero=abs(y)>=.3;zero=abs(y)<1e-5
    return dict(frames=len(y),mae=float(abs(err).mean()),p95=float(np.percentile(abs(err),95)),
                maximum=float(abs(err).max()),bias=float(err.mean()),
                sign_accuracy=None if not nonzero.any() else float((np.sign(pred[nonzero])==np.sign(y[nonzero])).mean()),
                nonzero_frames=int(nonzero.sum()),zero_frames=int(zero.sum()),
                false_rotation_frames=int((abs(pred[zero])>=.3).sum()),coverage=1.,
                delta_mae_deg=float(abs(err).mean()*.208))


def main():
    started=time.perf_counter()
    audit=ROOT/'experiments/validation/20261201_103700__neural_relative_yaw_data_audit__stdlib_cpu__r01'
    audited=load(audit/'conditions.json');old_hashes=load(audit/'evidence_sha256.json')
    baseline=ROOT/'experiments/validation/20261130_140424_339__airsim_road090_time_acceptance_baseline_320x96_f001100__py_rate_cuda__r01_1'
    manifest=load(ROOT/load(baseline/'plan.json')['bundle']/'manifest.json')
    capture=ROOT/manifest['source_capture']
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'experiments/validation'/f'{stamp}__neural_relative_yaw_probe__numpy_cpu__r01'
    out.mkdir(exist_ok=False)
    plan=dict(stage='P1 exploratory development',backend='numpy_cpu',numpy_version=np.__version__,
              source_sha256=sha(Path(__file__)),audit=audit.name,parent_run=baseline.name,
              target='actual scene poses p-5 to p-3; right-positive mean yaw rate; duration .208s',
              frames=list(range(20,100)),split='outer leave-one-complete-sequence-out; nested three grouped folds for alpha',
              alphas=[.1,1.,10.],spatial_grid=[2,4],constraint_samples_per_cell=4,
              feature_inputs='frozen V1/MT only; no image geometry observer, GT, scene labels or frame indices',
              semantics='ridge supervised diagnostic; not neural mechanism or independent acceptance',
              independent_geometry_acceptance_data_used=False,
              constraints='sparse tensor recovery + local constant-flow equations; unclibrated pixels/frame diagnostic',
              validity='all frames predicted; no rejection or geometric fallback',
              command='Python312/python.exe tools/prototypes/neural_relative_yaw_probe_v01.py')
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'probe_source.py')
    print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    features={k:[] for k in ['mt','v1','constraints']};ys=[];groups=[];indices=[];checks=[]
    solver=RateConstraints()
    for group,c in enumerate(audited):
        name=c['case'];print('LOAD',name,flush=True);folder=baseline/name
        info=raw_info(folder/'monitors/v1');assert info['frame_interval_s']==.104 and info['frames']==100
        raw=[json.loads(s) for s in (capture/name/'frames.jsonl').read_text().splitlines() if s.strip()]
        mtmeta=load(folder/'monitors/mt_normalization/metadata.json')
        assert mtmeta['shape']==[100,8,96,320] and mtmeta['sample_indices']==list(range(100))
        mt=np.memmap(folder/'monitors/mt_normalization/values.f32',dtype='<f4',mode='r',shape=tuple(mtmeta['shape']))
        for layer in ['v1','mt_normalization']:
            p=folder/'monitors'/layer/('rates.f32' if layer=='v1' else 'values.f32')
            assert sha(p)==old_hashes[p.relative_to(ROOT).as_posix()]
        fallback=[]
        for p,v1 in enumerate(iter_raw(folder/'monitors/v1')):
            assert np.isfinite(mt[p]).all() and (mt[p]>=0).all()
            if p<20:continue
            physical,fraction=constraints(v1,solver);fallback.append(fraction)
            features['constraints'].append(physical)
            features['v1'].append(spatial_mean(v1.reshape(84,96,320)))
            features['mt'].append(spatial_mean(mt[p]))
            ys.append(truth_delta(raw[p-5]['scene_pose'],raw[p-3]['scene_pose'])/.208)
            groups.append(group);indices.append(p)
        checks.append(dict(case=name,native_v1_loaded_frames=100,mt_full_finite_nonnegative=True,
                           input_binary_hash_match=True,tensor_mean_fallback_fraction=float(np.mean(fallback))))
        print('FEATURES',name,flush=True)
    features={k:np.asarray(v) for k,v in features.items()};y=np.asarray(ys);g=np.asarray(groups)
    np.savez(out/'features_and_scoring_labels.npz',**features,scoring_y=y,groups=g,frames=np.asarray(indices))
    dump(out/'loading_checks.json',checks)
    dump(out/'split_manifest.json',dict(sequences=[dict(group=i,case=c['case'],role='development_outer_holdout') for i,c in enumerate(audited)],independent_test=False,warning='Same map/route; no cross-texture claim; scene and trajectory correlations remain.'))
    variants={k:v.reshape(len(y),-1) for k,v in features.items()}
    variants.update({k+'_gap':v.mean(axis=1) for k,v in features.items()})
    predictions={};summary={}
    for name,x in variants.items():
        print('FIT',name,x.shape,flush=True)
        assert np.isfinite(x).all()
        pred,choices=nested_predictions(x,y,g);predictions[name]=pred
        summary[name]=dict(feature_dimension=x.shape[1],aggregate=metrics(pred,y),selected_alphas=choices,
                           per_case={c['case']:metrics(pred[g==i],y[g==i]) for i,c in enumerate(audited)})
    # Zero and outer training mean controls do not receive any held sequence labels.
    for name,pred in [('zero',np.zeros(len(y))),('training_mean',np.array([y[g!=i].mean() for i in g]))]:
        predictions[name]=pred;summary[name]=dict(aggregate=metrics(pred,y),per_case={c['case']:metrics(pred[g==i],y[g==i]) for i,c in enumerate(audited)})
    dump(out/'results.json',summary)
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        keys=['case','frame','truth_rate_deg_s',*predictions];w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for j in range(len(y)):
            w.writerow(dict(case=audited[g[j]]['case'],frame=indices[j],truth_rate_deg_s=y[j],**{k:float(v[j]) for k,v in predictions.items()}))
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')
    assert all(sha(ROOT/p)==h for p,h in freeze['files_sha256'].items())
    lines=['# 冻结V1/MT偏航读出：首轮开发检查','',
           '旧11条件各留出完整序列验证；使用实际位姿p−5→p−3的0.208秒平均偏航率。三组内部序列划分选择正则参数。全部预测都计分，不拒绝困难帧。',
           '这是同一道路上的开发诊断，不能证明跨纹理泛化、正式通过或信息充分性。约束特征为稀疏采样的解析诊断，不是新增速度神经通道。','',
           '| 方法 | MAE °/s | P95 °/s | 符号正确率 | 零旋转误报帧 |','|---|---:|---:|---:|---:|']
    for k,s in summary.items():
        m=s['aggregate'];sign='--' if m['sign_accuracy'] is None else f"{m['sign_accuracy']:.3f}"
        lines.append(f"| {k} | {m['mae']:.4f} | {m['p95']:.4f} | {sign} | {m['false_rotation_frames']}/{m['zero_frames']} |")
    lines+=['','## 解读限制','',
            'GAP对照直接删除空间网格，只保留通道平均。复杂度不同，因此差异不能全归因于空间信息。',
            '未做去速度通道消融：现有V1三个尺度不是独立速度通道；本轮也未新增神经速度通道。',
            '符号只评分|GT|≥0.3°/s；零旋转误报阈值为0.3°/s。角增量MAE=率MAE×0.208，不是独立精度证据。',
            'V1/MT全部1100帧均通过原生读取/完整有限值检查，响应哈希与P0一致。冻结99项源码与配置未变。',
            '没有按结果搜索时间偏移，没有使用新几何验收集，也没有接入正常模型。',
            '下一步应补独立纹理和纯旋转速度扫描，再检查跨纹理数值尺度；不能仅凭本轮误差就宣布可以替换几何观察器。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,independent_acceptance=False,frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='completed',
                  stimulus_ids=[c['stimulus_id'] for c in audited],input_paths=[load(baseline/'plan.json')['bundle']],
                  input_sha256=sha(ROOT/load(baseline/'plan.json')['bundle']/'manifest.json'),
                  parent_run_ids=[baseline.name,audit.name],notes='P1 exploratory grouped nested ridge; full native V1 and MT numerical load; no independent test or integration.')
    dump(out/'artifact.json',artifact)
    index=ROOT/'experiments/registry.csv'
    with index.open(encoding='utf-8-sig',newline='') as f:keys=csv.DictReader(f).fieldnames
    with index.open('a',encoding='utf-8',newline='') as f:
        csv.DictWriter(f,fieldnames=keys).writerow(dict(id=out.name,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=';'.join(artifact['parent_run_ids']),stimulus_ids=';'.join(artifact['stimulus_ids']),notes=artifact['notes']))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':
    main()
