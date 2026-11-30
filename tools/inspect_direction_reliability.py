"""Diagnose frozen magnitude/gate scores vs local GT error; no calibration fit."""
import json,sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load,GATE
from mstd.readout_calibration import open_features
from mstd.learned_readout import predict,eight_activity,UNITS
from mstd.motion_validity import scores
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run

SOURCE='experiments/validation/20261119_151055_394__v1mt_motion_gate_holdout__py_rate_cuda__r01'

def rank(x):
    _,inverse,counts=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-counts+(counts-1)/2)[inverse]

def relation(score,error):
    a=rank(score);b=rank(error);good=error<=22.5;n1=int(good.sum());n0=len(good)-n1
    return dict(samples=len(error),spearman_score_vs_error=float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None,
        auc_predict_error_le22p5=float((rank(score)[good].sum()-n1*(n1-1)/2)/(n1*n0)) if n1 and n0 else None)

def bins(score,error,edges):
    result=[]
    for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        keep=(score>=lo)&((score<=hi) if j==len(edges)-2 else (score<hi))
        result.append(dict(lo=lo,hi=hi,samples=int(keep.sum()),
            mae_deg=float(error[keep].mean()) if keep.any() else None,
            within22p5=float((error[keep]<=22.5).mean()) if keep.any() else None))
    return result

def main():
    gate=load(ROOT/GATE)
    if file_sha256(ROOT/GATE)!='98b18322b188680a8da1c2d7a9cba7469098d9b0964324bdec123bafc266e71f':raise ValueError('checkpoint changed')
    meta,a=open_features(ROOT/SOURCE/'features');cases=meta['cases'];ids=np.asarray(a['case_ids.i32'])
    x=a[f'x_r{gate["direction_readout"]["radius"]}.f32'];target=np.asarray(a['targets.f32'])
    prediction=predict(gate['direction_readout'],x);prob=scores(gate,x)
    norm=np.linalg.norm(prediction,axis=1);activity=eight_activity(prediction);activity/=1+activity.sum(axis=1,keepdims=True)
    strength=np.linalg.norm(activity@UNITS,axis=1)
    moving=np.array([cases[int(i)]['moving'] for i in ids]);defined=moving&(norm>1e-12)
    error=np.degrees(np.arccos(np.clip(np.sum(prediction*target,axis=1)/np.maximum(norm,1e-12),-1,1)))
    accepted=(prob>gate['threshold'])&(norm>1e-12)
    predictors=dict(head_norm=norm,mt_strength=strength,motion_gate_score=prob)
    result=dict(source=SOURCE,training=False,models_frozen=True,seeds=sorted({c['seed'] for c in cases}),
        independence='Disjoint from model training/validation; these 401/402 results have already been inspected in development, so not a fresh blind test.',
        moving_samples=int(moving.sum()),static_samples=int((~moving).sum()),moving_direction_mae_deg=float(error[defined].mean()),
        accepted_moving_fraction=float(accepted[moving].mean()),static_false_motion_fraction=float(accepted[~moving].mean()),
        predictors={})
    grouped=[]
    for name,values in predictors.items():
        group=[]
        for case in cases:
            take=defined&(ids==case['index'])
            if not take.any():continue
            row=dict(case_index=case['index'],kind=case['kind'],seed=case['seed'],speed_px_frame=case['speed_px_frame'],angle_deg=case['angle_deg'],
                predictor=name,**relation(values[take],error[take]))
            group.append(row);grouped.append(row)
        edges=([0,.1,.25,.5,.75,1,1.5,2,5,1000] if name=='head_norm' else
               [0,.05,.1,.2,.3,.4,.5,.6,.7,.8,1] if name=='mt_strength' else [0,.0784235772737605,.25,.5,.75,.9,.99,.999,1])
        correlations=[r['spearman_score_vs_error'] for r in group if r['spearman_score_vs_error'] is not None]
        result['predictors'][name]=dict(all_moving=relation(values[defined],error[defined]),
            gate_accepted_moving=relation(values[defined&accepted],error[defined&accepted]),
            median_within_case_spearman=float(np.median(correlations)),negative_correlation_case_fraction=float((np.array(correlations)<0).mean()),
            fixed_bins=bins(values[defined],error[defined],edges))
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'outputs/comparisons/localization'/f'{stamp}__direction_reliability_diagnostic__v01';out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'metrics.json',result);dump_json(out/'per_case_relations.json',grouped);shutil.copy2(__file__,out/'analysis_snapshot.py')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    for column,(name,r) in enumerate(result['predictors'].items()):
        b=[row for row in r['fixed_bins'] if row['samples']]
        labels=[f'{row["lo"]:.3g}-{row["hi"]:.3g}' for row in b];ii=np.arange(len(b))
        axes[0,column].bar(ii,[row['mae_deg'] for row in b],color='#3b80a0');axes[0,column].set_title(name)
        axes[0,column].set_ylabel('GT local direction MAE (deg)');axes[0,column].set_xticks(ii,labels,rotation=45,ha='right',fontsize=8)
        axes[1,column].bar(ii,[row['samples'] for row in b],color='#899ca9');axes[1,column].set_yscale('log');axes[1,column].set_ylabel('Moving samples (log)')
        axes[1,column].set_xticks(ii,labels,rotation=45,ha='right',fontsize=8)
    fig.suptitle('Frozen magnitude / motion gate vs local GT | seeds401,402 | diagnostic, no fit')
    fig.savefig(out/'reliability_bins.png',dpi=170);plt.close(fig)
    lines=['# 模长与运动门控是否代表方向可靠性','',
'复用已完成的401/402种子样本，方向与门控均冻结，没有校准拟合。这些种子未进入训练／验证，但此前已查看过测试结果，因此本轮是开发诊断，不能冒充新盲测。','',
'门控训练目标是区分运动和静止，并不是预测方向误差；分数不能直接解释为方向正确的概率。','',
'| 候选指标 | 全局指标与误差Spearman | 同条件内相关中位数 | 预测误差≤22.5°的AUC |',
'|---|---:|---:|---:|']
    for name,r in result['predictors'].items():
        relation_all=r['all_moving'];lines.append(f'| {name} | {relation_all["spearman_score_vs_error"]:.4f} | {r["median_within_case_spearman"]:.4f} | {relation_all["auc_predict_error_le22p5"]:.4f} |')
    lines+=['','负相关意味着分数更高时误差通常更小；AUC越接近1越有区分力，0.5接近随机排序。这里统计的是局部平移纹理／点输入，不能直接推导自运动点云或KITTI中的可靠性。','',
'同条件内按种子、纹理、速度、方向分别计算相关，避免只由条件间难度差异制造全局相关。完整分箱样本量见metrics.json；固定分箱没有根据本次结果挑选。','',
'下一轮需要同一初始场景的配对航向扫描，并用全新场景种子和局部解析真值检查这些关系；当前报告不训练或选择新的权重策略。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[Path(SOURCE).name],
        stimulus_ids=[],input_paths=[SOURCE+'/features',GATE],input_sha256=file_sha256(ROOT/SOURCE/'features/metadata.json'),
        notes='Frozen local direction reliability diagnosis; no fit; training-independent seeds401/402 already inspected during development.'))
    print('OUTPUT',out)
    print(json.dumps({k:{n:v for n,v in r.items() if n!='fixed_bins'} for k,r in result['predictors'].items()},indent=2))

if __name__=='__main__':main()
