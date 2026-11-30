"""Audit frozen train/calibration/test separation, strata, and heading outcomes."""
import argparse,json,sys,shutil,csv
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load
from mstd.direction_reliability import FEATURES,confidence
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_direction_reliability_study import dataset,balanced_weights,BRANCHES
from inspect_direction_reliability import relation
from run_mt_spatial_controls import register_run

def fmt(x):return '--' if x is None else f'{x:.3f}'

def summarize_local(path,checkpoint):
    meta,data=dataset(path);x=data['x'];error=data['error'];ids=data['case_id'];prob=confidence(checkpoint,x);weights=balanced_weights(ids)
    target=(error<=22.5).astype(float);baseline=float(weights@target);brier=float(weights@((prob-target)**2))
    _,training=dataset(ROOT/checkpoint['train_run']);training_weights=balanced_weights(training['case_id'])
    train_prior=float(training_weights@(training['error']<=22.5))
    predictors={'magnitude':x[:,1],'motion_gate':x[:,2],'neighborhood':x[:,5],'cross_scale':x[:,7],'learned_reliability':prob}
    scores={name:relation(value,error) for name,value in predictors.items()}
    within={}
    for name,value in predictors.items():
        auc=[];correlation=[]
        for identity in np.unique(ids):
            take=ids==identity;good=target[take].sum();bad=take.sum()-good
            if min(good,bad)<5:continue
            r=relation(value[take],error[take]);auc.append(r['auc_predict_error_le22p5']);correlation.append(r['spearman_score_vs_error'])
        within[name]=dict(eligible_cases=len(auc),median_auc=float(np.median(auc)) if auc else None,
            median_score_error_spearman=float(np.median([c for c in correlation if c is not None])) if any(c is not None for c in correlation) else None)
    groups=[];scene=np.array([meta['cases'][int(i)]['scene'] for i in ids]);heading=np.array([meta['cases'][int(i)]['heading_deg'] for i in ids]);speed=np.array([meta['cases'][int(i)]['speed_mps'] for i in ids])
    edges=[.05,.125,.25,.5,1,2,4,float('inf')]
    bin_id=np.digitize(data['displacement'],edges)-1
    for family in ['plane','ground','cloud']:
        for angle in sorted(set(heading.tolist())):
            for velocity in sorted(set(speed.tolist())):
                for bin_index,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
                    take=(scene==family)&(heading==angle)&(speed==velocity)&(bin_id==bin_index)
                    if not take.any():continue
                    groups.append(dict(scene=family,heading_deg=float(angle),speed_mps=float(velocity),lo_px=lo,hi_px=hi if np.isfinite(hi) else None,
                        samples=int(take.sum()),direction_mae_deg=float(error[take].mean()),correct_fraction=float(target[take].mean()),
                        mean_confidence=float(prob[take].mean()),confidence_brier=float(np.mean((prob[take]-target[take])**2)),
                        predictors={label:relation(v[take],error[take]) for label,v in predictors.items()} if min(target[take].sum(),take.sum()-target[take].sum())>=5 else {}))
    matched={}
    for family in ['plane','ground','cloud']:
        angles=sorted(set(heading[scene==family].tolist()));common=[]
        for b in range(len(edges)-1):
            if all(((scene==family)&(heading==a)&(bin_id==b)).sum()>=50 for a in angles):common.append(b)
        rows=[]
        for angle in angles:
            take=(scene==family)&(heading==angle)
            means=[float(error[take&(bin_id==b)].mean()) for b in common]
            rows.append(dict(heading_deg=float(angle),raw_mae_deg=float(error[take].mean()),
                standardized_equal_bin_mae_deg=float(np.mean(means)) if means else None,
                retained_fraction=float(np.isin(bin_id[take],common).mean())))
        matched[family]=dict(common_displacement_bins=[dict(lo=edges[b],hi=edges[b+1] if np.isfinite(edges[b+1]) else None) for b in common],headings=rows,
            raw_heading_range_deg=max(r['raw_mae_deg'] for r in rows)-min(r['raw_mae_deg'] for r in rows),
            standardized_heading_range_deg=max(r['standardized_equal_bin_mae_deg'] for r in rows)-min(r['standardized_equal_bin_mae_deg'] for r in rows) if common else None)
    return dict(samples=len(error),case_count=len(set(ids.tolist())),mean_direction_error_deg=float(weights@error),
        correct_fraction=float(weights@target),brier=brier,constant_probability_brier=float(weights@((train_prior-target)**2)),
        train_constant_probability=train_prior,posthoc_optimal_constant_brier=float(baseline*(1-baseline)),
        predictors=scores,within_condition_predictors=within,matched_displacement=matched),groups

def heading_metrics(path):
    source=load(path/'heading_summary.json');moving=[s for s in source.values() if not s['case']['static']];static=[s for s in source.values() if s['case']['static']]
    aggregate={}
    for b in BRANCHES:
        aggregate[b]=dict(candidate_macro_mae_deg=float(np.mean([s['branches'][b]['candidate_mae_deg'] for s in moving])),
            mean_valid_fraction=float(np.mean([s['branches'][b]['valid_fraction'] for s in moving])),
            static_false_published_frames=sum(s['branches'][b]['valid_frames'] for s in static),
            static_frames=sum(s['branches'][b]['frames'] for s in static),
            cases_meeting_2deg_95coverage=sum(s['branches'][b]['candidate_mae_deg']<=2 and s['branches'][b]['formal_mae_deg'] is not None and s['branches'][b]['formal_mae_deg']<=2 and s['branches'][b]['valid_fraction']>=.95 for s in moving),moving_cases=len(moving))
    groups=[]
    for family in ['plane','ground','cloud']:
        for speed in [1.5,3.,6.]:
            subset=[s for s in moving if s['case']['scene']==family and s['case']['speed_mps']==speed]
            groups.append(dict(scene=family,speed_mps=speed,branches={b:dict(candidate_mae_deg=float(np.mean([s['branches'][b]['candidate_mae_deg'] for s in subset])),
                valid_fraction=float(np.mean([s['branches'][b]['valid_fraction'] for s in subset]))) for b in BRANCHES}))
    by_heading=[]
    for angle in sorted({s['case']['heading_deg'] for s in moving}):
        subset=[s for s in moving if s['case']['heading_deg']==angle]
        by_heading.append(dict(heading_deg=angle,branches={b:dict(candidate_mae_deg=float(np.mean([s['branches'][b]['candidate_mae_deg'] for s in subset])),
            valid_fraction=float(np.mean([s['branches'][b]['valid_fraction'] for s in subset]))) for b in BRANCHES}))
    return dict(aggregate=aggregate,by_scene_speed=groups,by_heading=by_heading)

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--kitti',type=Path);args=p.parse_args()
    study=args.study if args.study.is_absolute() else ROOT/args.study;state=load(study/'state.json');freeze=load(study/'freeze.json');checkpoint=load(study/'confidence.json')
    if state.get('status')!='completed':raise ValueError('full study must finish first')
    if file_sha256(study/'confidence.json')!=freeze['confidence_sha256']:raise ValueError('confidence changed after freeze')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__direction_reliability_study__v01';out.mkdir(parents=True,exist_ok=False)
    metrics=dict(selected_application=freeze['selected_application'],confidence_sha256=freeze['confidence_sha256'],local={},heading={},freeze=freeze)
    for split in ['calibration','test','wide50','wide104']:
        run=ROOT/state[split+'_run'];local,groups=summarize_local(run,checkpoint);metrics['local'][split]=local
        dump_json(out/f'{split}_local_strata.json',groups)
        if split!='calibration':metrics['heading'][split]=heading_metrics(run)
    metrics['heading']['calibration']=heading_metrics(ROOT/state['calibration_heading_run'])
    if args.kitti:
        kitti=args.kitti if args.kitti.is_absolute() else ROOT/args.kitti;metrics['kitti']=load(kitti/'summary.json')
    dump_json(out/'metrics.json',metrics);shutil.copy2(__file__,out/'review_snapshot.py')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    names=['magnitude','motion_gate','neighborhood','cross_scale','learned_reliability'];x=np.arange(5)
    for offset,split,color in [(-.18,'calibration','#87a3b3'),(.18,'test','#008e91')]:
        vals=[metrics['local'][split]['predictors'][n]['auc_predict_error_le22p5'] for n in names]
        bars=axes[0].bar(x+offset,vals,.35,label=split,color=color);axes[0].bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
    axes[0].axhline(.5,color='gray',ls='--');axes[0].set_xticks(x,['Magnitude','Motion gate','Neighborhood','Cross-scale','Learned'],rotation=20)
    axes[0].set_ylim(0,1);axes[0].set_ylabel('AUC: local direction error <=22.5 deg');axes[0].legend();axes[0].set_title('Confidence is evaluated against local GT, not motion labels')
    xx=np.arange(3)
    for offset,b,color in [(-.27,'native','#37669c'),(-.09,'equal','#009688'),(.09,'reliable_equal','#bd7230'),(.27,'reliable_native','#9b579b')]:
        vals=[metrics['heading'][s]['aggregate'][b]['candidate_macro_mae_deg'] for s in ['test','wide50','wide104']]
        bars=axes[1].bar(xx+offset,vals,.17,label=b,color=color);axes[1].bar_label(bars,fmt='%.2f',fontsize=7,padding=3)
    axes[1].set_xticks(xx,['Reserved test\n80x80 50ms','Wide view\n160x48 50ms','Wide view\n160x48 104ms']);axes[1].set_ylabel('All-frame candidate macro MAE (deg)');axes[1].legend(fontsize=8)
    axes[1].set_title('Mode selected before test: '+freeze['selected_application']);axes[1].grid(axis='y',alpha=.2)
    fig.savefig(out/'study_summary.png',dpi=175);plt.close(fig)
    matched=metrics['local']['test']['matched_displacement'];fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
    for ax,(scene,result) in zip(axes,matched.items()):
        rows=result['headings'];h=[r['heading_deg'] for r in rows]
        ax.plot(h,[r['raw_mae_deg'] for r in rows],'o-',label='Original displacement mix')
        ax.plot(h,[r['standardized_equal_bin_mae_deg'] for r in rows],'o-',label='Equal common-bin weights')
        ax.set_title(scene);ax.set_xlabel('GT heading (deg)');ax.set_ylabel('Local direction MAE (deg)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Reserved scenes: compare headings on common displacement support; not a causal proof')
    fig.savefig(out/'matched_displacement.png',dpi=170);plt.close(fig)
    lines=['# 方向可靠性：三场景、三速度、独立验收与域变化','',
f'统一应用方式在保留种子测试之前已冻结为：**{freeze["selected_application"]}**。所有候选均报告，不根据测试结果更换胜者。',
'冻结方向与运动门控；新训练的只是“当前方向误差是否≤22.5°”的可靠性头。特征只来自V1、当前方向场及已观测图像，没有输入真值速度、航向、深度或局部位移。','',
'## 数据分割与场景','',
'训练种子12001/12002；校准种子14001/14002；冻结后验收13001/13002/13003。正面纹理平面、纹理地面、三维随机点，速度1.5/3/6m/s；同种子同场景初始图像一致。训练／校准航向−15、−7、0、7、15°；验收另含±3、±12、±17°等网格外角度，避免±20°端点零误差饱和问题。','',
'宽视场控制固定同一置信模型，分开160×48/50ms与160×48/104ms。80×80→160×48还改变视场比例，不能把差异解释成单纯分辨率变化。','',
'局部真值来自解析投影：平面／地面为可见表面像素，点场景为可见且足够分离的点位置，不能把两类样本都称为全图稠密真值。样本按条件均衡，概率只在该采样口径下校准；相邻像素和时间相关，场景数量不是像素数量。','',
'## 局部可靠性结果','',
'AUC接近0.5表示排序接近随机，越高表示更能区分方向正确与错误。Brier越低越好；方向本身已冻结，这些数值不代表方向误差被新权重修正。','',
'| 数据 | 模长AUC | 运动门控AUC | 邻域AUC | 跨尺度AUC | 新可靠性AUC | 新模型Brier | 常量概率Brier |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
    for split,r in metrics['local'].items():
        values=[r['predictors'][n]['auc_predict_error_le22p5'] for n in names]
        lines.append('| '+split+' | '+' | '.join(fmt(v) for v in values+[r['brier'],r['constant_probability_brier']])+' |')
    lines+=['','常量概率基线只使用训练集估计的正确率；AUC按局部样本池统计，Brier按条件均衡。各条件内部AUC中位数也登记于metrics.json，避免只反映场景之间难度差。','',
'## 航向输出：保留所有帧的候选误差','',
'候选MAE包括被拒绝的帧；有效率及静止误发布单独报告，不把拒绝帧当成0°。reliable_equal为单位方向×可靠性，reliable_native为原向量×可靠性；两者沿用同一冻结运动门控，证据和支持比例仍来自原始响应。','',
'| 数据 | 应用方式 | 候选宏平均MAE | 有效率 | 静止误发布 | 达到2°及95%覆盖条件数 |',
'|---|---|---:|---:|---:|---:|']
    for split,r in metrics['heading'].items():
        for branch,m in r['aggregate'].items():lines.append(f'| {split} | {branch} | {m["candidate_macro_mae_deg"]:.3f}° | {m["mean_valid_fraction"]:.1%} | {m["static_false_published_frames"]}/{m["static_frames"]} | {m["cases_meeting_2deg_95coverage"]}/{m["moving_cases"]} |')
    lines+=['','每种场景×速度的候选误差／有效率见metrics.json；局部位移×场景×航向×物理速度的样本量与误差见各split_local_strata.json。','',
'## 匹配局部位移后再比较航向','',
'在每种场景中，仅使用所有航向均有≥50样本的共同位移区间，再给予各区间相同权重。这个标准化只改变分析口径，不改变模型输入或评分结果。保留比例和区间均登记，不能把删去困难位置后的均值称作模型改善。','',
'| 验收场景 | 原始航向间局部误差范围 | 同位移区间标准化后范围 |',
'|---|---:|---:|']
    for scene,r in matched.items():lines.append(f'| {scene} | {fmt(r["raw_heading_range_deg"])}° | {fmt(r["standardized_heading_range_deg"])}° |')
    lines+=['','范围缩小提示位移分布解释了部分差异；剩余差异仍可能来自纹理、空间混合、几何可观测性或方向偏置，不能仅凭剩余差异认定“必须按航向切换权重”。','',
'## 参数冻结与解释边界','',
'局部模型在训练集拟合，L2强度按校准集的条件均衡Brier选择。应用方式也只在校准场景选择：至少改善0.1°宏平均候选误差、有效率下降不超过2个百分点、静止误报增加不超过1个百分点、任一场景×速度退化不超过0.5°；否则保留native。此规则在运行前写入plan.json。',
'可靠性预测更准，并不保证MSTd航向必然改善：方向小偏差、空间几何支持及系统性偏置仍会影响模板分数。即使某个测试候选更好，也不能看完测试后改称其为事先选定方案。','']
    if 'kitti' in metrics:
        lines+=['## KITTI04：冻结后的真实域检查','',
'KITTI位姿用于航向评分，没有稠密局部光流真值；该片段近直行，必须同时看恒0°基线约0.140°。静止为重复同一真实图像。','',
'| 条件 | 应用方式 | 候选MAE | 正式MAE | 有效帧 |',
'|---|---|---:|---:|---:|']
        for condition,r in metrics['kitti'].items():
            for b,m in r.items():lines.append(f'| {condition} | {b} | {fmt(m.get("candidate_mae_deg"))}° | {fmt(m.get("formal_mae_deg"))}° | {m["valid_frames"]}/{m["frames"]} |')
    lines+=['',f'主运行：`{study.relative_to(ROOT).as_posix()}`','',
'confidence.json保存统一可观测可靠性模型，freeze.json保存测试前的模型SHA256和应用方式，state.json关联所有采集／验收响应。默认脉冲模型入口未切换。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[study.name],
        stimulus_ids=[],input_paths=[study.relative_to(ROOT).as_posix()],input_sha256=file_sha256(study/'confidence.json'),
        notes='Full local reliability calibration study; frozen reserved test; stratified displacement analysis; no GT features.'))
    print('OUTPUT',out)
    print(json.dumps(dict(selected=freeze['selected_application'],local={k:dict(brier=v['brier'],constant_brier=v['constant_probability_brier'],auc=v['predictors']['learned_reliability']['auc_predict_error_le22p5']) for k,v in metrics['local'].items()},
        heading={k:v['aggregate'] for k,v in metrics['heading'].items()},kitti=metrics.get('kitti')),indent=2))

if __name__=='__main__':main()
