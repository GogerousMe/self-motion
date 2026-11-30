"""Summarize paired heading effects and local analytic reliability, no fitting."""
import argparse,json,sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load
from inspect_direction_reliability import relation
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    run=args.run if args.run.is_absolute() else ROOT/args.run;protocol=load(run/'protocol.json');summary=load(run/'summary.json')
    if protocol['smoke'] or len(summary)!=36:raise ValueError('full paired scan required')
    angles=protocol['protocol']['headings_deg'];seeds=protocol['protocol']['seeds'];byangle={};all_local=[];groups=[]
    for name,s in summary.items():
        data=np.load(run/name/'local_samples.npz')['values']
        all_local.append(data)
        if s['heading_deg'] is not None:
            keep=(data[:,5]>=3)&(data[:,6]>=.05)&np.isfinite(data[:,11])
            for label,col in [('head_norm',7),('mt_strength',8),('motion_gate_score',9)]:
                if keep.sum()>1:groups.append(dict(seed=s['seed'],heading_deg=s['heading_deg'],predictor=label,**relation(data[keep,col],data[keep,11])))
    for angle in angles:
        cases=[s for s in summary.values() if s['heading_deg']==angle]
        result={}
        for branch in protocol['branches']:
            values=[c['branches'][branch]['candidate_mae_deg'] for c in cases]
            result[branch]=dict(candidate_mae_deg=float(np.mean(values)),seed_mae_deg=values,
                valid_frames=sum(c['branches'][branch]['valid_frames'] for c in cases),frames=sum(c['branches'][branch]['frames'] for c in cases),
                seed_passed_target=sum(c['branches'][branch]['candidate_mae_deg']<=2 and c['branches'][branch]['formal_mae_deg'] is not None and c['branches'][branch]['formal_mae_deg']<=2 and c['branches'][branch]['valid_fraction']>=.95 for c in cases))
        difference=np.array(result['equal_gated']['seed_mae_deg'])-np.array(result['native_gated']['seed_mae_deg'])
        byangle[str(angle)]=dict(branches=result,equal_minus_native_deg=difference.tolist(),equal_better_seeds=int((difference<0).sum()),
            average_equal_minus_native=float(difference.mean()))
    local=np.concatenate(all_local);reliability={}
    for isolation in (3,5):
        keep=(local[:,5]>=isolation)&(local[:,6]>=.05)&np.isfinite(local[:,11])
        reliability[f'isolation{isolation}']={label:relation(local[keep,col],local[keep,11]) for label,col in [('head_norm',7),('mt_strength',8),('motion_gate_score',9)]}
    within={}
    for label in ('head_norm','mt_strength','motion_gate_score'):
        correlations=[g['spearman_score_vs_error'] for g in groups if g['predictor']==label and g['spearman_score_vs_error'] is not None]
        within[label]=dict(median_within_seed_heading_spearman=float(np.median(correlations)),negative_fraction=float((np.array(correlations)<0).mean()))
    static={b:dict(false_published_frames=sum(s['branches'][b]['valid_frames'] for s in summary.values() if s['heading_deg'] is None),
                  evaluation_frames=sum(s['branches'][b]['frames'] for s in summary.values() if s['heading_deg'] is None)) for b in protocol['branches']}
    displacement=[]
    for lo,hi in zip([.05,.125,.25,.5,1,2,4],[.125,.25,.5,1,2,4,1000]):
        keep=(local[:,5]>=3)&(local[:,6]>=lo)&(local[:,6]<hi)&np.isfinite(local[:,11])
        displacement.append(dict(lo_px=lo,hi_px=hi,samples=int(keep.sum()),mae_deg=float(local[keep,11].mean()) if keep.any() else None,
            relations={label:relation(local[keep,col],local[keep,11]) for label,col in [('head_norm',7),('mt_strength',8),('motion_gate_score',9)]} if keep.sum()>1 else {}))
    metrics=dict(by_heading=byangle,local_reliability=reliability,within_conditions=within,static=static,displacement_bins=displacement,
        development_only=True,reserved_holdout_seeds_not_run=[13001,13002,13003],scene_count=3,
        caveat='Point-frame samples are correlated; 3 scenes do not establish universal heading-dependent rules; no strategy selection or confidence fitting.')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__paired_heading_reliability__v01';out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'metrics.json',metrics);dump_json(out/'per_condition_reliability.json',groups)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    branches=['native_gated','equal_gated','reference_gated'];labels=['Current magnitude','Equal voting','Old-strength reference'];colors=['#37669c','#009688','#d69535']
    fig,axes=plt.subplots(1,2,figsize=(13,4.7),layout='constrained')
    for b,label,color in zip(branches,labels,colors):
        axes[0].plot(angles,[byangle[str(a)]['branches'][b]['candidate_mae_deg'] for a in angles],'-o',label=label,color=color,ms=4)
    axes[0].axhline(2,color='gray',ls='--',lw=1,label='Stage target 2 deg');axes[0].set_xlabel('GT camera translation heading (deg)');axes[0].set_ylabel('Mean candidate MAE (deg), 3 scene seeds')
    axes[0].legend(fontsize=8);axes[0].set_title('Same initial world for every heading within each seed')
    matrix=np.array([byangle[str(a)]['equal_minus_native_deg'] for a in angles]).T
    limit=max(abs(matrix.min()),abs(matrix.max()),.1)
    im=axes[1].imshow(matrix,cmap='coolwarm',vmin=-limit,vmax=limit,aspect='auto');axes[1].set_xticks(np.arange(len(angles)),angles);axes[1].set_yticks(range(3),seeds)
    axes[1].set_xlabel('GT heading (deg)');axes[1].set_ylabel('Fresh scene seed');axes[1].set_title('Equal minus magnitude MAE: blue favors equal')
    for i in range(3):
        for j in range(len(angles)):axes[1].text(j,i,f'{matrix[i,j]:+.2f}',ha='center',va='center',fontsize=7)
    fig.colorbar(im,ax=axes[1],label='Paired MAE difference (deg)')
    fig.savefig(out/'heading_scene_interaction.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained');keep=(local[:,5]>=3)&(local[:,6]>=.05)&np.isfinite(local[:,11])
    for ax,(label,col) in zip(axes,[('head_norm',7),('mt_strength',8),('motion_gate_score',9)]):
        values=local[keep,col];error=local[keep,11];edges=np.unique(np.quantile(values,np.linspace(0,1,9)))
        counts=[];means=[];centers=[]
        for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            pick=(values>=lo)&((values<=hi) if j==len(edges)-2 else values<hi)
            if pick.any():centers.append(float(values[pick].mean()));means.append(float(error[pick].mean()));counts.append(int(pick.sum()))
        ax.plot(centers,means,'o-',color='#37669c');ax.set_xlabel(label);ax.set_ylabel('Local GT direction MAE (deg)');ax.grid(alpha=.2)
        for x,y,n in zip(centers,means,counts):ax.annotate(str(n),(x,y),xytext=(2,4),textcoords='offset points',fontsize=7)
    fig.suptitle('Fresh point scenes: fixed 8 quantile bins for display only; no fitted weights')
    fig.savefig(out/'local_reliability.png',dpi=170);plt.close(fig)
    lines=['# 全新配对场景：航向与空间权重、局部可靠性检查','',
'本轮36组输入已完成：11个航向×3个新种子＋3个静止条件，每段60帧、预热20帧。方向、门控和MSTd参数冻结，V1及连续链路在本机NumPy/CPU运行，没有训练权重。它不是脉冲MT测试。','',
'## 为什么必须配对','',
'此前0°来自种子97，±7°来自种子211且含镜像，因此不能把原先策略优劣直接归因为航向。本轮种子12001/12002/12003下的所有航向共享同一初始世界及完全相同的首帧，不重生点，不使用镜像替代独立样本；速度3m/s，相机朝向和帧率不变。点离开视野属于轨迹的真实后果，逐帧可见点及解析流都保留。','',
'## 配对航向结果','',
'下表为每个种子上全部40个评估帧的候选误差，再对三个种子等权平均。包含被拒绝的帧，不通过少发布帧降低误差。“等权较好种子数”直接比较同一种子的两种策略。','',
'| 航向 | 原模长MAE | 等权MAE | 旧强度参照MAE | 等权较好种子数 |',
'|---|---:|---:|---:|---:|']
    for angle in angles:
        r=byangle[str(angle)];b=r['branches'];lines.append(f'| {angle:+g}° | {b["native_gated"]["candidate_mae_deg"]:.3f}° | {b["equal_gated"]["candidate_mae_deg"]:.3f}° | {b["reference_gated"]["candidate_mae_deg"]:.3f}° | {r["equal_better_seeds"]}/3 |')
    lines+=['','## 局部真值与可靠性','',
'局部真值来自持久点的解析投影，不是从模型输出推导，也不是Farneback参考。采样位置在V1中心帧i−4，运动参考是i−5→i−4并锚定在当前点位置。排除边界6px、位移<0.05px及无定义预测；主分析最近其他点≥3px，另报告≥5px敏感性。不是全图每个像素都具有真值，也不能把点周围混合响应认作纯净单点响应。','',
'| 指标 | 与局部误差Spearman | 区分方向误差≤22.5°的AUC |',
'|---|---:|---:|']
    for label,r in reliability['isolation3'].items():lines.append(f'| {label} | {r["spearman_score_vs_error"]:.4f} | {r["auc_predict_error_le22p5"]:.4f} |')
    lines+=['','负相关表示分数越高误差通常越小；AUC约0.5相当于随机排序。按种子／航向和位移分组的结果见metrics.json、per_condition_reliability.json，避免只由条件间难度差异得到全局相关。点×帧样本有时间与空间相关性，不把样本量当作独立场景数量。','',
'## 当前阶段目标','',
'新刺激生成前已在manifest中固定工程目标：每个航向候选MAE≤2°、正式MAE≤2°、有效率≥95%；静止误发布≤5%；局部方向MAE≤22.5°、覆盖率≥95%。这些是工程目标，不是论文通用标准。本轮是诊断，不据此边看结果边调参；保留13001/13002/13003作为后续冻结方案验收种子。','',
'## 不能使用的捷径','',
'不能读取真实航向后选择最有利的权重；部署时没有真实航向。若未来考虑根据估计航向调整权重，必须防止错误模板强化自身，并在未用于选择策略的场景、航向上验证。更优先的是检查可观测的局部速度、纹理和空间一致性，建立方向可靠性，而不是给每个GT角度指定模式。','',
'原始运行：`'+run.relative_to(ROOT).as_posix()+'`','',
'各case/local_samples.npz保存模长、实际MT向量强度、运动门控分数、方向误差、解析位移和点间距；metadata中有列名。summary.json及逐帧estimates.jsonl保留候选和正式输出。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    shutil.copy2(__file__,out/'review_snapshot.py')
    dump_json(out/'provenance.json',dict(run=run.relative_to(ROOT).as_posix(),summary_sha256=file_sha256(run/'summary.json'),
        manifest_sha256=protocol['manifest_sha256'],review_sha256=file_sha256(Path(__file__))))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[run.name],
        stimulus_ids=[Path(protocol['manifest']).parent.name],input_paths=[run.relative_to(ROOT).as_posix()],input_sha256=file_sha256(run/'summary.json'),
        notes='Fresh three-seed paired 11-heading scan plus static; local analytic truth; no weight fitting or GT mode selection.'))
    print('OUTPUT',out)
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':main()
