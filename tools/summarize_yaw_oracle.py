"""Synthesize bounded conclusions from restricted and rigid-hypothesis diagnostics."""
import sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_airsim_rotation_baseline import load
from run_mt_spatial_controls import register_run
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256

def main():
    base=ROOT/'outputs/comparisons/airsim';subset=base/'20261128_153009__yaw1_geometry_oracle__v01';hyp=base/'20261128_153256__yaw1_geometry_oracle__v01';a=load(subset/'per_condition.json');b=load(hyp/'per_condition.json')
    assert load(subset/'completion.json')['validated_subset'] and load(hyp/'completion.json')['static_scene_hypothesis']
    select=lambda rows,case,variant:next(r for r in rows if r['case']==case and r['variant']==variant)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=base/(stamp+'__yaw1_oracle_decision__v01');out.mkdir(parents=True,exist_ok=False)
    lines=['# 旋转混合航向失败：本轮定位结论','',
      '结论：已经确认一个独立的表示/处理瓶颈——当前纯平移MSTd模板直接读取混合方向场时，不能保证恢复真实平移航向。即使方向来自静态刚体几何公式，仍明显偏；同一MSTd接收去掉旋转成分的方向后，在本数学反事实中恢复到约1°以内。下一步应研究旋转分离，而非继续把问题全部归给MT方向读出或时间竞争。','',
      '## 两层证据，范围不能混淆','',
      '第一层：保留原几何/光度检查标准。20个检查间隔中2个亮度残差中位数分别11/255、13/255，未达到≤10/255，因此全区域核验未通过，没有降低阈值或宣布全图真值成立。随后仅在深度/可见性/亮度一致的子集替换方向，覆盖约35%投票权重；未替换处保留实际MT。','',
      '| 条件 | 原方向MAE | 子集理想混合方向 | 子集移除旋转方向 | 替换权重 |','|---|---:|---:|---:|---:|']
    cases=['translation_rotation_ym001','translation_rotation_yp001'];labels=['平移＋左旋转','平移＋右旋转']
    for name,label in zip(cases,labels):
        rows=[select(a,name,v) for v in ['actual','ideal_mixed','rotation_removed']]
        lines.append(f'| {label} | {rows[0]["metrics"]["center_candidate_mae_deg"]:.3f}° | {rows[1]["metrics"]["center_candidate_mae_deg"]:.3f}° | {rows[2]["metrics"]["center_candidate_mae_deg"]:.3f}° | {rows[2]["mean_replaced_vote_weight"]:.1%} |')
    lines+=['','子集去旋转有约1°改善，但其余约65%权重仍保留实际混合方向，因此既不能宣称全部恢复，也不能据此判定旋转处理无效。','',
      '第二层：明确标注的静态刚体场景数学反事实。假设0.2–200m有限深度点全部静止，以实际相机运动生成解析混合方向；不把它叫真实图像的全图光流真值。覆盖约96%原投票权重，无有效深度处仍保留原方向。所有变体使用同一位置，保留实际MT模长、可靠性、原支持/evidence及MSTd配置，只替换方向。','',
      '| 条件 | 原MT方向MAE | 数学理想混合方向MAE | 数学去旋转方向MAE | 正式有效：三组 | 替换权重 |','|---|---:|---:|---:|---|---:|']
    for name,label in zip(cases,labels):
        rows=[select(b,name,v) for v in ['actual','ideal_mixed','rotation_removed']]
        lines.append(f'| {label} | {rows[0]["metrics"]["center_candidate_mae_deg"]:.3f}° | {rows[1]["metrics"]["center_candidate_mae_deg"]:.3f}° | {rows[2]["metrics"]["center_candidate_mae_deg"]:.3f}° | '+', '.join(str(r['metrics']['valid_frames'])+'/80' for r in rows)+f' | {rows[2]["mean_replaced_vote_weight"]:.1%} |')
    lines+=['','主评分固定p−4中心，前20帧预热，后80帧所有候选评分。不是通过删掉困难帧取得低误差。纯平移控制中，解析方向使误差0.442°→0.124°，有效80/80。原场NumPy重放与保存CUDA候选最大差约0.0000273°，有效性逐帧相同，说明此次对照没有换掉MSTd流程。','',
      '## 逐项回答','',
      '1. 最早明确错误：上一轮已经在“实际MT输入→MSTd瞬时纯平移模板读出”观察到约5°错误，时间竞争前后只差约0.018°。本轮进一步证明，在这里输入数学理想混合方向，仍会明显偏；说明这个架构对混合运动存在独立限制。','2. 可以解释：混合组即使有较强MT活动、几何支持通过，也能发布错误航向；现有判据是模式支持检查，不是对平移/旋转分离是否正确的证明。纯旋转被拒绝并不意味着混合旋转已被补偿。','3. 已排除/未确定：排除本轮主要由文件不完整、重放流程改变、仅时间竞争/固定延迟导致大偏差的解释。尚未排除真实MT局部误差、动态/阴影区域、低分辨率和可靠性权重的额外影响，不能认定真实误差全由模板导致。原困难地面失败单独保留。','4. 下一次只改的模块：新增可关闭的“图像旋转稳定预处理”研究入口，原V1滤波、MT方向读出/权重、MSTd及门控先冻结，保留未稳定原图对照。先验证从图像估计旋转的可行性，再运行冻结神经模型；实际推理不能用GT位姿/深度/旋转率。不能把无量纲MT模长当像素速度直接减去旋转流。','',
      '## 下一步的有限验收范围','',
      '先复用这六组图像，不新采集整批。图像估计旋转与GT只作离线对比，检查双向符号、逐帧误差、有效覆盖及纯平移时误估旋转；若估计不足，先停在该模块，不用GT假装实现。稳定图像进入原模型后，MSTd航向必须根据估计旋转变换回当前相机坐标，不能仍拿稳定坐标输出直接对当前相机真值。固定时延/完整候选评分并同时报告当前时刻误差。目标：两混合组MAE≤2°、P95≤5°、正式≥76/80；纯平移回归及静止/纯旋转拒绝保持。','本轮没有开发或部署旋转估计/稳定模块，没有改变正式模型，本次oracle结果不是产品精度。数学结果提供了开发优先级依据，尚不保证仅方向信息就足够估计旋转或新模块一定通过。','',
      '[受限子集详细报告](../'+subset.name+'/REPORT.md) · [静态刚体假设详细报告](../'+hyp.name+'/REPORT.md)','']
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    variants=['actual','ideal_mixed','rotation_removed'];x=np.arange(3)
    for ax,name,title in zip(axes,cases,['Translation + left yaw','Translation + right yaw']):
        ax.bar(x,[select(b,name,v)['metrics']['center_candidate_mae_deg'] for v in variants],color=['#c65b53','#668ab7','#569a6c']);ax.axhline(2,color='gray',ls='--',label='2deg target');ax.set_xticks(x,['Actual MT','Rigid mixed\nhypothesis','Rotation removed\nhypothesis']);ax.set_ylabel('All-candidate center MAE / deg');ax.set_title(title);ax.set_ylim(0,7.2);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend()
    fig.suptitle('Offline mathematical counterfactual / same observed support, amplitudes, weights and MSTd\nNot full-image local GT certification or a deployed rotation estimator');fig.savefig(out/'oracle_decision.png',dpi=170);plt.close(fig)
    lines+=['![数学反事实结果](oracle_decision.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');dump_json(out/'evidence_scope.json',dict(full_geometry_gate_passed=False,restricted_subset_weight_fraction_approx=.35,rigid_scene_hypothesis_weight_fraction_approx=.96,model_modified=False,real_image_local_GT_fully_certified=False));shutil.copy2(__file__,out/'summary_snapshot.py')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[subset.name,hyp.name],stimulus_ids=[],input_paths=[subset.relative_to(ROOT).as_posix(),hyp.relative_to(ROOT).as_posix()],input_sha256=file_sha256(hyp/'per_condition.json'),notes='Bounded yaw oracle conclusion: restricted observed subset separated from rigid-scene mathematical hypothesis; no whole-image local GT or deployed model claim.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
