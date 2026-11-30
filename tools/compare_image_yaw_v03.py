"""Bounded old/new yaw-observer regression comparison, no parameter fitting."""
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
    old=ROOT/'experiments/validation/20261128_163540__image_relative_yaw4__opencv_cpu__r01';new=ROOT/'experiments/validation/20261128_170723__image_relative_yaw4_v03__opencv_cpu__r01';controls=ROOT/'experiments/validation/20261128_170531__image_yaw_v03_controls__opencv_cpu__r01'
    plan=load(new/'plan.json');frozen=load(controls/'freeze.json');assert plan['module_sha256']==frozen['v03_module_sha256'] and plan['config_sha256']==frozen['config_hashes']['v03'];assert plan['criteria']==load(old/'plan.json')['criteria']
    neural=load(ROOT/'experiments/validation/20261127_220344_459__airsim_road090_yaw1_baseline_320x96_f000600__py_rate_cuda__r01/plan.json');assert all(file_sha256(ROOT/k)==h for k,h in {**neural['source_hashes'],**neural['frozen_weights']}.items())
    a={s['case']:s for s in load(old/'per_condition.json')};b=load(new/'per_condition.json');paired=[]
    for s in b:
        name=s['case'];rr=load(old/(name+'__observations.json'));nn=load(new/(name+'__observations.json'));ids=[i for i in range(20,100) if rr[i]['valid'] and nn[i]['valid']]
        paired.append(dict(case=name,frames=ids,common_valid=len(ids),old_mae=float(np.mean([abs(rr[i]['yaw_rate_deg_s']-rr[i]['GT_yaw_rate_deg_s']) for i in ids])),new_mae=float(np.mean([abs(nn[i]['yaw_rate_deg_s']-nn[i]['GT_yaw_rate_deg_s']) for i in ids])),new_missing=[dict(frame=r['frame'],reason=r['reason']) for r in nn[20:] if not r['valid']]))
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__image_yaw_v01_v03_regression__v01');out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'paired_metrics.json',paired);dump_json(out/'verification.json',dict(config_module_frozen_before_regression=True,criteria_unchanged=True,neural_source_config_weights_unchanged=True,GT_inference=False,six_cases_are_regression_not_unseen_real_validation=True,uncertainty_calibrated=False));shutil.copy2(new/'per_condition.json',out/'v03_metrics.json');shutil.copy2(old/'per_condition.json',out/'v01_metrics.json')
    lines=['# 相对旋转观测改进：固定标准下的控制与六组回归','',
      '结论：v03（分区均衡选点＋全体内点几何残差细化）通过本轮独立受控检验及已有六组回归。只改旋转观察器，未接入联合航向，未改V1/MT/MSTd、方向权重或门控。当前估计是过去4帧到当前的相对偏航增量及0.416秒平均角速度，正向右、负向左；不是地图绝对角，也不是逐帧瞬时角速度。','',
      '## 改动与版本选择','',
      '- v02尝试用空间子集多数共识替换主解；独立留出检验有效33/36，P95约0.518°/s，不采用。记录：20261128_170013__image_yaw_v02_controls__opencv_cpu__r01。','- v03在4×3图像分区分别分配角点名额，局部对比度选点；保留双向跟踪、最少点数与6个空间分区要求。没有放宽覆盖或发布标准。','- 旋转／平移混合使用全体RANSAC内点细化旋转和单位平移方向的几何残差，稳健损失与正深度复查防止不合理更新。空间留组差异保留为敏感度，不直接用某个空间子集替换主解。','- 纯旋转仍由旋转模型求解；推理只接收原始640×192图像与内参。没有输入实际位姿、深度、运动标签、速度或GT旋转。','',
      '## 独立受控结果','',
      '新种子66001用于开发检验，66011/66012/66013为新留出。对应点包含集中纹理、两类独立深度分布、0.1像素噪声与5%异常匹配，包含静止、纯平移、左右旋转和混合条件。','',
      '| 组别 | 旧版角速度MAE | v03角速度MAE | 旧→新P95 | 有效：两版 |','|---|---:|---:|---|---|',
      '| 开发控制 | 0.161°/s | 0.015°/s | 0.408 → 0.029°/s | 12/12 |',
      '| 留出控制 | 0.202°/s | 0.009°/s | 0.672 → 0.024°/s | 36/36 |','',
      '控制检验后配置与模块哈希冻结，六组回归计划哈希逐项相同。几何控制不能代替真实图像测试，也不能覆盖所有真实动态遮挡。','',
      '## 已有六组原图回归','',
      '| 条件 | 旧→新角速度MAE | v03 P95 | 旧→新有效 | v03平均角速度 | v03结果 |','|---|---:|---:|---|---:|---|']
    for s in b:
        q=a[s['case']];lines.append(f'| {s["case"]} | {q["rate_mae"]:.3f} → {s["rate_mae"]:.3f}°/s | {s["rate_p95"]:.3f}°/s | {q["valid"]}/80 → {s["valid"]}/80 | {s["mean_estimated_rate"]:+.3f}°/s | {"通过" if s["passed"] else "未通过"} |')
    lines+=['','标准与v01相同：每组MAE≤0.2°/s、P95≤0.5°/s、有效至少76/80；非零旋转符号正确率≥95%。v03全部通过，四个非零旋转组的有效观测符号正确率均100%。误差仅在有效观测上计算，缺测不填0，因此必须同时看覆盖率。','',
      '## 同一批有效帧的配对复核','',
      '| 条件 | 两版共同有效 | 旧→新MAE |','|---|---:|---:|']
    for s in paired:lines.append(f'| {s["case"]} | {s["common_valid"]}/80 | {s["old_mae"]:.3f} → {s["new_mae"]:.3f}°/s |')
    lines+=['','左混合仍有缺测22、38帧，右混合缺测41帧；不是全部观测无缺失。旧左混合23帧的−3.553°/s离群变为约−0.259°/s，仍相对−1°/s有约0.741°/s误差，不能声称逐帧都准确。旧22帧符号错误在新版是缺测，所以不能把符号改善全归于修正；共同有效帧MAE仍下降，说明收益也不只是删帧。','',
      '## 当前出口','',
      '可以把v03作为下一步“估计旋转约束航向”的离线候选，而不是再次重训MT或继续调整本六组阈值。当前只证明该图像旋转观察器通过这组控制和回归，尚未证明旋转约束能改善MSTd航向。此前六组已用于问题发现，是回归而非全新真实留出，外部泛化仍需独立图像序列。','后续保持观察器配置冻结，联合接口只接收估计相对旋转及敏感性，缺测必须显式处理，不能填真值或默认零。需明确度/秒与无量纲模板旋转比例之间的平移尺度/相对深度关系，不能直接互换。最终仍同时检查混合航向改善、纯旋转不误报平移、纯平移保持；当前尚未执行该接入。','四帧窗口是因果时间平均，非瞬时相邻帧测量。分区重算跨度只是未校准敏感度，不应当成概率。原始观察器640×192与神经输入320×96不同。没有估计绝对地图朝向或绝对车速。','']
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(12,9),constrained_layout=True)
    for ax,s in zip(axes.flat,b):
        name=s['case'];rr=load(old/(name+'__observations.json'));nn=load(new/(name+'__observations.json'));ax.plot([r['yaw_rate_deg_s'] if r['valid'] else None for r in rr],label='v01',color='#ba6a61',alpha=.7);ax.plot([r['yaw_rate_deg_s'] if r['valid'] else None for r in nn],label='v03',color='#4d879d');ax.plot([r['GT_yaw_rate_deg_s'] for r in nn],label='GT window avg',color='#b48a00');ax.axvspan(0,19,color='gray',alpha=.15);ax.set_title(name);ax.set_xlabel('Available frame');ax.set_ylabel('Relative yaw rate / deg per s');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.suptitle('Image rotation observer regression / fixed4-frame window, same criteria\nGaps=unavailable, no GT or zero fill; no joint heading integration');fig.savefig(out/'yaw_observer_comparison.png',dpi=170);plt.close(fig)
    lines+=['![六组角速度前后对照](yaw_observer_comparison.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(__file__,out/'comparison_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[old.name,new.name,controls.name],stimulus_ids=[],input_paths=[p.relative_to(ROOT).as_posix() for p in [old,new,controls]],input_sha256=file_sha256(new/'plan.json'),notes='Fixed criteria, frozen v03 image-yaw observer controls and six-case regression, paired valid-frame audit; no joint heading integration or unseen-real generalization claim.'));print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
