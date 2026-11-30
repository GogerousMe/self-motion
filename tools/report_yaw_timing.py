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
    parent=ROOT/'experiments/validation/20261129_141645__yaw_timing_factorial__numpy_cpu__r01';rows=load(parent/'per_condition.json');phase=load(parent/'phase_metrics.json');select=lambda name,key:next(x for x in rows if x['case']==name and x['variant']==key);ps=lambda name,key:next(x for x in phase if x['case']==name and x['variant']==key and x['window']=='after_reverse')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__yaw_timing_localization__v01');out.mkdir(parents=True,exist_ok=False)
    labels={'h1_r0_s0':'原补偿接口','h0_r0_s0':'仅关闭额外历史','h1_r1_s0':'仅旋转区间匹配','h1_r0_s1':'仅对称瞬时接口','h0_r0_s1':'关闭历史＋对称瞬时接口','h0_r1_s1':'关闭历史＋区间旋转＋对称尺度'}
    lines=['# 反向航向误差：固定时间接口因子定位','',
      '结论：已确认额外旋转历史滤波的滞后是反向误差的重要贡献；单帧像素尺度与旋转量的时间匹配也有影响。MSTd时间竞争在本组比较中不是主要新增误差来源。下一次开发只处理旋转/像素尺度的时间接口，不重训MT或改MSTd门槛。左侧仍有未解释残差，不能把时间接口说成唯一根因。','',
      '## 对照范围与可复现性','',
      '预先固定2×2×2组合：有/无原5端点中位数历史、中心旋转率/对应c→c+1区间平均估计率、前向像素尺度/对称瞬时接口。对称分支使用从同一中心图像c出发的前后向位移差除2，并使用对应瞬时旋转投影；它同时改变尺度时刻和一致的投影近似，不能把收益严格拆成单独某一数值项。所有图像和观察均在当前输出p之前已可用，未使用未来帧或GT搜索最佳延迟。','所有原参数、支持、模长、可靠性、MSTd与阈值保持，原接口h1_r0_s0逐帧重放候选误差<1e-6°。真值只评分。关闭历史时缺失观测仍回退原方向，不填真值或零。该批已经验收失败，现在是开发诊断，不重新称独立留出通过。','',
      '## 反向后61–64帧（中心GT，未移曲线）','',
      '| 接口 | 左混合MAE | 右混合MAE |','|---|---:|---:|']
    for key,label in labels.items():lines.append(f'| {label} | {ps("mixed_reversal_left",key)["center_mae"]:.3f}° | {ps("mixed_reversal_right",key)["center_mae"]:.3f}° |')
    lines+=['','原接口的瞬时模板/时间竞争后MAE分别：左约5.382°/5.393°，右4.177°/4.162°。关闭历史后仍如此接近，说明不能把本阶段大误差主要归为MSTd保留旧峰。','',
      '## 全部80评分帧的代价与收益','',
      '| 条件 | 原接口中心MAE | 关闭历史中心MAE | 关闭历史＋对称中心MAE | 原当前MAE | 关闭历史＋对称当前MAE |','|---|---:|---:|---:|---:|---:|']
    for name in ['mixed_hm007_yp050','mixed_hp007_ym050','mixed_reversal_left','mixed_reversal_right']:
        a=select(name,'h1_r0_s0')['metrics'];b=select(name,'h0_r0_s0')['metrics'];c=select(name,'h0_r0_s1')['metrics'];lines.append(f'| {name} | {a["center_candidate_mae_deg"]:.3f}° | {b["center_candidate_mae_deg"]:.3f}° | {c["center_candidate_mae_deg"]:.3f}° | {a["current_candidate_mae_deg"]:.3f}° | {c["current_candidate_mae_deg"]:.3f}° |')
    lines+=['','关闭历史会使恒定偏航中心误差约1.408°→1.600°、1.736°→1.896°，说明中位数在稳态有去噪价值，不能简单删除后宣布所有条件都改善。对称接口能缓解部分损失。','',
      '## 明确回答','',
      '1. 已定位的贡献：旋转历史中位数没有将估计时间与MT/像素尺度的有效时刻充分对齐，变化阶段引入明显偏差；前向尺度相对中心的半帧时刻及有限位移近似也有贡献。','2. 可以解释：旋转观察器本身过线、整段中心平均过线，但反向后短窗口误差大；这不必由MT读出重新退化或MSTd竞争故障来解释。','3. 未排除：左反向后在关闭历史＋对称接口下仍约3.08°，继续使用区间旋转的另一组合约2.70°，均不能称该阶段完全恢复。V1/MT真实时空支持、图像尺度估计误差与局部方向残差尚未独立分解。本对照没有证明整个V1时间中心固定偏移错误。','4. 下一次只修改旋转约束补偿的时间接口：为旋转观测和像素尺度携带明确的有效时间/窗口；保留稳态去噪，变化阶段采用有因果性和不确定性标记的时刻匹配，像素尺度使用与目标时刻一致的估计。先在独立开发轨迹（匀速、加速、反向和观测缺失）验证噪声/延迟取舍，再冻结后另设新验收。正常模型、权重和原MSTd继续冻结。','',
      '不把本批中最有利组合直接部署，也不通过重新定义GT时间让错误消失。保留当前时刻MAE/P95、变化阶段窗口、纯平移/纯旋转回归与所有回退帧；后续验收仍要求混合误差、误发布和有效率同时达标。','', '完整八组合及阶段指标见源实验：`'+parent.relative_to(ROOT).as_posix()+'`。','']
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,8),constrained_layout=True)
    for ax,name in zip(axes,['mixed_reversal_left','mixed_reversal_right']):
        for key,col in [('h1_r0_s0','#b86158'),('h0_r0_s0','#5a87b4'),('h0_r0_s1','#4d9770')]:
            rr=load(parent/(name+'__'+key+'.json'));ax.plot([r['candidate_alpha_x_deg'] for r in rr],label=key,color=col)
        # Read scoring truth from the immutable original bundle, never modify it.
        plan=load(ROOT/'experiments/validation/20261128_205641_354__airsim_road090_yaw_holdout_baseline_320x96_f000900__py_rate_cuda__r01/plan.json');c=next(x for x in plan['cases'] if x['name']==name);truth=[__import__('json').loads(s) for s in (ROOT/plan['bundle']/c['truth']).read_text().splitlines()];ax.plot([truth[max(0,i-4)]['expected_heading_deg'] for i in range(100)],color='#b48c00',label='GT center (fixed)');ax.axvspan(61,64,color='gray',alpha=.18);ax.set_title(name);ax.set_xlabel('Output frame');ax.set_ylabel('Heading / deg');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Fixed timing diagnosis / no GT time shift or production changes\nh1r0s0=original, h0r0s0=no extra history, h0r0s1=no history+symmetric interface');fig.savefig(out/'timing_curves.png',dpi=170);plt.close(fig);lines+=['![固定时间接口对照](timing_curves.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(parent/'per_condition.json',out/'per_condition.json');shutil.copy2(parent/'phase_metrics.json',out/'phase_metrics.json');shutil.copy2(parent/'replay_verification.json',out/'replay_verification.json');shutil.copy2(__file__,out/'summary_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[parent.name],stimulus_ids=[],input_paths=[parent.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'per_condition.json'),notes='Timing contribution localized by predefined factorial; median history tradeoff, symmetric time interface and instant/temporal comparison; no production fix or independent acceptance claim.'));print('OUTPUT',out)

if __name__=='__main__':main()
