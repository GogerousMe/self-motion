"""Summarize estimated-only compensation, explicit added observations and limits."""
import sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_airsim_rotation_baseline import load
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json

def main():
    runs=ROOT/'experiments/validation';first=runs/'20261128_173104__estimated_rotation_mt_scale__numpy_cpu__r01';second=runs/'20261128_173602__estimated_rotation_mt_scale_v02__numpy_cpu__r01';observer=runs/'20261128_170723__image_relative_yaw4_v03__opencv_cpu__r01';rows=load(second/'per_condition.json');select=lambda name,var:next(r for r in rows if r['case']==name and r['variant']==var)
    modelplan=load(runs/'20261127_220344_459__airsim_road090_yaw1_baseline_320x96_f000600__py_rate_cuda__r01/plan.json');assert all(file_sha256(ROOT/k)==h for k,h in {**modelplan['source_hashes'],**modelplan['frozen_weights']}.items())
    obsplan=load(observer/'plan.json');assert file_sha256(ROOT/'tools/prototypes/image_relative_yaw_v03.py')==obsplan['module_sha256']
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__estimated_rotation_mt_heading__v01');out.mkdir(parents=True,exist_ok=False)
    lines=['# 估计旋转约束航向：量纲明确的离线补偿候选','',
      '结论：v02候选在现有六组开发回归中达到混合MAE≤2°、P95≤5°、有效≥76/80，并保持纯平移和静止/纯旋转拒绝。正常模型入口没有替换。该结果不是神经方向型MT独立估计旋转，而是加入冻结图像旋转观察器及额外图像像素尺度后的混合路线。','',
      '## 单位和输入边界','',
      '估计角速度＋内参→旋转像素位移；图像运动→局部像素位移模长；该模长×MT单位方向→带像素单位的局部运动近似；减去旋转位移后，仅取方向并恢复原MT投票模长。原MT模长始终是无量纲强度，未当像素速度使用。实际MT支持、可靠性、evidence和MSTd模板/竞争/参数保持原值，原流程重放候选误差<0.001°且有效性逐帧一致。','图像像素尺度来自320×96相邻帧Farneback及前后向一致性，旋转来自冻结v03的640×192对应点。没有传入GT旋转率、实际相机位姿、深度、速度或运动标签。观察器记录中评分用GT字段在接口白名单处移除。','',
      '## 过程与版本','',
      'v01先完成单位/机制控制，再六组重放：两混合MAE降到约1.87°/1.80°，但左P95=5.249°，纯左旋转误发布稳定1/80、全段2/100，未通过，记录保留。','v02没有调低误差/支持门槛或重训MT，而是补齐接口：短历史至少3个有效估计的因果5端点中位数和敏感度中位数，最多跨2帧观测缺失；没有历史证据时仍回退原方向，不填GT或默认零。图像旋转模型一致且旋转明确时保护平移发布，避免把像素尺度噪声制造为平移。','代价是历史平滑：阶跃测试额外滞后2帧约0.208秒；原4帧观察器本身也为窗口平均。这一设计目前适用于短时近稳态，不能把恒定±1°/s成功扩展为快速变化偏航已验证。','',
      '## 现有六组回归结果','',
      '| 条件 | 原→MT补偿中心候选MAE | 补偿P95 | 当前时刻MAE | 正式有效 | 静止/纯旋转全段误发布 |','|---|---:|---:|---:|---:|---:|']
    names=['static','translation','rotation_ym001','rotation_yp001','translation_rotation_ym001','translation_rotation_yp001']
    for name in names:
        a=select(name,'baseline')['metrics'];b=select(name,'mt_compensated')['metrics']
        if b['translation_heading_defined']:lines.append(f'| {name} | {a["center_candidate_mae_deg"]:.3f}° → {b["center_candidate_mae_deg"]:.3f}° | {b["center_candidate_p95_deg"]:.3f}° | {b["current_candidate_mae_deg"]:.3f}° | {b["valid_frames"]}/80 | 无定义 |')
        else:lines.append(f'| {name} | 无定义 | 无定义 | 无定义 | {b["valid_frames"]}/80 | {b["false_publications_all"]}/100 |')
    lines+=['','固定输出帧0–19预热，20–99评分。表中误差包含全部候选及所有回退/拒绝帧，不把拒绝帧当零误差。所有运动正式80/80，无靠拒绝难帧降低误差。主真值仍固定p−4，不为历史滤波重新挑延迟；当前p时刻误差另列，不能把中心对齐结果当实时无延迟结果。','',
      '## 图像参考分支与贡献边界','',
      '| 条件 | 实际MT方向＋像素尺度补偿 | 图像完整流方向参考补偿 |','|---|---:|---:|']
    for name in ['translation','translation_rotation_ym001','translation_rotation_yp001']:lines.append(f'| {name} | {select(name,"mt_compensated")["metrics"]["center_candidate_mae_deg"]:.3f}° | {select(name,"image_reference")["metrics"]["center_candidate_mae_deg"]:.3f}° |')
    lines+=['','参考分支仅在相同补偿激活区间使用完整图像流方向，仍保留原MT强度/可靠性和MSTd；其结果单独列出，不能包装成MT读出改进。本轮未证明MT分支优于图像参考，尚不把图像通道贡献归给神经模型。','',
      '## 实际应用覆盖与控制','']
    applications=[]
    for name in ['translation','translation_rotation_ym001','translation_rotation_yp001']:
        d=load(second/(name+'__diagnostics.json'))[20:];reasons={r:sum(x['mt_compensated']['reason']==r for x in d) for r in {x['mt_compensated']['reason'] for x in d}};applications.append(dict(case=name,reasons=reasons,applied=sum(x['mt_compensated']['applied'] for x in d),average_replaced_vote_fraction=float(np.mean([x['mt_compensated'].get('replaced_weight_fraction',0) for x in d]))));lines.append(f'- {name}：补偿{applications[-1]["applied"]}/80帧；回退/激活原因{reasons}。')
    control=load(second/'controlled_summary.json');lines+=['',f'18个受控混合场，加入旋转观测0.05°/s、图像尺度5%和方向3°噪声：原MAE {control["baseline_mae"]:.3f}°，补偿MAE {control["candidate_mae"]:.3f}°、P95 {control["candidate_p95"]:.3f}°，有效{control["valid"]}/18。只说明噪声模型下机制可成立，不代表真实尺度观测已普遍可靠。另有缺测/无未来/阶跃滞后及旋转噪声保护单元检查。','',
      '## 当前能说明什么，下一步做什么','',
      '已经得到不用GT旋转的离线候选，支持“可靠旋转观测＋可量纲化运动尺度有助于混合航向”的方向。它是补偿接口原型，不是上次方向型联合模板突然通过，也不是完整自运动或SLAM前端完成。','这些六组已用于开发诊断，v02也是针对接口失败进行的修改，因此结果是开发回归，不能冒充独立真实验收。下一步冻结v03观察器与v02补偿参数，优先用独立输入检验非零初始航向、变化偏航率/转向起停及角加速度，检查新增滞后和回退是否仍可接受；通过后再考虑正常入口接入。新输入仍需保留纯平移和纯旋转对照，评分必须同时报告当前时刻误差。','当前无需上传服务器或重跑V1；所有记录在本机已有图像和MT上完成。若后续按正常入口部署，需要同时提供640图像旋转通路与320神经输入/像素尺度来源，不能只上传旧DAT却暗中依赖原图。','',
      '[v01未通过记录](../../../..'+first.relative_to(ROOT).as_posix()+')','']
    # Use relative artifact links rooted at comparison folder rather than malformed historical absolute paths.
    lines[-2]='v01记录：`'+first.relative_to(ROOT).as_posix()+'`；v02记录：`'+second.relative_to(ROOT).as_posix()+'`。'
    shutil.copy2(second/'heading_curves.png',out/'heading_curves.png');lines+=['![六组航向候选曲线](heading_curves.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');dump_json(out/'application_coverage.json',applications);dump_json(out/'verification.json',dict(frozen_neural_model_unchanged=True,observer_unchanged=True,GT_inference=False,extra_image_pixel_scale_input=True,model_integrated=False,scope='Development regression; no independent real generalization or variable yaw-rate acceptance'));shutil.copy2(__file__,out/'summary_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[first.name,second.name,observer.name],stimulus_ids=[],input_paths=[p.relative_to(ROOT).as_posix() for p in [first,second,observer]],input_sha256=file_sha256(second/'plan.json'),notes='Estimated-only rotation plus extra observed image pixel scale: MT-vs-image reference ablation, causal short-history lag explicit, six development regressions, no normal integration.'));print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
