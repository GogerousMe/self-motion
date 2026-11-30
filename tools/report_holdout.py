import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_airsim_rotation_baseline import load,read_rows
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json

def crossing(values,sign):
    for i in range(50,91):
        if all(values[j] is not None and values[j]*sign>=.3 for j in range(i,i+3)):return i
    return None

def main():
    runs=ROOT/'experiments/validation';neural=runs/'20261128_205641_354__airsim_road090_yaw_holdout_baseline_320x96_f000900__py_rate_cuda__r01';obs=runs/'20261129_140522__holdout_image_yaw4_v03__opencv_cpu__r01';comp=runs/'20261129_140752__holdout_estimated_rotation_mt_scale_v02__numpy_cpu__r01';plan=load(neural/'plan.json');bundle=ROOT/plan['bundle'];manifest=load(bundle/'manifest.json');contract=manifest['frozen_contract']
    for group in ['neural_files','neural_source_sha256','observer_adapter_sha256']:assert all(file_sha256(ROOT/f)==h for f,h in contract[group].items())
    metrics=load(comp/'per_condition.json');observed=load(obs/'per_condition.json');select=lambda name,var:next(r['metrics'] for r in metrics if r['case']==name and r['variant']==var)
    phase=[];lags=[];verification=[]
    for c in plan['cases']:
        folder=neural/c['name'];report=load(folder/'model_report.json');cfg=load(folder/'model_config.json');profile=load(ROOT/plan['profile']);assert report['complete'] and report['frames']==100 and report['input']['stimulus_sha256']==c['sha256']==file_sha256(bundle/c['dat']);assert file_sha256(bundle/c['truth'])==c['truth_sha256']
        for k in ['mstd_dynamics','mstd_validity','mstd_readout']:assert cfg[k]==profile[k]
        for name in ['model','gate']:assert file_sha256(folder/'readout_artifacts'/(name+'.json'))==cfg['mt_direction_readout'][name+'_sha256']
        assert file_sha256(folder/'readout_artifacts/reliability.json')==cfg['heading_weighting']['model_sha256'];verification.append(c['name'])
        if 'reversal' not in c['name']:continue
        name=c['name'];rows=load(comp/(name+'__mt_compensated.json'));truth=read_rows(bundle/c['truth']);diag=load(comp/(name+'__diagnostics.json'));rr=load(obs/(name+'__observations.json'));raw=[rr[i-2]['yaw_rate_deg_s'] if i>=2 and rr[i-2]['valid'] else None for i in range(100)];filtered=[d['rotation_history_observation'].get('yaw_rate_deg_s') if d.get('rotation_history_observation') and d['rotation_history_observation']['valid'] else None for d in diag];sign=1 if name.endswith('left') else -1;a=crossing(raw,sign);b=crossing(filtered,sign);lags.append(dict(case=name,raw_crossing_output_frame=a,filtered_crossing_output_frame=b,extra_frames=None if a is None or b is None else b-a,extra_seconds=None if a is None or b is None else (b-a)*.104))
        for label,lo,hi in [('start',20,30),('after_start',31,34),('reverse',50,60),('after_reverse',61,64),('stop',80,90),('after_stop',91,94)]:
            ids=list(range(lo,hi+1));moving=c['phase']=='translation_rotation'
            er=[abs(rows[i]['candidate_alpha_x_deg']-truth[max(0,i-4)]['expected_heading_deg']) for i in ids] if moving else None;current=[abs(rows[i]['candidate_alpha_x_deg']-truth[i]['expected_heading_deg']) for i in ids] if moving else None
            phase.append(dict(case=name,window=label,frames=[lo,hi],center_mae=None if er is None else float(np.mean(er)),current_mae=None if current is None else float(np.mean(current)),center_max=None if er is None else max(er),published=sum(rows[i]['bearing_valid'] for i in ids),count=len(ids)))
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__yaw_holdout_frozen_acceptance__v01');out.mkdir(parents=True,exist_ok=False);dump_json(out/'phase_metrics.json',phase);dump_json(out/'transition_lag.json',lags)
    moving=[select(c['name'],'mt_compensated') for c in plan['cases'] if c['phase'] in ['translation','translation_rotation']];centerpass=all(m['center_candidate_mae_deg']<=2 and m['center_candidate_p95_deg']<=5 and m['valid_frames']>=76 for m in moving);currentpass=all(m['current_candidate_mae_deg']<=2 and m['current_candidate_p95_deg']<=5 and m['valid_frames']>=76 for m in moving);lagpass=all(l['extra_frames'] is not None and l['extra_frames']<=3 for l in lags)
    dump_json(out/'acceptance.json',dict(frozen_contract_verified=True,cases=9,center_heading_passed=centerpass,current_heading_passed=currentpass,extra_filter_lag_passed=lagpass,observer_all_passed=all(s['passed'] for s in observed),normal_entry_integrated=False));dump_json(out/'verification.json',dict(per_case_reports_weights_inputs_verified=verification,source_contract_unchanged=True,monitor_indices_finite_and_replay='verified by compensation run',V1_numeric_scan=False));shutil.copy2(comp/'per_condition.json',out/'per_condition.json');shutil.copy2(obs/'per_condition.json',out/'observer_metrics.json');shutil.copy2(comp/'heading_curves.png',out/'heading_curves.png');shutil.copy2(obs/'yaw_rate_curves.png',out/'yaw_rate_curves.png')
    lines=['# 新运动条件留出：冻结观察器与补偿候选验收','',
      '结论：旋转观测与延迟中心航向的整段汇总达到检查线，但两组反向混合的当前时刻MAE超出2°；反向后61–64帧的中心误差仍约5.39°/4.16°，动态阶段不够稳，因此本轮不能宣布整体通过，暂不接入正常入口。所有算法/配置/权重匹配采集前冻结合同，未按本批调参。九组900帧输入、模型报告、保存权重和MT监视器/重放核验通过；未做V1全数值扫描。','',
      '| 条件 | 无补偿→补偿中心MAE | 补偿P95 | 当前时刻MAE | 当前P95 | 正式有效 | 全段误发布 |','|---|---:|---:|---:|---:|---:|---:|']
    fmt=lambda v:'无定义' if v is None else f'{v:.3f}°'
    for c in plan['cases']:
        a=select(c['name'],'baseline');b=select(c['name'],'mt_compensated');lines.append(f'| {c["name"]} | {fmt(a["center_candidate_mae_deg"])} → {fmt(b["center_candidate_mae_deg"])} | {fmt(b.get("center_candidate_p95_deg"))} | {fmt(b["current_candidate_mae_deg"])} | {fmt(b.get("current_candidate_p95_deg"))} | {b["valid_frames"]}/80 | {b.get("false_publications_all","无定义")} |')
    lines+=['','所有有平移组80/80正式有效，静止及两组变化纯旋转均0/100误发布。主评分包含所有输出及回退帧，0–19仅预热，20–99全部评分；未删启动/反向/停止，未移动GT曲线找最优时延。±7°纯平移与两组非零混合保持对恒0°参照报告，数值在原始per_condition.json。','',
      '## 旋转观测','', '| 条件 | MAE/°每秒 | P95/°每秒 | 有效 |','|---|---:|---:|---:|']
    for s in observed:lines.append(f'| {s["case"]} | {s["rate_mae"]:.3f} | {s["rate_p95"]:.3f} | {s["valid"]}/80 |')
    lines+=['','符号仅在窗口GT绝对值≥0.3°/s评分，零附近帧仍计入误差和覆盖。观察器全组通过，不等于补偿接口无延迟或当前航向通过。','', '## 变化阶段','', '| 条件 | 阶段 | 中心MAE | 当前MAE | 中心最大误差 | 发布 |','|---|---|---:|---:|---:|---:|']
    for p in phase:
        if p['center_mae'] is not None:lines.append(f'| {p["case"]} | {p["window"]} {p["frames"]} | {fmt(p["center_mae"])} | {fmt(p["current_mae"])} | {fmt(p["center_max"])} | {p["published"]}/{p["count"]} |')
    lines+=['','## 历史滤波额外反向滞后','', '| 条件 | 未滤波首次可靠切换帧 | 滤波后切换帧 | 额外帧数 |','|---|---:|---:|---:|']
    for l in lags:lines.append(f'| {l["case"]} | {l["raw_crossing_output_frame"]} | {l["filtered_crossing_output_frame"]} | {l["extra_frames"]} |')
    lines+=['','比较同样可用时刻的估计角速度，方向切换需进入新符号、幅度≥0.3°/s连续3帧；额外≤3帧目标。该指标不是整条V1–MT–MSTd对物理当前时刻的总延迟，不能用它达标抵消当前航向误差失败。','',
      '## 解释与下一步','',
      '此次新条件支持补偿收益可延续到非零初始航向及变化偏航：混合中心误差均明显降低，纯平移和纯旋转拒绝保持。但当前输出相对当前运动仍有偏差，反向后的阶段误差须与图像尺度、观察器历史和V1时间中心一起看。不能只凭整体MAE归因某一模块。','建议保留冻结候选及本批失败记录，下一个开发范围只限时间接口/当前状态读出：用本批逐帧记录分解V1中心延迟、旋转历史延迟与像素尺度对齐，先量化各项影响，不重训MT、不降低有效性门槛，也不使用未来帧或真值旋转修补推理。若开发修复，另设独立验收；不在本批上调好后再称留出通过。','补偿使用图像估计旋转及额外图像像素位移模长，MT保留原投票幅度/可靠性，图像参考分支单列在per_condition.json，不能把图像通道收益归为神经模型单独贡献。当前同地图新运动条件，不是跨地图、真实转弯、绝对车速或完整6DoF/SLAM验证。','', '![九组航向曲线](heading_curves.png)','', '![九组角速度观测](yaw_rate_curves.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(__file__,out/'summary_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[neural.name,obs.name,comp.name],stimulus_ids=[c['stimulus_id'] for c in plan['cases']],input_paths=[p.relative_to(ROOT).as_posix() for p in [neural,obs,comp]],input_sha256=file_sha256(neural/'plan.json'),notes='Frozen nine-motion holdout: separate center/current heading, all phase windows and extra filter crossing lag; no retuning, no normal entry integration.'));print('OUTPUT',out);print('LAGS',lags);print('PHASE',phase)

if __name__=='__main__':main()
