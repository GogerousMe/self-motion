"""Render development baseline replay, keeping failed phases."""
import sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from time_interface_acceptance import load
from run_airsim_rotation_baseline import read_rows
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def main():
    parent=Path(sys.argv[1]).resolve();parent.relative_to(ROOT)
    if not load(parent/'completion.json')['complete']:raise ValueError('Incomplete evaluation')
    plan=load(parent/'plan.json');rows=load(parent/'per_condition.json');decision=load(parent/'acceptance.json');neural=load(ROOT/plan['neural_run']/'plan.json');bundle=ROOT/neural['bundle']
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__time_interface_v02_development_replay__v01');out.mkdir(parents=True,exist_ok=False)
    lines=['# 时间接口v02开发基线回放：原补偿与冻结候选','',f'开发检查结果（非独立验收）：**{decision["passed"]}**。参数和阈值在新采集之前冻结；不按新结果调参。中心与当前时刻均评分，当前时刻为实时表现主指标。未接入正常模型入口。','',
    '两版使用同一批神经响应、相同MT模长/可靠性/支持与MSTd，仅补偿时间接口不同。图像旋转和像素尺度是额外图像几何观测；该实验不是仅靠MT估计旋转，也不是跨地图或完整6DoF验证。无效旋转回退原方向，回退和拒绝帧不从候选误差中删除；正式有效率单列。','',
    '| 条件 | 中心MAE 原→新 | 当前MAE 原→新 | 新当前P95 | 正式有效 原→新 | 通过 |','|---|---:|---:|---:|---|---|']
    for r in rows:
        a=r['versions']['reference']['whole'];b=r['versions']['candidate']['whole']
        if r['moving']:lines.append(f'| {r["case"]} | {a["center_candidate_mae_deg"]:.3f}°→{b["center_candidate_mae_deg"]:.3f}° | {a["current_candidate_mae_deg"]:.3f}°→{b["current_candidate_mae_deg"]:.3f}° | {b["current_candidate_p95_deg"]:.3f}° | {a["valid_frames"]}/80→{b["valid_frames"]}/80 | {r["passed"]} |')
        else:lines.append(f'| {r["case"]} | 航向无定义 | 全段误发布{a["false_publications_all"]}→{b["false_publications_all"]}/100 | — | — | {r["passed"]} |')
    lines+=['','## 固定短窗口','', '| 条件 | 事件/锚点/帧 | 中心MAE 原→新 | 当前MAE 原→新 | 新有效率 |','|---|---|---:|---:|---:|']
    for r in rows:
        for a,b in zip(r['versions']['reference']['short'],r['versions']['candidate']['short']):lines.append(f'| {r["case"]} | {b["event"]}/{b["anchor"]}/{b["frames"]} | {a["center_mae_deg"]:.3f}°→{b["center_mae_deg"]:.3f}° | {a["current_mae_deg"]:.3f}°→{b["current_mae_deg"]:.3f}° | {b["valid_fraction"]:.1%} |')
    lines+=['','## 尖峰与恢复','', '| 条件 | 当前最大误差 原→新 | 连续超过5°帧 原→新 | 事件恢复延迟 原→新 |','|---|---:|---:|---|']
    for r in rows:
        if not r['moving']:continue
        a,b=[r['versions'][v] for v in ['reference','candidate']];ar,br=a['current_spikes'],b['current_spikes'];recovery='; '.join(f'{bb["event"]}: {aa["delay_frames"]}→{bb["delay_frames"]}' for aa,bb in zip(a['recovery'],b['recovery']));lines.append(f'| {r["case"]} | {ar["maximum_error_deg"]:.3f}°→{br["maximum_error_deg"]:.3f}° | {ar["maximum_consecutive_over_line"]}→{br["maximum_consecutive_over_line"]} | {recovery} |')
    lines+=['','恢复定义：从旋转变化段结束帧起，首次连续3帧正式有效且当前误差≤2°；找不到恢复记为null并判失败。8帧短窗口包括变化开始后及变化结束后，完整保留；没有按误差重新选窗。纯旋转平移航向无定义，只检查误发布。','',
    '## 未通过的检查','']
    failures=[f'- {r["case"]}: '+', '.join(k for k,v in r['checks'].items() if not v) for r in rows if not r['passed']];lines+=failures or ['各条件检查均通过。'];lines+=[f'\n动态组当前MAE候选/原版比例：{decision["dynamic_current_mae_ratio"]}；≤0.85要求：{decision["dynamic_improvement_passed"]}。观察器要求通过：{decision["observer_passed"]}。','',
    '总判定包含全部检查，不以整段平均代替阶段或尖峰验收；即使总体通过，也需按报告检查剩余误差后再决定正常入口接入。失败则保留冻结版本和本批记录，依照失败窗口定位，不在本批重新调好后宣称独立通过。','']
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,3,figsize=(15,12),constrained_layout=True);moving=[r for r in rows if r['moving']]
    for ax,r in zip(axes.flat,moving):
        name=r['case'];c=next(c for c in neural['cases'] if c['name']==name);truth=read_rows(bundle/c['truth']);ids=np.arange(20,100);ax.plot(ids,[t['expected_heading_deg'] for t in truth[20:]],label='GT current',color='#aa8600');ax.plot(ids,[truth[i-4]['expected_heading_deg'] for i in ids],label='GT center',color='#aa8600',ls=':')
        for version,col in [('reference','#bc5555'),('candidate','#168590')]:
            rr=load(parent/(name+'__'+version+'.json'));ax.plot(ids,[v['candidate_alpha_x_deg'] for v in rr[20:]],color=col,label=version)
        ax.set_title(name,fontsize=9);ax.set_xlabel('Output frame');ax.set_ylabel('Heading / deg');ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(moving):]:ax.set_visible(False)
    axes.flat[0].legend(fontsize=7);fig.savefig(out/'heading_curves.png',dpi=150);plt.close(fig);lines+=['![航向曲线](heading_curves.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for f in ['per_condition.json','acceptance.json','observer_metrics.json','plan.json']:shutil.copy2(parent/f,out/f)
    shutil.copy2(__file__,out/'report_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[parent.name],stimulus_ids=[],input_paths=[parent.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'per_condition.json'),notes='Development-only baseline comparison using predeclared criteria with all short phases/current error/spikes/recovery/false publications; no selective passing or production integration.'));print('OUTPUT',out)
if __name__=='__main__':main()
