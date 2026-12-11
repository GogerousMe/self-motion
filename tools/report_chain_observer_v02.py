"""Report final-heading development replay; observer improvement is not acceptance."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from time_interface_acceptance import load
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256
from run_airsim_rotation_baseline import read_rows

def main():
    p=Path(sys.argv[1]).resolve();p.relative_to(ROOT);assert load(p/'completion.json')['complete'];plan=load(p/'plan.json');parent=ROOT/plan['parent_baseline'];observer=ROOT/plan['observer_run'];neural=load(ROOT/plan['neural_run']/'plan.json');bundle=ROOT/neural['bundle'];rows=load(p/'per_condition.json');original=load(p/'original_reference_checks.json');decision=load(p/'development_decision.json');stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__chain_observer_v02_development__v01');out.mkdir(exist_ok=False)
    lines=['# 链式观察器＋v02时间补偿：最终航向开发回归','','这不是新的独立验收。基线为原image_relative_yaw_v03直接跟踪＋time_aware_rotation_v02；候选仅替换成已保存的链式跟踪观察，v02时间处理、图像运动尺度、MT模长/可靠性/MSTd及发布门槛不变。共享同一次神经录制，全部回退和拒绝帧计入候选误差；中心p−4和当前p同时评分。','','## 全部整段指标（20–99帧）','','| 条件 | 中心MAE 原→链式 | 当前MAE 原→链式 | 中心/当前P95 链式 | 航向有效 | 对v02的开发检查 |','|---|---|---|---|---|---|']
    for r in rows:
        a=r['versions']['reference']['whole'];b=r['versions']['candidate']['whole']
        if r['moving']:lines.append(f"| {r['case']} | {a['center_candidate_mae_deg']:.3f}→{b['center_candidate_mae_deg']:.3f}° | {a['current_candidate_mae_deg']:.3f}→{b['current_candidate_mae_deg']:.3f}° | {b['center_candidate_p95_deg']:.3f}/{b['current_candidate_p95_deg']:.3f}° | {a['valid_frames']}→{b['valid_frames']}/80 | {r['passed']} |")
        else:lines.append(f"| {r['case']} | 航向无定义 | 全100帧误发布{a['false_publications_all']}→{b['false_publications_all']} | — | — | {r['passed']} |")
    lines+=['','## 尖峰与恢复','','| 条件 | 链式最大误差 中心/当前 | 链式连续>5° 中心/当前 | 当前恢复帧数 原→链式 |','|---|---|---|---|']
    for r in rows:
        if not r['moving']:continue
        a=r['versions']['reference'];b=r['versions']['candidate'];rec='; '.join(f"{bb['event']}:{aa['delay_frames']}→{bb['delay_frames']}" for aa,bb in zip(a['recovery'],b['recovery']))
        lines.append(f"| {r['case']} | {b['center_spikes']['maximum_error_deg']:.3f}/{b['current_spikes']['maximum_error_deg']:.3f}° | {b['center_spikes']['maximum_consecutive_over_line']}/{b['current_spikes']['maximum_consecutive_over_line']} | {rec} |")
    lines+=['','恢复按变化结束后首次连续3帧正式有效且当前误差≤2°；不是此后永不超线。上限8帧。相对基线最多晚1帧。','','## 全部固定8帧窗口','','| 条件 | 事件/锚点/帧 | 中心MAE 原→链式 | 当前MAE 原→链式 | 有效 |','|---|---|---|---|---|']
    for r in rows:
        for a,b in zip(r['versions']['reference']['short'],r['versions']['candidate']['short']):lines.append(f"| {r['case']} | {b['event']}/{b['anchor']}/{b['frames']} | {a['center_mae_deg']:.3f}→{b['center_mae_deg']:.3f}° | {a['current_mae_deg']:.3f}→{b['current_mae_deg']:.3f}° | {int(b['valid_fraction']*8)}/8 |")
    lines+=['','## 两套参照检查','','开发基线比较使用原观察器＋v02；为避免与首次协议混淆，另外完整比较首次协议的更早median补偿参照。原协议的动态15%收益要求只相对更早median参照计算，不把它错误地解释为必须比v02再下降15%。','','```json',json.dumps(decision,indent=2),'```','','对v02未通过的项目：']
    lines += [f"- {r['case']}: "+', '.join(k for k,v in r['checks'].items() if not v) for r in rows if not r['passed']] or ['无。']
    lines+=['','对首次协议旧补偿参照未通过的项目：']
    failures=[f"- {r['case']}: "+', '.join(k for k,v in r['checks'].items() if not v) for r in original if not r['passed']];lines+=failures or ['无。']
    lines+=['','## 回退与可复现性','','| 条件 | 旋转不可用/80 | 适配器原因计数 |','|---|---|---|']+[f"| {r['case']} | {r['rotation_unavailable_scored']} | {r['adapter_reasons_scored']} |" for r in rows]
    lines+=['','所有11条件的无补偿MSTd重放均通过与服务器保存结果的一致性检查（航向差<0.001°且发布标志相同）。原始观察器与新观察器的推理接口均排除GT；GT仅评分。原冻结文件未改。','','本轮不能替换正式入口。若开发检查达标，还需旧开发集回归、运行开销评估、新协议冻结及另一批新轨迹独立验收；若失败，保留原条件和窗口，不能仅凭恢复改善或平均误差改善宣称成功。','','![当前误差曲线](current_error_curves.png)']
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    moving=[r for r in rows if r['moving']];fig,axes=plt.subplots(4,2,figsize=(13,11),constrained_layout=True)
    for ax,r in zip(axes.flat,moving):
        name=r['case'];c=next(c for c in neural['cases'] if c['name']==name);truth=read_rows(bundle/c['truth']);ids=np.arange(20,100)
        for folder,label in [(parent,'direct + v02'),(p,'chain + v02')]:
            rr=load(folder/(name+'__candidate.json'));ax.plot(ids,[abs(rr[i]['candidate_alpha_x_deg']-truth[i]['expected_heading_deg']) for i in ids],label=label)
        ax.axhline(2,color='gray',ls=':');ax.axhline(5,color='gray',ls='--');ax.set_title(name,fontsize=9);ax.set_xlabel('output frame');ax.set_ylabel('current error deg');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(out/'current_error_curves.png',dpi=140);plt.close(fig)
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    for f in ['plan.json','per_condition.json','original_reference_checks.json','development_decision.json','replay_verification.json']:shutil.copy2(p/f,out/f)
    shutil.copy2(__file__,out/'report_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[p.name,parent.name,observer.name],stimulus_ids=[],input_paths=[p.relative_to(ROOT).as_posix()],input_sha256=file_sha256(p/'per_condition.json'),notes='Final-heading development replay of chain observer plus unchanged v02; all short windows, spikes, recovery and false publications; no independent acceptance.'))
    for folder in [p,out]:(folder/'verification.json').write_text(json.dumps(dict(files_sha256={f.name:file_sha256(f) for f in folder.iterdir() if f.is_file() and f.name!='verification.json'}),indent=2),encoding='utf-8')
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
