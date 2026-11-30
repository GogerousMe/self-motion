import sys,argparse,shutil,csv
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_residual_entry_controls import load
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_steady_translation_scope import recorded
from mstd.localization import sample_field
BRANCHES=['old_gate','no_gate_old_weight','no_gate_new_weight']
def diagnostics(run,items):
    oldroot=ROOT/'experiments/validation/20261124_134836_096__no_gate_controls_80x80_f000480__py_rate_cpu__r01';result=[]
    for s in items:
        if s['case']['static'] or s['case']['scene']!='ground':continue
        name=s['case']['name'];a=np.load(oldroot/name/'no_gate/local_samples.npz')['values'];branches={}
        for b,folder in [('old',oldroot/name/'no_gate'),('new',run/name)]:
            prob=recorded(folder,'heading_weighting_confidence');v=recorded(folder,'heading_weighting_vectors');pred=[];unknown=[]
            for i in range(20,40):
                take=a[:,0]==i;xy=a[take,1:3];pred.extend(sample_field(prob[i],xy));known=np.zeros(prob.shape[1:],bool);q=np.rint(xy).astype(int);known[q[:,1],q[:,0]]=True;mass=np.linalg.norm(v[i],axis=0);unknown.append(float(mass[~known].sum()/max(mass.sum(),1e-12)))
            p=np.asarray(pred);target=a[:,10]<=22.5;branches[b]=dict(brier_on_current_GT_defined=float(np.mean((p-target)**2)),mean_probability_correct=float(p[target].mean()),mean_probability_wrong=float(p[~target].mean()),GT_undefined_vote_mass_fraction=float(np.mean(unknown)))
            prob._mmap.close();v._mmap.close()
        result.append(dict(heading=s['case']['heading_deg'],branches=branches,scope='offline only; GT-undefined means unscored, not necessarily wrong; no runtime GT mask'))
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run;assert load(run/'completion.json')['complete'];plan=load(run/'plan.json');assert all(file_sha256(ROOT/f)==h for f,h in plan['frozen'].items());items=load(run/'summary.json');moving=[s for s in items if not s['case']['static']];static=[s for s in items if s['case']['static']]
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__corrected_reliability_controls__v01';out.mkdir(parents=True,exist_ok=False)
    agg={b:dict(candidate_mae=float(np.mean([s['branches'][b]['candidate_mae_deg'] for s in moving])),valid=sum(s['branches'][b]['valid_frames'] for s in moving),moving_frames=180,static_false=sum(s['static_false_all'][b] for s in static),static_frames=120) for b in BRANCHES};dump_json(out/'aggregate.json',agg);dump_json(out/'full_metrics.json',items)
    diag=diagnostics(run,items);dump_json(out/'ground_weight_diagnostics.json',diag)
    rows=[]
    for s in items:
        for b in BRANCHES:rows.append(dict(scene=s['case']['scene'],heading=s['case']['heading_deg'],static=s['case']['static'],branch=b,**s['branches'][b]))
    with (out/'per_condition.csv').open('x',encoding='utf-8-sig',newline='') as f:
        keys=sorted(set().union(*(r.keys() for r in rows)));w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    lines=['# 新版方向可靠性软投票：三版同V1对照','',f'运行：{run.name}。训练已在2026-11-24完成；本轮2026-11-25继续验证。','',
       '仅方向可靠性权重更新，完整无门控MT向量与上轮逐像素完全一致。V1、新版方向读出、原模长配方、MSTd模板/动力学/有效性阈值冻结。全部GT只用于离线监督及评分，推理不接收GT、航向、速度、深度、坐标或分区标签。邻域关系仅作可靠性特征，不平滑方向，不修改实际支持或证据覆盖。',
       '训练种子12001/12002、校准14001/14002，各90个移动条件，覆盖平面/地面/点、1.5/3/6m/s及−15/−7/0/+7/+15°。单一固定logistic、ridge0.01，无置信度硬阈值，以概率×原模长投票。校准只报告，不按航向调参；13001/13002/13003、KITTI不参与拟合。',
       '标签为当前冻结方向误差≤22.5°，静止方向无定义未作为正确性标签。图像边界与场景内部边界纳入训练几何支持；不为背景未知区伪造GT，向这些区域泛化仍未证明。',
       '本轮80×80/50ms，seed13001、3m/s、零旋转，每组40帧、20帧预热，主评分20–39。该种子在项目中已被观察，不能称全新盲测。本轮NumPy CPU，CUDA未复核。','',
       '| 场景 | 航向 | 原门控+旧权重候选MAE | 无门控+旧权重候选MAE | 无门控+新权重候选MAE | 正式有效：原/无门控旧/无门控新 |','|---|---:|---:|---:|---:|---|']
    for s in moving:
        vals=[s['branches'][b] for b in BRANCHES];lines.append(f'| {s["case"]["scene"]} | {s["case"]["heading_deg"]}° | '+ ' | '.join(f'{v["candidate_mae_deg"]:.2f}°' for v in vals)+ ' | '+ '/'.join(str(v['valid_frames']) for v in vals)+'/20 |')
    lines+=['','候选MAE包含所有20个评分帧，正式无效不当0°；正式MAE及共同有效帧误差见JSON/CSV，不用拒绝困难帧制造精度改善。','', '## 汇总','']
    for b,m in agg.items():lines.append(f'- {b}：九条件平均候选MAE {m["candidate_mae"]:.3f}°，正式有效{m["valid"]}/180；三个静止组全120帧误发布{m["static_false"]}。')
    ground=[s for s in moving if s['case']['scene']=='ground'];pass_ground=all(s['branches']['no_gate_new_weight']['candidate_mae_deg']<=s['branches']['old_gate']['candidate_mae_deg'] and s['branches']['no_gate_new_weight']['valid_frames']>=19 for s in ground)
    verdict=dict(ground_three_all_no_worse_than_original_and_coverage95=pass_ground,static_zero=agg['no_gate_new_weight']['static_false']==0,native_vector_max_delta=max(s['native_vector_max_delta'] for s in items),promoted=False,fresh_seed_acceptance_not_run=True)
    dump_json(out/'verdict.json',verdict)
    lines+=['','## 权重落点检查','', '仅离线诊断，不改变输出。GT未知区的投票占比不等于错误投票比例，也不能证明其中没有图像信息。']
    for d in diag:
        x,y=d['branches']['old'],d['branches']['new'];lines.append(f'- 地面{d["heading"]}°：当前方向标签Brier {x["brier_on_current_GT_defined"]:.3f}→{y["brier_on_current_GT_defined"]:.3f}；错误方向平均概率{x["mean_probability_wrong"]:.3f}→{y["mean_probability_wrong"]:.3f}；GT未定义区投票占比{100*x["GT_undefined_vote_mass_fraction"]:.1f}%→{100*y["GT_undefined_vote_mass_fraction"]:.1f}%。')
    lines+=['','## 判读与适用范围','',f'地面三航向同时达到“不劣于原主版候选误差且正式有效≥19/20”：{pass_ground}。该项是本轮进入后续独立验收的最低回归筛查，不等于航向绝对精度或泛化验收。',
       '训练/校准上的可靠性改善不能替代航向验证。局部方向场未改变，因此本轮不能声称修正了剩余局部方向误差或恢复了水平展开结构。若地面仍失败，不启用主配置、不改MSTd门槛、不按13001结果反复调权；应明确保留失败，进一步区分有真值区域和未知背景投票的迁移问题。',
       '即使本轮回归通过，也须冻结候选，在未用于拟合/选参的其他种子及网格外航向上验收，再进行已有KITTI回归；不能将当前合成结果写成真实非零航向通过。原主配置保持不变。','']
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,constrained_layout=True);x=np.arange(len(moving))
    for offset,b,color in zip([-.25,0,.25],BRANCHES,['#637ea4','#a6a6a6','#df8c40']):
        axes[0].bar(x+offset,[s['branches'][b]['candidate_mae_deg'] for s in moving],.24,label=b,color=color)
        axes[1].bar(x+offset,[s['branches'][b]['valid_frames'] for s in moving],.24,color=color)
    axes[0].set_ylabel('All-frame heading candidate MAE / deg');axes[1].set_ylabel('Formal valid frames / 20');axes[0].legend(fontsize=8);axes[1].set_xticks(x,[f'{s["case"]["scene"]}\n{s["case"]["heading_deg"]:+d} deg' for s in moving]);axes[1].set_ylim(0,22)
    for ax in axes:ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    fig.suptitle('Frozen same-V1 test: old gate / no gate + old reliability / no gate + corrected reliability');fig.savefig(out/'paired_heading.png',dpi=150);plt.close(fig);lines+=['![三版对照](paired_heading.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(__file__,out/'analysis_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[run.name],stimulus_ids=[],input_paths=[run.relative_to(ROOT).as_posix()],input_sha256=file_sha256(run/'summary.json'),notes='Frozen corrected-direction reliability, three-way same-V1 heading/coverage/static comparison; no promotion or fresh-seed claim.'));print('OUTPUT',out,agg,verdict,flush=True)
if __name__=='__main__':main()
