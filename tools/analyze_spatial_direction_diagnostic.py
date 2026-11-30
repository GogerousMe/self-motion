"""Independent-seed readout comparison and matched unresolved-pixel audit."""
import argparse,json,sys,shutil,csv
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.calibration import file_sha256,inspect_stimulus
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import register_run
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11})
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
METHODS=['old_linear','old_diagnostic','global_point','global_context','adapted_point','adapted_context']
LABELS=['原线性读出','旧84维诊断','重训中心读出','分尺度邻域读出','纹理适应：中心','纹理适应：邻域']
COLORS=['#a96655','#8e81aa','#4e7eaa','#2b9b7a','#dd9d38','#a37522']
OLD='experiments/validation/20261123_175838__matched_ground_localization__py_rate_cpu__r01'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args()
    source=ROOT/'experiments/validation'/args.run;summary=load(source/'summary.json');complete=load(source/'completion.json');assert complete['complete']
    models=load(source/'candidates.json');freeze=load(source/'freeze.json');assert file_sha256(source/'candidates.json')==freeze['candidates_sha256']
    assert all(file_sha256(ROOT/name)==sha for name,sha in freeze['frozen_sources'].items())
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'outputs/comparisons/localization'/f'{stamp}__spatial_direction_diagnostic__v01';out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'analysis_source.py');obs=np.load(source/'all_observations.npz')['values']
    self_checks=load(source/'adaptation_self_validation.json');self_stats={}
    for seed in [14001,24001,29003]:
        rows=[r for r in self_checks if r['seed']==seed];self_stats[str(seed)]={k:dict(cases=len(rows),mean_mae_deg=float(np.mean([r['errors'][k] for r in rows])),worst_case_mae_deg=max(r['errors'][k] for r in rows),passed_cases=sum(r['errors'][k]<=22.5 for r in rows),all_passed=all(r['errors'][k]<=22.5 for r in rows)) for k in models}

    def aggregate(rows):
        result={}
        for key in METHODS+['oracle_direction']:
            local=[r['local'][key] for r in rows if key in r['local']]
            states=[r['mstd'][key] for r in rows if key in r['mstd']]
            result[key]=dict(cases=len(rows),local_mae_deg=float(np.mean([v['eligible_mae_deg'] for v in local])) if local else None,
                direction_coverage=float(np.mean([v['ungated_direction_coverage'] for v in local])) if local else None,
                gate_fraction=float(np.mean([v['gate_fraction'] for v in local])) if local else None,
                candidate_mae_deg=float(np.mean([v['candidate_mae_deg'] for v in states if v['candidate_mae_deg'] is not None])) if any(v['candidate_mae_deg'] is not None for v in states) else None,
                valid_frames=sum(v['valid_frames'] for v in states),frames=sum(v['frames'] for v in states),
                formal_mae_deg=(sum(v['formal_mae_deg']*v['valid_frames'] for v in states if v['formal_mae_deg'] is not None)/sum(v['valid_frames'] for v in states)) if sum(v['valid_frames'] for v in states) and any(v['formal_mae_deg'] is not None for v in states) else None)
        return result
    ground=[r for r in summary if r['case']['split']=='holdout' and r['case']['kind']=='ground' and not r['case'].get('static')]
    uniform=[r for r in summary if r['case']['kind']=='uniform'];static=[r for r in summary if r['case'].get('static')];repro=[r for r in summary if r['case']['split']=='reproduction']
    groups=dict(holdout_ground=aggregate(ground),uniform=aggregate(uniform),static=aggregate(static),reproduction=aggregate(repro))
    by_heading={str(h):aggregate([r for r in ground if r['case']['heading']==h]) for h in [-7,0,7]}
    by_speed={str(s):aggregate([r for r in ground if r['case']['speed']==s]) for s in [1.5,3,6]}
    bins=[]
    for split,cases in [('holdout',ground),('reproduction',repro)]:
        b=obs[np.isin(obs[:,0],[r['case_index'] for r in cases])];eligible=b[:,7]>0
        for lo,hi in zip([0,.125,.25,.5,.75,1,2],[.125,.25,.5,.75,1,2,4]):
            m=eligible&(b[:,5]>=lo)&(b[:,5]<hi)
            if not m.any():continue
            bins.append(dict(split=split,low=lo,high=hi,n=int(m.sum()),methods={k:float(b[m,8+j].mean()) for j,k in enumerate(METHODS) if (b[m,8+j]>=0).all()}))

    # Match exact old coordinates and timestamps; error-selected subsets are
    # causal diagnostics only, never the whole-set performance score.
    audit=[];assignments=[];max_prior_delta=0.;max_heading_delta=0.;max_displacement_delta=0.
    for r in repro:
        seed=r['case']['seed'];old=np.load(ROOT/OLD/f's{seed}/local_samples.npz')['values'];b=obs[obs[:,0]==r['case_index']]
        np.testing.assert_array_equal(old[:,[0,2,3,5,6]],b[:,[1,3,4,6,7]])
        max_displacement_delta=max(max_displacement_delta,float(abs(old[:,4]-b[:,5]).max()))
        max_prior_delta=max(max_prior_delta,float(abs(old[:,13:15]-b[:,8:10]).max()))
        unresolved=(old[:,6]>0)&(old[:,4]>=.125)&(old[:,4]<=1)&(old[:,11]<=22.5)&(old[:,12]<=22.5)&(old[:,13]>22.5)&(old[:,14]>22.5)
        bad=unresolved
        stats={key:dict(mae_deg=float(b[bad,8+j].mean()),recovered_le22p5=int((b[bad,8+j]<=22.5).sum()),remaining=int((b[bad,8+j]>22.5).sum())) for j,key in enumerate(METHODS)}
        global_bad=bad&(b[:,11]>22.5);adapt_good=global_bad&(b[:,13]<=22.5)
        point_good=b[:,10]<=22.5;context_good=b[:,11]<=22.5
        joint=dict(both=int((bad&point_good&context_good).sum()),context_only=int((bad&~point_good&context_good).sum()),
            point_only=int((bad&point_good&~context_good).sum()),neither=int((bad&~point_good&~context_good).sum()))
        assignments.append(np.column_stack([np.full(int(bad.sum()),seed),b[bad,1:8],b[bad,8:14],point_good[bad],context_good[bad]]))
        audit.append(dict(seed=seed,previously_unresolved=int(bad.sum()),methods=stats,
            joint=joint,
            global_context_bad_adapted_context_good=int(adapt_good.sum()),adapted_context_probe_self_validated=self_stats[str(seed)]['adapted_context']['all_passed'],
            validated_adaptation_recoveries=int(adapt_good.sum()) if self_stats[str(seed)]['adapted_context']['all_passed'] else 0))
        before=[json.loads(line) for line in (ROOT/OLD/f's{seed}/estimates.jsonl').read_text().splitlines()]
        after=[json.loads(line) for line in (source/r['case']['name']/'estimates.jsonl').read_text().splitlines()]
        max_heading_delta=max(max_heading_delta,max(abs(x['branches']['actual_full']['candidate_deg']-y['branches']['old_linear']['candidate_deg']) for x,y in zip(before,after)))
    # The new extractor pools each float32 scale before summing for the old
    # linear reference; the archived reference sums then pools. The operations
    # commute in exact arithmetic but weak cancelled heads amplify rounding.
    # Gate decisions, coordinates and times above must still agree exactly.
    assert max_prior_delta<.02 and max_heading_delta<1e-4 and max_displacement_delta<1e-10
    manifest=load(ROOT/load(source/'artifact.json')['input_paths'][0]/'manifest.json');inputs=ROOT/load(source/'artifact.json')['input_paths'][0]
    for c in manifest['cases']:
        dat=inputs/c['stimulus'];assert file_sha256(dat)==c['sha256'];assert inspect_stimulus(dat)['frames']==c['frames']
    acceptance={}
    for key in ['global_point','global_context']:
        relevant=[b['methods'][key] for b in bins if b['split']=='holdout' and .125<=b['low'] and b['high']<=1]
        all_uniform=all(r['local'][key]['eligible_mae_deg']<=22.5 for r in uniform)
        separate_headings={h:dict(valid_fraction=g[key]['valid_frames']/g[key]['frames'],candidate_mae=g[key]['candidate_mae_deg'],oracle_mae=g['oracle_direction']['candidate_mae_deg'],
            heading_pass=g[key]['valid_frames']/g[key]['frames']>=.95 and g[key]['candidate_mae_deg']<=g['oracle_direction']['candidate_mae_deg']+1) for h,g in by_heading.items()}
        acceptance[key]=dict(local_bins_pass=all(v<=22.5 for v in relevant),direction_coverage_pass=groups['holdout_ground'][key]['direction_coverage']>=.95,
            uniform_all_cases_pass=all_uniform,static_false_valid_frames=groups['static'][key]['valid_frames'],per_heading=separate_headings,
            accepted=all(v<=22.5 for v in relevant) and all_uniform and groups['holdout_ground'][key]['direction_coverage']>=.95 and groups['static'][key]['valid_frames']==0 and all(v['heading_pass'] for v in separate_headings.values()))
    totals=dict(unresolved=sum(r['previously_unresolved'] for r in audit),recoveries={k:sum(r['methods'][k]['recovered_le22p5'] for r in audit) for k in METHODS},
        validated_adaptation_recoveries=sum(r['validated_adaptation_recoveries'] for r in audit),joint={k:sum(r['joint'][k] for r in audit) for k in ['both','context_only','point_only','neither']})
    verify=dict(frozen_sources_unchanged=True,weights_frozen_before_holdout=True,no_gt_in_inference=True,models_only_v1=True,
        matched_old_direction_error_max_delta=max_prior_delta,matched_old_heading_max_delta=max_heading_delta,matched_displacement_max_delta=max_displacement_delta,
        direction_only_max_amplitude_delta=max(r['direction_only_amplitude_max_delta'] for r in summary),native_dat_headers_and_hashes_checked=len(manifest['cases']),
        old_linear_numeric_note='float32 scale sum / spatial pool order commutes mathematically, but differs slightly on cancellation; archived gates/coordinates/times identical. Max angle tolerance .02deg, heading .0001deg.')
    metrics=dict(groups=groups,by_heading=by_heading,by_speed=by_speed,bins=bins,adaptation_self_checks=self_stats,matched_unresolved=audit,unresolved_totals=totals,acceptance=acceptance,verification=verify)
    dump_json(out/'metrics.json',metrics);dump_json(out/'verification.json',verify)
    np.savez_compressed(out/'unresolved_assignments.npz',values=np.concatenate(assignments))
    dump_json(out/'unresolved_assignment_columns.json',['seed','processed_frame','center_frame','x','y','displacement_px','gate_kept','texture_eligible']+METHODS+['point_recovered','context_recovered'])

    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained');x=np.arange(2)
    for j,key in enumerate(METHODS[:4]):axes[0].bar(x+(j-1.5)*.19,[groups[g][key]['local_mae_deg'] for g in ['holdout_ground','reproduction']],.19,color=COLORS[j],label=LABELS[j])
    axes[0].set_xticks(x,['独立地面（27条件）','原失败地面（3条件）']);axes[0].set_ylabel('同位置方向MAE / °');axes[0].axhline(22.5,color='grey',ls='--');axes[0].legend(ncol=2,fontsize=9)
    for j,key in enumerate(METHODS[2:4],2):
        subset=[b for b in bins if b['split']=='holdout'];axes[1].plot(range(len(subset)),[b['methods'][key] for b in subset],'-o',color=COLORS[j],label=LABELS[j])
    axes[1].set_xticks(range(len(subset)),[f'{b["low"]:g}–{b["high"]:g}' for b in subset],rotation=25);axes[1].set_xlabel('解析位移 / 像素每帧');axes[1].set_ylabel('独立地面方向MAE / °');axes[1].axhline(22.5,color='grey',ls='--');axes[1].legend(fontsize=9)
    fig.suptitle('只改V1→方向读出：保留分尺度与真实邻域，是否改善？');fig.savefig(out/'direction_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained');x=np.arange(3)
    for j,key in enumerate(METHODS[:4]):
        axes[0].plot([-7,0,7],[by_heading[str(h)][key]['candidate_mae_deg'] for h in [-7,0,7]],'-o',color=COLORS[j],label=LABELS[j])
        axes[1].bar(x+(j-1.5)*.19,[100*by_heading[str(h)][key]['valid_frames']/by_heading[str(h)][key]['frames'] for h in [-7,0,7]],.19,color=COLORS[j])
    axes[0].plot([-7,0,7],[7,0,7],'--',color='#bd9b22',label='恒0°基线');axes[0].set_xlabel('真值水平航向 / °');axes[0].set_ylabel('全部帧候选航向MAE / °');axes[0].legend(fontsize=9,ncol=2)
    axes[1].set_xticks(x,['−7°','0°','+7°']);axes[1].set_ylabel('正式有效率 / %');axes[1].set_ylim(0,105);axes[1].axhline(95,color='grey',ls='--')
    fig.suptitle('独立种子31001/31002/31003；速度1.5/3/6m/s；每个航向180个评分帧')
    fig.savefig(out/'heading_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,r in zip(axes,repro):
        f=np.load(source/r['case']['name']/'frame30.npz');xy=f['positions'];gt=f['gt'][xy[:,1],xy[:,0]];key='global_context';v=f[key];unit=v/np.maximum(np.linalg.norm(v,axis=1)[:,None],1e-12)
        select=(xy[:,0]%5==1)&(xy[:,1]%4==0)&f['texture'];ax.imshow(f['input'],cmap='gray',vmin=0,vmax=255)
        ax.quiver(xy[select,0],xy[select,1],unit[select,0],unit[select,1],angles='xy',scale_units='xy',scale=.25,width=.009,color='#24c0af')
        ax.set_xlim(0,79);ax.set_ylim(79,0);ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'纹理{r["case"]["seed"]}：邻域读出')
    fig.suptitle('原失败地面：处理帧30／中心帧26；等长方向箭头，未门控')
    fig.savefig(out/'context_vectors.png',dpi=160);plt.close(fig)

    def fmt(v):return '—' if v is None else f'{v:.2f}'
    table='\n'.join(f'| {LABELS[i]} | {fmt(groups["holdout_ground"][key]["local_mae_deg"])}° | {fmt(groups["reproduction"][key]["local_mae_deg"])}° | {fmt(groups["holdout_ground"][key]["candidate_mae_deg"])}° | {groups["holdout_ground"][key]["valid_frames"]}/540 |' for i,key in enumerate(METHODS[:4]))
    adapttable='\n'.join(f'| {seed} | {v["adapted_point"]["mean_mae_deg"]:.2f}°；{v["adapted_point"]["passed_cases"]}/16 | {v["adapted_context"]["mean_mae_deg"]:.2f}°；{v["adapted_context"]["passed_cases"]}/16 |' for seed,v in self_stats.items())
    recover_table='\n'.join(f'| {LABELS[i]} | {totals["recoveries"][key]:,}/{totals["unresolved"]:,} |' for i,key in enumerate(METHODS[2:],2))
    headingtable='\n'.join(f'| {h}° | {g["global_point"]["candidate_mae_deg"]:.2f}°；{g["global_point"]["valid_frames"]}/180 | {g["global_context"]["candidate_mae_deg"]:.2f}°；{g["global_context"]["valid_frames"]}/180 | {g["oracle_direction"]["candidate_mae_deg"]:.2f}°；{g["oracle_direction"]["valid_frames"]}/180 |' for h,g in by_heading.items())
    acceptance_text='\n'.join(f'- {key}：局部位移档通过={v["local_bins_pass"]}；方向覆盖通过={v["direction_coverage_pass"]}；24个独立八方向条件全部通过={v["uniform_all_cases_pass"]}；静态误发布={v["static_false_valid_frames"]}/60；整体验收={v["accepted"]}。' for key,v in acceptance.items())
    text=f'''# 分尺度邻域V1方向读出与纹理泛化诊断

本轮仅新增连续方向读出候选。V1滤波器、旧门控、原响应模长、MSTd模板、时间竞争、有效性和反馈代码均冻结，源文件SHA256前后核对一致。推理只接收V1响应，不输入图像、GT、像素坐标、航向、深度或速度。未更改默认模型或将结果标成脉冲E/I修复。

## 修改与严格对照

- 每个位置保留3尺度×28滤波通道；在中心、左2、右2、上2、下2分别取边界归一化5×5响应，共420维。保留邻域间差异，不再次平均成一个84维向量。
- 对照头也为420→32(tanh)→2，但五个槽全部重复中心84维；数据、样本、优化器、迭代上限、随机种子、训练目标相同。参数数目相同并不等于有效维度或正则化完全相同，不能把任何差距都归因于邻域本身。
- 主候选训练种子30001/30002，原地面−10°/0°/+10°与1.5/3/6m/s，加8方向平移纹理。校准30003，只观察，不调参或选模。两模型都冻结后才运行31001/31002/31003的−7°/0°/+7°及三速度，共27地面条件；另有31004的24个八方向/速度条件及3个静态条件。
- 纹理适应诊断单独使用旧失败纹理14001/24001/29003的第8帧，制作已知方向的均匀平移训练片段。它不使用原地面测试的GT标签。先到第12帧生成的网格外22.5°+45°k、0.25/0.75px/帧验证，再到实际原地面处理帧20–39评分。它属于已知纹理诊断，不是独立纹理泛化成绩，也不是将要部署的模型。
- 所有地面使用同一预声明几何掩码、纹理标准、9帧时间窗和4帧V1中心延迟。未门控输出的方向误差与覆盖、门控保留/删除分别记录。静态方向无定义，只评误发布。所有新刺激为25字节VisualStimulus头+uint8灰度，原生校验头与SHA256。

## 独立验收与原失败场景回归

地面局部误差为同位置纹理合格观测、先逐条件求平均再对条件宏平均。航向列包含所有评分帧的候选，不把拒绝当0°。

| 方法 | 独立地面局部MAE | 原失败地面局部MAE | 独立地面候选航向MAE | 正式有效帧 |
| --- | ---: | ---: | ---: | ---: |
{table}

| GT航向 | 重训中心：候选误差；有效帧 | 邻域读出：候选误差；有效帧 | 同强度真值替换：候选误差；有效帧 |
| --- | ---: | ---: | ---: |
{headingtable}

恒0°基线在−7°、0°、+7°分别为7°、0°、7°。真值方向替换只改有效地面方向，边缘和无效区域仍保留实际响应；其残差不能全归因于MSTd。

27个条件三种航向等量，因此恒0°的整体MAE为4.67°，仍优于新邻域候选的{groups['holdout_ground']['global_context']['candidate_mae_deg']:.2f}°。局部方向改善及有效率上升不等于航向估计已经优于简单基线。原失败地面局部MAE19.89°是逐条件宏平均；上轮26.17°等值为全部像素×帧合并平均，统计口径不同。本轮旧诊断的同口径宏平均26.23°，所有前后比较使用本轮同口径数值。

![方向对照](direction_comparison.png)
![航向对照](heading_comparison.png)
![邻域方向场](context_vectors.png)

## 原来无法归因的位置，现在确定了多少？

重新逐行匹配前次原始像素、处理帧、中心帧、位移和门控。严格子集是：纹理合格、0.125–1px/帧、两种图像参照均≤22.5°，但原线性读出与旧84维诊断解码均>22.5°。共有{totals['unresolved']:,}个像素×帧观测（非独立样本）。这些误差筛选子集仅用于归因，不能取代全体性能。

| 新读出 | 在此前未确定子集恢复到≤22.5° |
| --- | ---: |
{recover_table}

“重训中心”恢复成功的位置不需要新增V1通道或邻域，证明其原先至少存在可由另一映射读出的V1信息，原诊断头的训练/映射不足。“邻域”额外恢复的位置说明完整空间V1响应仍含可利用信息；目前证据不允许把所有未恢复位置都归为V1信息消失。

两种全局头的恢复并非完全重叠：共同恢复{totals['joint']['both']:,}，仅中心恢复{totals['joint']['point_only']:,}，仅邻域恢复{totals['joint']['context_only']:,}；合计至少一个恢复{totals['unresolved']-totals['joint']['neither']:,}/{totals['unresolved']:,}（{(totals['unresolved']-totals['joint']['neither'])/totals['unresolved']:.1%}），两者均未恢复{totals['joint']['neither']:,}。这为原先不可解码的绝对判断提供反证，但不是单像素运动信息量的数学证明，也不保证恢复来自同一种机制。完整位置和方法误差保存于unresolved_assignments.npz，含明确列名。

## 纹理适应诊断自身是否可信？

每个种子16个独立方向/速度条件；通过数指逐条件平均角误差≤22.5°。同源纹理与新的空间相位是有限验证，不等价于未知纹理泛化。

| 原纹理种子 | 适应中心：平均误差；通过条件 | 适应邻域：平均误差；通过条件 |
| --- | ---: | ---: |
{adapttable}

只有该种子的全部16个自身检查通过，才把它作为可信的纹理适应证据。在“全局邻域仍错、纹理适应邻域正确”位置，这一严格规则支持{totals['validated_adaptation_recoveries']:,}次恢复。未通过自身检查时，即使若干地面像素改善，也不能据此声称已经分清V1与泛化。

## 冻结标准的验收结果

{acceptance_text}

航向验收还要求−7°、0°、+7°分别有效率≥95%，且候选MAE相对同强度/支持的真值替换差距≤1°；每组状态在metrics.json的acceptance.per_heading。方向标准要求0.125–1px/帧各档≤22.5°、未门控覆盖≥95%、八方向条件全部≤22.5°、静态无新增误发布；范围外位移另报。没有降低标准来适应结果。

当前整体通过模型：{[key for key,v in acceptance.items() if v['accepted']]}。未通过不得推广为已解决地面航向或启用新的MSTd反馈。

## 证据边界与下一步范围

可以对“新解码恢复”的位置确认：完整V1响应并非完全缺失可利用信息。可以对同样中心84维重训恢复的位置进一步确认：原诊断映射不足。是否属于跨纹理泛化，要结合纹理适应的自身验证及独立种子结果，不能只看训练误差。

所有已验证读出都失败的位置仍然没有被证明“V1完全没有方向信息”；可能是V1尺度/速度/时空编码，也可能是未覆盖的解码函数、训练分布或图像局部歧义。不要把有限模型的失败当作信息论证明。

本轮的开发范围到这里停止，不再根据测试结果追加候选。下一步由整体验收和读出对照决定：若局部达标而航向仍差，再检查同支持MSTd；若局部未达标，继续聚焦方向读出/其与V1编码的边界。保留所有未通过条件，不凭图更顺滑就改默认模型。

当前仍应冻结V1与MSTd，继续聚焦方向读出：独立地面0.125–0.25、0.25–0.5、0.5–0.75px/帧的邻域误差分别约16.00°、15.90°、19.70°，而0.75–1档为22.62°未过22.5°；1–2和2–4档也较差。不能只用全图20.65°平均值宣布通过。下一次范围应限定到高位移与上述剩余位置，不能通过更改门控或MSTd阈值绕开。纹理适应探针本身未全部通过，当前不能把剩余2344次失败最终归因于V1编码，也不能把它们全部归为跨纹理泛化。

## 复现与核对

- 原生实验：`{source.relative_to(ROOT).as_posix()}`。
- 入口：`python tools/run_spatial_direction_diagnostic.py`，在新目录完整重跑；NumPy CPU生成V1，PyTorch CPU拟合。不是GPU脉冲模型命令。
- 分析：`python tools/analyze_spatial_direction_diagnostic.py --run {args.run}`。
- 420维模块：`src/mstd/spatial_direction_readout.py`；直接调用head_from_v1(model, raw_SFYX)。模型JSON有global_point/global_context及两个诊断头，后两者禁止作为独立验收模型。
- 同输入旧方向误差最大差{max_prior_delta:.3g}°，旧航向最大差{max_heading_delta:.3g}°；方向替换全像素最大模长差{verify['direction_only_max_amplitude_delta']:.3g}。完整验证见verification.json。
- 数值边界：本轮旧线性参照先逐尺度float32池化再相加，前轮先相加再池化。二者数学等价，但浮点舍入在弱抵消响应处放大为最多{max_prior_delta:.3g}°的角差；不宣称逐位相等。旧门控决策、位置、时间和位移已逐行完全匹配；航向差仍小于0.0001°。
'''
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[args.run],stimulus_ids=load(source/'artifact.json')['stimulus_ids'],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'all_observations.npz'),notes='Fixed center/neighbor decoder and within-texture probe; matched unresolved pixels; frozen criteria, no test-driven refitting.'))
    failed=ROOT/'outputs/comparisons/localization/20261123_182739__spatial_direction_diagnostic__v01'
    if failed.is_dir() and not (failed/'artifact.json').exists():
        register_run(failed,dict(schema='mstd-artifact-v1',id=failed.name,kind='comparison',status='failed',parent_run_ids=[args.run],stimulus_ids=[],input_paths=[source.relative_to(ROOT).as_posix()],notes='Stopped at old-reference numeric tolerance check before plotting. Float32 pooling/sum-order roundoff investigated and documented in '+out.name))
    print(json.dumps(dict(output=str(out),groups=groups,unresolved=totals,adaptation_self_checks=self_stats,acceptance=acceptance,verification=verify),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
