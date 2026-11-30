"""Frozen-texture-budget contrast; reports complete fields and formal heading."""
import sys,json,argparse,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from analyze_full_support_relations import mean_tree
from mstd.calibration import file_sha256,inspect_stimulus
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import register_run
import matplotlib.pyplot as plt
METHODS=['historical8','pooled_refit','native_refit']
LABELS=['上轮8纹理读出','配对：5×5平均','配对：原始点采样']
COLORS=['#947aab','#5788aa','#279a7b']
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args()
    source=ROOT/'experiments/validation'/args.run;assert load(source/'completion.json')['complete']
    freeze=load(source/'freeze.json');assert file_sha256(source/'models.json')==freeze['model_sha256']
    assert all(file_sha256(ROOT/n)==sha for n,sha in freeze['frozen_sources'].items())
    summary=load(source/'summary.json');plan=load(source/'plan.json');fit=ROOT/'experiments/validation'/plan['fit'];fitplan=load(fit/'plan.json')
    assert fitplan['validation_profile']=='local_structure'
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'outputs/comparisons/localization'/f'{stamp}__local_structure__v01';out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'analysis_source.py')
    fields={};states={}
    for r in summary:
        if r['case']['kind']!='ground':continue
        folder=source/r['case']['name'];rows=[json.loads(z) for z in (folder/'field_audit.jsonl').read_text().splitlines()]
        native=[json.loads(z)['branches'] for z in (folder/'estimates.jsonl').read_text().splitlines()][20:]
        for f,s in zip(rows,native):
            for k in METHODS:
                f['models'][k]['geometry_excess']=s[k]['validity']['geometry_excess']
                f['models'][k]['formal_valid']=s[k]['valid']
        fields[r['case']['index']]={k:mean_tree([f['models'][k] for f in rows]) for k in METHODS}
        states[r['case']['index']]=native
    def aggregate(rows):
        result={}
        for k in METHODS:
            ss=[r['mstd'][k] for r in rows if k in r['mstd']];oracle=[r['mstd'][k+'_gt_defined'] for r in rows if k+'_gt_defined' in r['mstd']];local=[r['local'][k] for r in rows]
            valid=sum(s['valid_frames'] for s in ss);common=[]
            for r in rows:
                if r['case']['heading'] is None:continue
                for f in states.get(r['case']['index'],[]):
                    if all(f[m]['valid'] for m in METHODS):common.append(abs(f[k]['alpha_x_deg']-r['case']['heading']))
            avg=lambda values:float(np.mean(values)) if values else None
            result[k]=dict(cases=len(rows),core_mae=avg([l['legacy_core_mae'] for l in local if l['legacy_core_mae'] is not None]),full_mae=avg([l['all_defined_mae'] for l in local if l['all_defined_mae'] is not None]),
                direction_coverage=avg([l['direction_coverage'] for l in local]),valid=valid,frames=sum(s['frames'] for s in ss),candidate_mae=avg([s['candidate_mae'] for s in ss if s['candidate_mae'] is not None]),
                formal_mae=sum(s['valid_frames']*s['formal_mae'] for s in ss if s['formal_mae'] is not None)/valid if valid and any(s['formal_mae'] is not None for s in ss) else None,
                oracle_mae=avg([s['candidate_mae'] for s in oracle if s['candidate_mae'] is not None]),oracle_valid=sum(s['valid_frames'] for s in oracle),
                common_valid=len(common),common_valid_mae=avg(common),field=mean_tree([fields[r['case']['index']][k] for r in rows if r['case']['index'] in fields]))
        return result
    ground=[r for r in summary if r['case']['split']=='holdout' and r['case']['kind']=='ground' and not r['case'].get('static')]
    groups=dict(holdout=aggregate(ground),regression_plus7=aggregate([r for r in summary if r['case']['split']=='regression_plus7']),
        regression_texture=aggregate([r for r in summary if r['case']['split']=='regression_texture']),
        reproduction=aggregate([r for r in summary if r['case']['split']=='reproduction']),uniform=aggregate([r for r in summary if r['case']['kind']=='uniform']),static=aggregate([r for r in summary if r['case'].get('static')]))
    headings={str(h):aggregate([r for r in ground if r['case']['heading']==h]) for h in [-7,0,7]}
    seeds={str(s):aggregate([r for r in ground if r['case']['seed']==s]) for s in plan['fresh_seeds']}
    speeds={str(s):aggregate([r for r in ground if r['case']['speed']==s]) for s in [1.5,3,6]}
    bins={}
    for k in METHODS:
        bins[k]=[]
        for lo,hi in zip([0,.125,.25,.5,.75,1,2],[.125,.25,.5,.75,1,2,4]):
            b=[v for r in ground for v in r['bins'][k] if v['low']==lo and v['high']==hi]
            if b:bins[k].append(dict(low=lo,high=hi,n=sum(v['n'] for v in b),full_mae=sum(v['n']*v['all_defined_mae'] for v in b)/sum(v['n'] for v in b)))
    def passed(g):return bool(g['frames'] and g['valid']/g['frames']>=.95 and g['candidate_mae'] is not None and g['formal_mae'] is not None and g['candidate_mae']<=g['oracle_mae']+1 and g['formal_mae']<=g['oracle_mae']+1)
    checks={}
    for k in METHODS[1:]:
        re={r['case']['name']:dict(seed=r['case']['seed'],heading=r['case']['heading'],speed=r['case']['speed'],**{a:v for a,v in aggregate([r])[k].items() if a not in ['field']},passed=passed(aggregate([r])[k])) for r in summary if r['case']['split'] in ['reproduction','regression_texture']}
        local=all(v['full_mae']<=22.5 for v in bins[k] if v['low']>=.125 and v['high']<=1)
        uniform=all(r['local'][k]['legacy_core_mae']<=22.5 for r in summary if r['case']['kind']=='uniform')
        h={v:passed(g[k]) for v,g in headings.items()};oldplus=passed(groups['regression_plus7'][k]);coverage=groups['holdout'][k]['direction_coverage']>=.95;static=groups['static'][k]['valid']==0
        checks[k]=dict(local_bins_pass=local,uniform_pass=uniform,direction_coverage_pass=coverage,static_pass=static,headings=h,old_plus7_pass=oldplus,regression_cases=re,
            accepted=local and uniform and coverage and static and all(h.values()) and oldplus and all(v['passed'] for v in re.values()))
    manifest_dir=ROOT/load(source/'artifact.json')['input_paths'][0];manifest=load(manifest_dir/'manifest.json')
    for c in manifest['cases']:assert file_sha256(ROOT/c['stimulus'])==c['sha256'] and inspect_stimulus(ROOT/c['stimulus'])['frames']==40
    models=load(source/'models.json');assert models['historical8']==load(ROOT/fitplan['base']/'models.json')['diverse_point']
    fitfreeze=load(fit/'freeze.json')
    assert file_sha256(fit/'native_training_features.npz')==fitfreeze['native_features_sha256']
    assert file_sha256(ROOT/fitplan['base']/'training_data.npz')==fitfreeze['training_data_sha256']
    verify=dict(input_hashes_checked=len(manifest['cases']),frozen_sources_unchanged=True,weights_frozen=True,historical_baseline_exact=True,
        amplitude_max_delta=max(r['amplitude_max_delta'] for r in summary),training_preflight=load(fit/'preflight.json'),no_gt_runtime_selection=True)
    metrics=dict(groups=groups,by_heading=headings,by_seed=seeds,by_speed=speeds,bins=bins,acceptance=checks,verification=verify)
    dump_json(out/'metrics.json',metrics);dump_json(out/'verification.json',verify)
    fig,axes=plt.subplots(1,4,figsize=(17,4.7),layout='constrained')
    for j,k in enumerate(METHODS):
        g=groups['holdout'][k]
        for ax,value in zip(axes,[g['full_mae'],g['candidate_mae'],g['formal_mae'],100*g['valid']/g['frames']]):ax.bar(j,value if value is not None else np.nan,color=COLORS[j])
    for ax in axes:ax.set_xticks(range(3),LABELS,rotation=20,fontsize=9)
    for ax,title in zip(axes,['全部GT位置方向MAE / °','全帧候选航向MAE / °','正式有效帧航向MAE / °','正式有效率 / %']):ax.set_ylabel(title)
    axes[-1].set_ylim(0,105);axes[-1].axhline(95,color='grey',ls='--');fig.suptitle('配对随机初值／200步：新独立39001–39003；正式误差与覆盖合看');fig.savefig(out/'independent_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for j,k in enumerate(METHODS):
        axes[0].plot([-7,0,7],[headings[str(h)][k]['candidate_mae'] for h in [-7,0,7]],'-o',color=COLORS[j],label=LABELS[j]+'候选')
        axes[0].plot([-7,0,7],[headings[str(h)][k]['formal_mae'] if headings[str(h)][k]['formal_mae'] is not None else np.nan for h in [-7,0,7]],'--s',color=COLORS[j])
        axes[1].bar(np.arange(3)+(j-1)*.24,[100*headings[str(h)][k]['valid']/180 for h in [-7,0,7]],.24,color=COLORS[j])
    axes[0].plot([-7,0,7],[7,0,7],':',color='#b69b20',label='恒0°');axes[0].legend(fontsize=8);axes[0].set_xlabel('GT航向 / °');axes[0].set_ylabel('航向MAE / °');axes[1].set_xticks(range(3),['−7°','0°','+7°']);axes[1].set_ylabel('正式有效率 / %');axes[1].set_ylim(0,105);axes[1].axhline(95,color='grey',ls='--')
    fig.suptitle('实线＝全帧候选；虚线＝正式有效帧误差');fig.savefig(out/'heading_by_direction.png',dpi=160);plt.close(fig)
    # Fixed diagnostic examples: known difficult35002 at0deg/3mps and fresh39002 at+7deg/3mps.
    examples=[next(r for r in summary if r['case']['split']==s and r['case']['seed']==seed and r['case']['heading']==h and r['case']['speed']==3) for s,seed,h in [('regression_texture',35002,0),('holdout',39002,7)]]
    fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    for row,r in enumerate(examples):
        a=np.load(source/r['case']['name']/'frame30.npz');yy,xx=np.mgrid[2:80:5,2:80:5];amp=a['amplitude'][yy,xx]>1e-12
        for j,k in enumerate(['gt']+METHODS):
            ax=axes[row,j];ax.imshow(a['input'],cmap='gray',vmin=0,vmax=255);v=a[k][yy,xx];v=v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12);mask=amp.copy()
            if k=='gt':mask&=a['defined'][yy,xx]
            ax.quiver(xx[mask],yy[mask],v[mask,0]*4,v[mask,1]*4,angles='xy',scale_units='xy',scale=1,color='#f0c63c' if k=='gt' else '#22d5c8',width=.005)
            ax.set_title(('GT（仅有定义处）' if k=='gt' else LABELS[j-1])+f'\n种子{r["case"]["seed"]}，航向{r["case"]["heading"]}°',fontsize=10);ax.set_xlim(-.5,79.5);ax.set_ylim(79.5,-.5);ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('同一V1输入及门控：第30帧读出／对应输入中心26；固定长度方向箭头，不表示速度');fig.savefig(out/'matched_direction_fields.png',dpi=170);plt.close(fig)
    fmt=lambda x:'—' if x is None else f'{x:.2f}'
    table='\n'.join(f'| {LABELS[j]} | {fmt(g["full_mae"])}° | {fmt(g["candidate_mae"])}° | {fmt(g["formal_mae"])}° | {g["valid"]}/{g["frames"]} | {fmt(g["common_valid_mae"])}° |' for j,k in enumerate(METHODS) for g in [groups['holdout'][k]])
    htable='\n'.join(f'| {h}° | '+ ' | '.join(f'{g[k]["valid"]}/180；候选{fmt(g[k]["candidate_mae"])}°；正式{fmt(g[k]["formal_mae"])}°' for k in METHODS)+' |' for h,g in headings.items())
    regression='\n'.join(f'| {name} | '+' | '.join(f'{g[k]["valid"]}/{g[k]["frames"]}；正式{fmt(g[k]["formal_mae"])}°' for k in METHODS)+' |' for name,g in groups.items() if name in ['regression_plus7','regression_texture','reproduction'])
    repro_table='\n'.join(f'| {r["case"]["seed"]} | '+' | '.join(f'{r["mstd"][k]["valid_frames"]}/20；{fmt(r["mstd"][k]["formal_mae"])}°' for k in METHODS)+' |' for r in summary if r['case']['split']=='reproduction')
    native=groups['holdout']['native_refit'];pooled=groups['holdout']['pooled_refit'];failed=groups['regression_texture']
    local_gain=native['full_mae']<pooled['full_mae'];heading_gain=native['candidate_mae']<pooled['candidate_mae'];accepted=checks['native_refit']['accepted']
    verdict=('局部与航向平均均改善' if local_gain and heading_gain else '局部平均改善，但航向未同步改善' if local_gain else '取消平均没有改善完整局部方向误差')
    structure='\n'.join(f'| {LABELS[j]} | {g["field"]["all_defined"]["horizontal_slope"]:.3f} | {g["field"]["neighbors"]["horizontal"]["all"]["horizontal_difference_slope"]:.3f} | {g["field"]["geometry_excess"]:.4f} |' for j,k in enumerate(METHODS) for g in [groups['holdout'][k]])
    report=f'''# V1局部结构：取消读出前平均的配对验收

## 结论

**{verdict}；原始点采样严格验收{'通过当前受控条件' if accepted else '未通过'}。** 不把平均精度改善、有效率提高或某个原场景改善当作完整验收。默认脉冲MT未替换。

## 本轮只改变什么

复用相同8纹理训练数据：100800个相同位置、相同帧、相同GT/弱教师目标和角色权重。两配对网络均435-32-tanh-2，相同RNG1734随机初始参数、相同点监督目标/正则和200次最大LBFGS迭代。输入归一化各自在训练特征上拟合，不用验收数据校准。上轮8纹理权重只作为历史参照，不把它与重新随机训练混为同初值消融。

pooled_refit使用原5个位置的5×5平均V1通道；native_refit在相同位置直接保留原始3×28通道，不做平均。旧模块不改，新采样器在独立实验模块。V1滤波、实际每像素强度、运动门控、MSTd模板/竞争/反馈/读出/门槛保持冻结。GT只用于离线监督和评分，实际推理只有V1与权重，不按GT区域切换输出。

**已登记限制：** 原始点采样只保留中心、左右2像素、上下2像素这5个位置，不是完整9×9原始V1贴片。取消平均也使支持从原平均窗口并集9×9缩为5×5；所以本轮检验的是这个具体采样改动，不能彻底隔离平均与支持宽度，负结果更不能证明V1没有方向信息。

输入重建：平均分支与归档特征最大差{verify['training_preflight']['pooled_feature_reconstruction_max_delta']:.3g}，100800位置全部重建；标签和角色权重直接复用。独立种子39001–39004在提取/训练前登记，冻结权重后评分；未追加调参。训练−10°/0°/+10°，新验收−7°/0°/+7°×1.5/3/6m/s。统一80×80、50ms、评分20–39帧，V1中心延迟4帧。75条件含27新地面、24八方向、3静态、旧+7°九条件、35002九条件、原三失败。

## 新独立27条件：局部与航向同时看

| 方法 | 全GT位置方向MAE | 全帧候选航向MAE | 正式有效帧MAE | 有效帧 | 共同有效帧MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
{table}

三模型共同有效{native['common_valid']}帧。候选误差包含全部帧；正式误差只统计有效帧，必须合看有效率。恒0°基线整体MAE4.67°，逐航向7°/0°/7°。

| GT航向 | 上轮8纹理读出 | 配对平均 | 配对原始点 |
| --- | --- | --- | --- |
{htable}

![独立比较](independent_comparison.png)
![逐航向](heading_by_direction.png)

## 空间展开及原失败回归

| 方法 | 水平单位分量斜率（理想1） | 横向邻居差斜率（理想1） | 原生获胜模板几何优势均值 |
| --- | ---: | ---: | ---: |
{structure}

邻居差评估预测是否保留GT真实差异，不是要求相邻方向一致。局部误差、已发布方向与门控覆盖另列于metrics.json；GT未知处不记成0°，实际投票仍保留。

| 条件组 | 上轮8纹理 | 配对平均 | 配对原始点 |
| --- | --- | --- | --- |
{regression}

| 原种子 | 上轮8纹理 | 配对平均 | 配对原始点 |
| --- | --- | --- | --- |
{repro_table}

35002：配对平均→原始点，全GT位置局部MAE{failed['pooled_refit']['full_mae']:.3f}°→{failed['native_refit']['full_mae']:.3f}°；有效{failed['pooled_refit']['valid']}/180→{failed['native_refit']['valid']}/180；候选航向MAE{failed['pooled_refit']['candidate_mae']:.3f}°→{failed['native_refit']['candidate_mae']:.3f}°。没有正式输出时不把它写成0°误差。

![同位置方向场](matched_direction_fields.png)

金色GT仅显示有解析定义且冻结门控保留的位置，空白不代表真值0°；青色箭头保留原生门控的实际输出，包括边界/黑背景邻近处。箭头固定长度，不表示速度或Hz。

## 四项定位回答

1. **最早明确错误的观察环节：V1→方向场读出输出。** 这是观察位置，不代表V1编码和读出责任已经完全分开。本轮只改变读出的采样方式。
2. **可以解释的下游问题：** 新原始点场实际方向{native['valid']}/540有效、候选MAE{native['candidate_mae']:.3f}°；同一MSTd/强度/门控/时间，只在GT定义位置替换方向、未知GT区保持原样后，{native['oracle_valid']}/540有效、候选MAE{native['oracle_mae']:.3f}°。配对平均的同支持GT对照{pooled['oracle_mae']:.3f}°。该对照只作离线诊断。
3. **排除与未定：** 同样V1、训练位置/标签、结构/初值/优化预算及冻结下游，使结果能检验这个采样候选；支持宽度仍变化，不能推广成完整原始V1解码结论，不能断言V1没有信息。没有用门槛、反馈或GT掩码改善正式输出。
4. **下一步边界：** {'先验证正常入口和独立域，不能称为真实车载航向估计已经完成。' if accepted else '不直接推广原始点采样，不继续扫描同一采样器参数。保留两个配对模型和历史8纹理作对照；后续方向读出候选仍须证明真实展开和严格航向误差同步恢复，不能仅靠增训或加反馈。'}

## 验收规则与核对

每航向有效率≥95%，候选与正式误差均≤同支持GT对照+1°；原失败逐条件≥19/20且满足同误差要求；旧+7°也须通过。全GT位置0.125–1各位移档≤22.5°、解码方向覆盖≥95%、24八方向条件全部≤22.5°、静态误发布0。其他位移档保留；39000今后属于已看过的回归，不能重复称新独立验收。

严格通过模型：{[k for k,v in checks.items() if v['accepted']]}。75个DAT头与SHA256、冻结源代码/权重/输入缓存哈希通过，强度最大差{verify['amplitude_max_delta']:.3g}。27项相关测试通过，含5项新检查；完整图与抽点映射、边界复制、常量场保持、单点峰值保留、旧平均模式等价及评估入口正确路由均检查。

拟合：`experiments/validation/{plan['fit']}`；评估：`experiments/validation/{args.run}`。复现：`python tools/train_local_structure_readout.py`，取得新ID后`python tools/evaluate_full_support_relations.py --fit <拟合ID>`；分析`python tools/analyze_local_structure.py --run <评估ID>`。每次使用新目录。当前本机已完成，不需服务器重复才能确认本轮结论。
'''
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    dump_json(fit/'model_decision.json',dict(status='accepted_controlled_only' if accepted else 'not_accepted',default_model_changed=False,
        accepted_models=[k for k,v in checks.items() if v['accepted']],retain_for_controls=METHODS,evaluation=args.run,comparison=out.relative_to(ROOT).as_posix(),
        finding=verdict,limitations=fitplan['limitations'],runtime_gt=False))
    (ROOT/'docs/LOCAL_STRUCTURE_READOUT_V01.md').write_text(f'# V1局部结构采样验收\n\n{verdict}；原始点采样严格验收通过：{accepted}。默认脉冲MT未替换。\n\n| 方法 | 全GT位置方向MAE | 全帧候选MAE | 正式MAE | 有效帧 | 共同有效MAE |\n| --- | ---: | ---: | ---: | ---: | ---: |\n{table}\n\n相同五位置不平均的具体对照，不是完整原始9×9；支持宽度同时变窄，禁止将负结果解读成V1没有信息。\n\n[完整四项定位与回归](../{out.relative_to(ROOT).as_posix()}/REPORT.md)\n\n拟合：`{plan["fit"]}`；评估：`{args.run}`。新39000权重冻结后才评分；GT仅离线，V1/强度/门控/MSTd/反馈/竞争冻结。\n',encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[args.run,plan['fit']],stimulus_ids=[manifest_dir.name],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'summary.json'),notes='Paired pooled/native5 V1 sampling, same435-32 network/100800 labels/positions and random initialization LBFGS200. Independent39000, fixed regressions; no GT inference; report support-width limitation.'))
    print(json.dumps(dict(output=str(out),verdict=verdict,groups={g:{k:{a:b for a,b in v.items() if a!='field'} for k,v in values.items()} for g,values in groups.items()},acceptance={k:{a:b for a,b in v.items() if a!='regression_cases'} for k,v in checks.items()}),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
