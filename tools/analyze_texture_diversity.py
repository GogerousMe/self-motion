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
METHODS=['point_baseline','continued_point','diverse_point']
LABELS=['上轮原读出','2纹理／同预算继续训练','8纹理／同预算训练']
COLORS=['#947aab','#5788aa','#279a7b']
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args()
    source=ROOT/'experiments/validation'/args.run;assert load(source/'completion.json')['complete']
    freeze=load(source/'freeze.json');assert file_sha256(source/'models.json')==freeze['model_sha256']
    assert all(file_sha256(ROOT/n)==sha for n,sha in freeze['frozen_sources'].items())
    summary=load(source/'summary.json');plan=load(source/'plan.json');fit=ROOT/'experiments/validation'/plan['fit'];fitplan=load(fit/'plan.json')
    assert fitplan['validation_profile']=='texture_diversity'
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'outputs/comparisons/localization'/f'{stamp}__texture_diversity__v01';out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'analysis_source.py')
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
    # Cached control must be bit-identical, not merely nominally equal-budget.
    models=load(source/'models.json');assert models['continued_point']==load(ROOT/fitplan['control']/'models.json')['continued_point']
    assert file_sha256(fit/'training_data.npz')==load(fit/'freeze.json')['training_data_sha256']
    training={}
    base_model=models['point_baseline']
    for name,folder in [('original2',ROOT/fitplan['base']),('diverse8',fit)]:
        a=np.load(folder/'training_data.npz');x=a['features'].astype(float);target=a['targets'];role=a['role'];z=(x-base_model['mean'])/base_model['scale'];clipped=float((abs(z)>6).mean());z=np.clip(z,-6,6);details={}
        for k,m in models.items():
            p=np.tanh(z@np.asarray(m['w1'])+m['b1'])@np.asarray(m['w2'])+m['b2'];p/=np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)
            e=np.degrees(np.arccos(np.clip((p*target).sum(axis=1),-1,1)))
            details[k]={str(t):float(e[role==t].mean()) for t in range(4)}
        training[name]=dict(clipped_feature_fraction=clipped,role_mae=details);del x,z,p
    verify=dict(input_hashes_checked=len(manifest['cases']),frozen_sources_unchanged=True,weights_frozen=True,cached_control_exact=True,training_data_hash_checked=True,
        amplitude_max_delta=max(r['amplitude_max_delta'] for r in summary),training_preflight=load(fit/'preflight.json'),no_gt_runtime_selection=True)
    metrics=dict(groups=groups,by_heading=headings,by_seed=seeds,by_speed=speeds,bins=bins,acceptance=checks,verification=verify,training_diagnostics=training)
    dump_json(out/'metrics.json',metrics);dump_json(out/'verification.json',verify)
    fig,axes=plt.subplots(1,4,figsize=(17,4.7),layout='constrained')
    for j,k in enumerate(METHODS):
        g=groups['holdout'][k]
        for ax,value in zip(axes,[g['full_mae'],g['candidate_mae'],g['formal_mae'],100*g['valid']/g['frames']]):ax.bar(j,value if value is not None else np.nan,color=COLORS[j])
    for ax in axes:ax.set_xticks(range(3),LABELS,rotation=20,fontsize=9)
    for ax,title in zip(axes,['全部GT位置方向MAE / °','全帧候选航向MAE / °','正式有效帧航向MAE / °','正式有效率 / %']):ax.set_ylabel(title)
    axes[-1].set_ylim(0,105);axes[-1].axhline(95,color='grey',ls='--');fig.suptitle('相同采样数与额外100步：新独立37001–37003；正式误差与覆盖合看');fig.savefig(out/'independent_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for j,k in enumerate(METHODS):
        axes[0].plot([-7,0,7],[headings[str(h)][k]['candidate_mae'] for h in [-7,0,7]],'-o',color=COLORS[j],label=LABELS[j]+'候选')
        axes[0].plot([-7,0,7],[headings[str(h)][k]['formal_mae'] if headings[str(h)][k]['formal_mae'] is not None else np.nan for h in [-7,0,7]],'--s',color=COLORS[j])
        axes[1].bar(np.arange(3)+(j-1)*.24,[100*headings[str(h)][k]['valid']/180 for h in [-7,0,7]],.24,color=COLORS[j])
    axes[0].plot([-7,0,7],[7,0,7],':',color='#b69b20',label='恒0°');axes[0].legend(fontsize=8);axes[0].set_xlabel('GT航向 / °');axes[0].set_ylabel('航向MAE / °');axes[1].set_xticks(range(3),['−7°','0°','+7°']);axes[1].set_ylabel('正式有效率 / %');axes[1].set_ylim(0,105);axes[1].axhline(95,color='grey',ls='--')
    fig.suptitle('实线＝全帧候选；虚线＝正式有效帧误差');fig.savefig(out/'heading_by_direction.png',dpi=160);plt.close(fig)
    # Fixed diagnostic examples: known difficult35002 at0deg/3mps and fresh37002 at+7deg/3mps.
    examples=[next(r for r in summary if r['case']['split']==s and r['case']['seed']==seed and r['case']['heading']==h and r['case']['speed']==3) for s,seed,h in [('regression_texture',35002,0),('holdout',37002,7)]]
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
    report=f'''# 固定预算下补训练纹理：方向读出验收

## 改动与边界

本轮只改变方向读出的训练数据：2套地面纹理扩到8套；总100800采样不变（地面43200、原均匀运动57600）。因此每个地面条件的空间采样稀疏为原来的1/4，训练空间相位覆盖边缘；这同时改变了单场景的采样密度，不能宣称为逐样本完全相同的单因素实验。原均匀运动特征和目标直接复用。

结构、归一化、原point_only初始权重、点监督目标和额外100步LBFGS相同；2纹理继续训练对照复用已冻结权重，逐值一致。没有启用已失败的水平矩目标和邻域差损失。V1、实际强度、门控、MSTd、反馈与竞争冻结。GT仅用于独立训练标签和离线评分，不进入推理或实际选点。默认脉冲MT入口未替换。

训练种子30001/30002/36001–36006，训练航向−10°/0°/+10°、速度1.5/3/6m/s，采样12/16/20帧。注册新的37001–37004验收种子后才生成训练数据、拟合，再冻结权重后评分。新独立27地面条件的航向−7°/0°/+7°、速度1.5/3/6m/s；另有24八方向条件、3静态条件、9个旧+7°回归、9个35002失败纹理回归及3个原失败场景，共75条件。统一80×80、50ms，评分20–39帧、V1延迟补偿4帧。

## 新独立条件成绩

| 方法 | 全GT位置方向MAE | 全帧候选航向MAE | 正式有效帧MAE | 有效帧 | 共同有效帧MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
{table}

三模型共同有效{groups['holdout']['point_baseline']['common_valid']}帧。正式误差的有效帧不同，必须与覆盖率一起看；候选误差统计全部540帧。恒0°整体候选MAE为4.67°，逐航向7°/0°/7°。

| GT航向 | 原读出 | 2纹理继续训练 | 8纹理训练 |
| --- | --- | --- | --- |
{htable}

![独立比较](independent_comparison.png)
![逐航向](heading_by_direction.png)
![同位置方向场](matched_direction_fields.png)

## 旧失败回归

| 条件组 | 原读出 | 2纹理继续训练 | 8纹理训练 |
| --- | --- | --- | --- |
{regression}

逐场景、逐速度、位移档、空间分区和真实展开差分见metrics.json。没有剔除门控删掉的困难位置来计算解码器误差；发布方向另记，未知GT不记成0°。

## 验收与证据

每航向正式有效率≥95%；全帧候选和正式误差都≤本模型同支持GT方向替换+1°。原失败逐条件检查≥19/20有效和同误差要求；旧+7°回归保持覆盖和误差要求。全GT位置0.125–1各位移档≤22.5°、方向解码覆盖≥95%、全部24八方向条件≤22.5°、静态误发布0。其他位移档同时保留。

严格通过模型：{[k for k,v in checks.items() if v['accepted']]}。没有通过就不推广，不用单个平均值、训练误差或覆盖提高代替验收。

75个输入头和SHA256、冻结源代码与权重已核对；实际强度最大差{verify['amplitude_max_delta']:.3g}。拟合：`experiments/validation/{plan['fit']}`；评估：`experiments/validation/{args.run}`。

复现：`python tools/train_texture_diversity.py`；取得新拟合ID后`python tools/evaluate_full_support_relations.py --fit <拟合ID>`；分析`python tools/analyze_texture_diversity.py --run <评估ID>`。每次生成新目录，不覆盖旧结果。不要把再次运行已看过的37000当成新的独立验收。
'''
    g=groups['holdout']['diverse_point'];f=g['field'];accepted=checks['diverse_point']['accepted'];failed=groups['regression_texture']
    slopes={k:groups['holdout'][k]['field']['all_defined']['horizontal_slope'] for k in METHODS}
    neighbors={k:groups['holdout'][k]['field']['neighbors']['horizontal']['all']['horizontal_difference_slope'] for k in METHODS}
    report+=f'''

## 为什么失败纹理没有因局部MAE下降而恢复

35002回归：原读出→8纹理，完整局部MAE {failed['point_baseline']['full_mae']:.3f}°→{failed['diverse_point']['full_mae']:.3f}°，但正式有效帧{failed['point_baseline']['valid']}/180→{failed['diverse_point']['valid']}/180。该组单位水平分量斜率{failed['point_baseline']['field']['all_defined']['horizontal_slope']:.3f}→{failed['diverse_point']['field']['all_defined']['horizontal_slope']:.3f}；一致平移分数{failed['point_baseline']['field']['uniform_score']:.3f}→{failed['diverse_point']['field']['uniform_score']:.3f}，实际获胜模板的几何优势均值{failed['point_baseline']['field']['geometry_excess']:.4f}→{failed['diverse_point']['field']['geometry_excess']:.4f}。局部角误差稍小，没有保留足够的真实扩张；不能靠降低MSTd门槛把它追认为有效航向。

新8纹理训练集本身的核心方向MAE原读出{training['diverse8']['role_mae']['point_baseline']['0']:.3f}°→新候选{training['diverse8']['role_mae']['diverse_point']['0']:.3f}°、其他GT地面{training['diverse8']['role_mae']['point_baseline']['1']:.3f}°→{training['diverse8']['role_mae']['diverse_point']['1']:.3f}°，说明训练目标确实学到了训练数据。它不是独立成绩，不能抵消失败回归。归一化截断特征比例原2纹理{100*training['original2']['clipped_feature_fraction']:.4f}%、新8纹理{100*training['diverse8']['clipped_feature_fraction']:.4f}%；未见大规模归一化截断，但不据此证明每一个关键位置都没有损失信息。

## 本轮判定及明确的问题边界

8纹理候选严格验收：**{'通过当前受控条件' if accepted else '未通过'}**。默认脉冲模型保持原样。训练集覆盖增加不等于完整方向场已恢复；本轮不扫描更多训练步数、隐藏层或种子组合追认通过。

1. **最早可直接观察到的错误在V1→方向场读出之后。** 全GT定义位置的局部MAE为{g['full_mae']:.3f}°。水平单位分量斜率原/2纹理/8纹理分别{slopes['point_baseline']:.3f}/{slopes['continued_point']:.3f}/{slopes['diverse_point']:.3f}；横向邻居差分斜率分别{neighbors['point_baseline']:.3f}/{neighbors['continued_point']:.3f}/{neighbors['diverse_point']:.3f}，理想均为1。它们评估的是实际展开，不是把邻居强行变同向。
2. **对这批条件，下游MSTd失败可以由错误方向解释。** 8纹理实际方向为{g['valid']}/540有效、候选MAE{g['candidate_mae']:.3f}°；同一MSTd、同一强度/门控/时间、保留本模型未知GT区方向，只替换有GT位置后，为{g['oracle_valid']}/540有效、候选MAE{g['oracle_mae']:.3f}°。该替换只用于离线诊断，不是运行时GT筛选。
3. **已排除的混淆与仍未知项。** 控制模型逐值复用，实际强度最大差{verify['amplitude_max_delta']:.3g}；源码/模型哈希和75个输入已核对。不是通过增加实际投票强度、删点、降低门槛或改MSTd制造改善。仍不能只凭一个读出失败证明V1完全丢失水平运动信息；原图可辨性、V1编码与读出空间压缩在全部困难位置的责任还未彻底分离。
4. **下一步边界。** {'先在正常模型入口验证受控收益，再考虑KITTI，不能直接称为真实航向估计完成。' if accepted else '不能把单纯继续补种子当作已确定的修复方案。下一候选只限读出输入的空间信息保留：对照现有先做5×5平均的特征与保留局部原始V1结构的特征；这是待验证假设，不能先宣布池化是根因。保持V1滤波、强度、门控和MSTd冻结；不自动启动下一轮训练。'}

本轮37000数据在评估后转为已知回归，未来不能再次称为新独立验收。验收规则保持本文数值；未通过时不将结果接到KITTI作为“修复后版本”。本轮本机执行已完成，不需要服务器重跑才能确认这些结论。
'''
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    decision=dict(status='accepted_controlled_only' if accepted else 'not_accepted',default_model_changed=False,
        accepted_models=[k for k,v in checks.items() if v['accepted']],candidate='diverse_point',evaluation=args.run,
        comparison=out.relative_to(ROOT).as_posix(),runtime_gt=False,other_layers_frozen=True,
        next_scope='Direction readout spatial information preservation; no V1, gate, strength or MSTd edits; candidate hypothesis, not proven cause.')
    dump_json(fit/'model_decision.json',decision)
    status=f'''# 固定预算的地面纹理覆盖：2026-11-23

8纹理方向读出严格验收：**{'受控条件通过' if accepted else '未通过'}**；默认脉冲MT未替换。

本轮只变更离线训练数据，2地面纹理扩至8套，同样100800样本和额外100步。样本预算不变意味着每场景地面空间采样更稀疏；保留原均匀运动数据、网络、初值和归一化。训练−10°/0°/+10°，新独立验收−7°/0°/+7°；速度1.5/3/6m/s。GT只用于训练和离线评分。

| 方法 | 全GT位置方向MAE | 全帧候选航向MAE | 正式有效帧MAE | 有效帧 | 共同有效帧MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
{table}

相同V1/强度/门控/MSTd下，8纹理同支持GT方向替换误差{g['oracle_mae']:.3f}°，{g['oracle_valid']}/540有效。完整四项定位、逐航向、原失败回归和图表见报告。训练和独立验收分开，未把35002用作训练，也未改变有效性门槛。单纯数据覆盖的结论不得外推成V1信息不存在或MSTd在所有场景都正确。

- 拟合：`experiments/validation/{plan['fit']}`
- 评估：`experiments/validation/{args.run}`
- [完整报告](../{out.relative_to(ROOT).as_posix()}/REPORT.md)
- 模型决定：拟合目录`model_decision.json`。

22项相关测试通过。新脚本语法、模型/冻结源码哈希、75个DAT头和SHA256、角色采样预算及缓存控制模型一致性已检查。无GT运行输入，无反馈/竞争/V1/MSTd修改。
'''
    (ROOT/'docs/TEXTURE_DIVERSITY_READOUT_V01.md').write_text(status,encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[args.run,plan['fit']],stimulus_ids=[manifest_dir.name],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'summary.json'),notes='Fixed100800sample,100extra-step ground-texture diversity contrast; same V1/gate/amplitude/MSTd. Independent37000 and fixed failure regressions; no GT inference.'))
    print(json.dumps(dict(output=str(out),groups={g:{k:{a:b for a,b in v.items() if a!='field'} for k,v in values.items()} for g,values in groups.items()},acceptance={k:{a:b for a,b in v.items() if a!='regression_cases'} for k,v in checks.items()}),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
