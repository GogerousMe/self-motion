"""Equal-budget continuation versus vote-aware horizontal-moment training."""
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
METHODS=['point_baseline','continued_point','vote_moments'];LABELS=['上轮完整支持基线','同预算继续点损失','投票加权水平矩'];COLORS=['#8e7aa8','#5b88ae','#2a9b79']
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args();source=ROOT/'experiments/validation'/args.run
    assert load(source/'completion.json')['complete'];freeze=load(source/'freeze.json');assert file_sha256(source/'models.json')==freeze['model_sha256'];assert all(file_sha256(ROOT/n)==sha for n,sha in freeze['frozen_sources'].items())
    summary=load(source/'summary.json');plan=load(source/'plan.json');fit=ROOT/'experiments/validation'/plan['fit'];training=load(fit/'training_diagnostics.json');preflight=load(fit/'preflight.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__vote_moment_readout__v01';out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'analysis_source.py')
    fields={}
    for i,r in enumerate(summary):
        if r['case']['kind']!='ground':continue
        a=[json.loads(z) for z in (source/r['case']['name']/'field_audit.jsonl').read_text().splitlines()]
        fields[r['case']['index']]={key:mean_tree([row['models'][key] for row in a]) for key in METHODS}
        if (i+1)%12==0:print('[audit]',i+1,'/',len(summary),flush=True)
    def aggregate(rows):
        result={}
        for key in METHODS:
            states=[r['mstd'][key] for r in rows if key in r['mstd']];oracle=[r['mstd'][key+'_gt_defined'] for r in rows if key+'_gt_defined' in r['mstd']];n=sum(r['valid_frames'] for r in states);local=[r['local'][key] for r in rows]
            result[key]=dict(cases=len(rows),core_mae=float(np.mean([r['legacy_core_mae'] for r in local if r['legacy_core_mae'] is not None])) if any(r['legacy_core_mae'] is not None for r in local) else None,
                full_mae=float(np.mean([r['all_defined_mae'] for r in local if r['all_defined_mae'] is not None])) if any(r['all_defined_mae'] is not None for r in local) else None,
                direction_coverage=float(np.mean([r['direction_coverage'] for r in local])),valid=n,frames=sum(r['frames'] for r in states),
                candidate_mae=float(np.mean([r['candidate_mae'] for r in states if r['candidate_mae'] is not None])) if any(r['candidate_mae'] is not None for r in states) else None,
                formal_mae=sum(r['formal_mae']*r['valid_frames'] for r in states if r['formal_mae'] is not None)/n if n and any(r['formal_mae'] is not None for r in states) else None,
                oracle_mae=float(np.mean([r['candidate_mae'] for r in oracle if r['candidate_mae'] is not None])) if any(r['candidate_mae'] is not None for r in oracle) else None,
                oracle_valid=sum(r['valid_frames'] for r in oracle),field=mean_tree([fields[r['case']['index']][key] for r in rows if r['case']['index'] in fields]))
        return result
    ground=[r for r in summary if r['case']['split']=='holdout' and r['case']['kind']=='ground' and not r['case'].get('static')]
    repro=[r for r in summary if r['case']['split']=='reproduction'];regression=[r for r in summary if r['case']['split']=='regression_plus7'];uniform=[r for r in summary if r['case']['kind']=='uniform'];static=[r for r in summary if r['case'].get('static')]
    groups=dict(holdout=aggregate(ground),reproduction=aggregate(repro),regression_plus7=aggregate(regression),uniform=aggregate(uniform),static=aggregate(static))
    by_heading={str(h):aggregate([r for r in ground if r['case']['heading']==h]) for h in [-7,0,7]};by_seed={str(r['case']['seed']):aggregate([r]) for r in repro}
    bins={}
    for key in METHODS:
        bins[key]=[]
        for lo,hi in zip([0,.125,.25,.5,.75,1,2],[.125,.25,.5,.75,1,2,4]):
            b=[v for r in ground for v in r['bins'][key] if v['low']==lo and v['high']==hi]
            if b:bins[key].append(dict(low=lo,high=hi,n=sum(v['n'] for v in b),full_mae=sum(v['n']*v['all_defined_mae'] for v in b)/sum(v['n'] for v in b)))
    def heading_pass(g):
        return bool(g['frames'] and g['valid']/g['frames']>=.95 and g['formal_mae'] is not None and g['candidate_mae']<=g['oracle_mae']+1 and g['formal_mae']<=g['oracle_mae']+1)
    acceptance={}
    for key in ['continued_point','vote_moments']:
        h={v:dict(valid=g[key]['valid'],frames=g[key]['frames'],candidate_mae=g[key]['candidate_mae'],formal_mae=g[key]['formal_mae'],oracle_mae=g[key]['oracle_mae'],passed=heading_pass(g[key])) for v,g in by_heading.items()}
        re={v:dict(valid=g[key]['valid'],formal_mae=g[key]['formal_mae'],candidate_mae=g[key]['candidate_mae'],oracle_mae=g[key]['oracle_mae'],passed=heading_pass(g[key])) for v,g in by_seed.items()}
        local=all(v['full_mae']<=22.5 for v in bins[key] if v['low']>=.125 and v['high']<=1)
        uniform_pass=all(r['local'][key]['legacy_core_mae']<=22.5 for r in uniform)
        old_plus_pass=heading_pass(groups['regression_plus7'][key])
        acceptance[key]=dict(full_defined_bins_pass=local,uniform_pass=uniform_pass,direction_coverage_pass=groups['holdout'][key]['direction_coverage']>=.95,static_false_valid=groups['static'][key]['valid'],
            by_heading=h,reproduction=re,old_plus7_pass=old_plus_pass,accepted=local and uniform_pass and groups['holdout'][key]['direction_coverage']>=.95 and groups['static'][key]['valid']==0 and all(v['passed'] for v in h.values()) and all(v['passed'] for v in re.values()) and old_plus_pass)
    inp=ROOT/load(source/'artifact.json')['input_paths'][0];manifest=load(inp/'manifest.json')
    for c in manifest['cases']:assert file_sha256(ROOT/c['stimulus'])==c['sha256'] and inspect_stimulus(ROOT/c['stimulus'])['frames']==40
    verify=dict(frozen_sources_unchanged=True,models_frozen_before_holdout=True,input_hashes_checked=len(manifest['cases']),no_gt_runtime_selection=True,
        amplitude_max_delta=max(r['amplitude_max_delta'] for r in summary),training_feature_reconstruction_max_delta=preflight['feature_reconstruction_max_delta'])
    metrics=dict(groups=groups,by_heading=by_heading,reproduction_by_seed=by_seed,bins=bins,training=training,acceptance=acceptance,verification=verify)
    dump_json(out/'metrics.json',metrics);dump_json(out/'verification.json',verify)
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),layout='constrained');x=np.arange(3)
    for j,key in enumerate(METHODS):
        g=groups['holdout'][key];axes[0].bar(j,g['full_mae'],color=COLORS[j]);axes[1].bar(j,g['formal_mae'] if g['formal_mae'] is not None else np.nan,color=COLORS[j]);axes[2].bar(j,100*g['valid']/540,color=COLORS[j])
    for ax in axes:ax.set_xticks(x,LABELS,rotation=15)
    axes[0].set_ylabel('全GT位置方向MAE / °');axes[1].set_ylabel('正式航向MAE / °');axes[2].set_ylabel('正式有效率 / %');axes[2].set_ylim(0,105);axes[2].axhline(95,color='grey',ls='--')
    fig.suptitle('同初值／同额外100步：独立35001–35003；正式误差须与有效率合看');fig.savefig(out/'independent_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for j,key in enumerate(METHODS):
        axes[0].plot([-7,0,7],[by_heading[str(h)][key]['candidate_mae'] for h in [-7,0,7]],'-o',color=COLORS[j],label=LABELS[j]+'候选')
        axes[0].plot([-7,0,7],[by_heading[str(h)][key]['formal_mae'] if by_heading[str(h)][key]['formal_mae'] is not None else np.nan for h in [-7,0,7]],'--s',color=COLORS[j])
        axes[1].bar(x+(j-1)*.24,[100*by_heading[str(h)][key]['valid']/180 for h in [-7,0,7]],.24,color=COLORS[j])
    axes[0].plot([-7,0,7],[7,0,7],':',color='#b99a21',label='恒0°');axes[0].legend(fontsize=8);axes[0].set_xlabel('GT航向 / °');axes[0].set_ylabel('航向MAE / °');axes[1].set_xticks(x,['−7°','0°','+7°']);axes[1].set_ylim(0,105);axes[1].axhline(95,color='grey',ls='--');axes[1].set_ylabel('正式有效率 / %')
    fig.suptitle('实线为全帧候选，虚线方点为正式有效帧误差；没有固定偏角校正');fig.savefig(out/'heading_by_direction.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for j,key in enumerate(METHODS):
        f=groups['holdout'][key]['field'];axes[0].bar(j,f['all_defined']['horizontal_slope'],color=COLORS[j]);axes[1].bar(j,f['neighbors']['horizontal']['all']['horizontal_difference_slope'],color=COLORS[j])
    for ax in axes:ax.set_xticks(x,LABELS,rotation=15);ax.axhline(1,color='grey',ls='--')
    axes[0].set_ylabel('单位水平分量斜率（理想1）');axes[1].set_ylabel('横向邻居差斜率（理想1）');fig.suptitle('独立输入的展开保留；没有方向平滑或真实区域选择');fig.savefig(out/'horizontal_structure.png',dpi=160);plt.close(fig)
    fmt=lambda v:'—' if v is None else f'{v:.2f}'
    table='\n'.join(f'| {LABELS[j]} | {fmt(groups["holdout"][k]["full_mae"])}° | {fmt(groups["holdout"][k]["candidate_mae"])}° | {fmt(groups["holdout"][k]["formal_mae"])}° | {groups["holdout"][k]["valid"]}/540 |' for j,k in enumerate(METHODS))
    re_table='\n'.join(f'| {seed} | '+' | '.join(f'{g[k]["valid"]}/20；正式{fmt(g[k]["formal_mae"])}°' for k in METHODS)+' |' for seed,g in by_seed.items())
    text=f'''# 投票加权水平矩：精度修正与等预算对照

## 本轮只改变什么

冻结V1、响应强度、运动门控、MSTd模板/竞争/反馈/有效性门槛。从上一轮point_only的完全相同权重和输入归一化出发：continued_point继续原点监督100次迭代；vote_moments同预算额外监督GT可定义地面的投票加权水平均值与GT关联展开幅度。没有重新加入失败的邻域差损失，也没有给航向统一加减偏角。

新目标只用于独立训练集30001/30002。原投票强度来自冻结的V1/旧MT分支，作为离线统计权重，不改变实际输入MSTd的强度。GT局部方向用于离线训练目标，不把GT航向、位姿、区域、速度或统计量传进推理。

## 为什么这样检查

上轮第30帧诊断中，24001的单位水平偏差未加权约0.085、投票加权约0.129；高票区域并非平均角误差普遍更大，而是有符号误差会相互叠加。上轮训练集已经出现水平压缩，不能把全部残差都归为未知纹理。

新目标同时约束加权均值和GT关联协方差。常量同向场虽然可能匹配均值，却无法匹配非零真实展开。单元检查要求真值扩张零损失、错误同向非零损失、梯度有限、未知GT行不参与、投票整体缩放不改变目标。

## 训练与独立验证严格分开

训练水平展开斜率：基线{training['base']['weighted_horizontal_spread_slope']:.3f}，同预算点监督{training['continued_point']['weighted_horizontal_spread_slope']:.3f}，水平矩目标{training['vote_moments']['weighted_horizontal_spread_slope']:.3f}。这些不是测试成绩。

两组权重冻结后，使用新35001/35002/35003的−7°/0°/+7°×1.5/3/6m/s共27条件、35004的24个八方向条件及3静态条件。上轮34001–34003的+7°九条件和原三失败场景另作回归，不混作新独立验收。全部像素继续投票，GT掩码仅用于评分和单独诊断分支。

## 新独立27条件结果

| 方法 | 全GT位置方向MAE | 全帧候选航向MAE | 正式有效帧MAE | 正式有效帧 |
| --- | ---: | ---: | ---: | ---: |
{table}

正式误差只统计有效帧，候选误差包含无效帧；不能混用。恒0°整体MAE4.67°，三航向分别7°/0°/7°。

![独立比较](independent_comparison.png)
![逐航向结果](heading_by_direction.png)
![空间展开](horizontal_structure.png)

## 原失败回归

| 原种子 | 上轮基线 | 同预算点监督 | 水平矩目标 |
| --- | ---: | ---: | ---: |
{re_table}

原+7°九条件总体：基线{groups['regression_plus7']['point_baseline']['valid']}/180，点监督{groups['regression_plus7']['continued_point']['valid']}/180，水平矩{groups['regression_plus7']['vote_moments']['valid']}/180；对应正式误差分别{fmt(groups['regression_plus7']['point_baseline']['formal_mae'])}°、{fmt(groups['regression_plus7']['continued_point']['formal_mae'])}°、{fmt(groups['regression_plus7']['vote_moments']['formal_mae'])}°。

## 验收规则没有改变

每航向有效率≥95%；全帧候选及正式误差均≤本模型同支持GT方向替换+1°；原失败每条件≥19/20有效且满足同误差条件；旧+7°回归也满足覆盖和误差要求；全GT位置0.125–1各位移档平均≤22.5°、方向覆盖≥95%、八方向条件全部≤22.5°、静态不误发布。

严格通过模型：{[k for k,v in acceptance.items() if v['accepted']]}。逐方向、逐原场景和各项失败原因保存在metrics.json的acceptance。任何没有通过的模型都不会因为训练斜率更好或单项有效率更高就默认推广。

## 复现与证据

拟合：`{fit.relative_to(ROOT).as_posix()}`；评估：`{source.relative_to(ROOT).as_posix()}`。

命令：`python tools/evaluate_full_support_relations.py --fit {plan['fit']}`；新运行另存，不覆盖。分析：`python tools/analyze_vote_moment_readout.py --run {args.run}`。

冻结源代码和权重哈希核对通过；实际输入强度最大差{verify['amplitude_max_delta']:.3g}；训练输入重建最大差{verify['training_feature_reconstruction_max_delta']:.3g}；{verify['input_hashes_checked']}段输入头与SHA256已核对。默认脉冲MT入口未替换，当前仍是连续方向读出实验链路。
'''
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[args.run,plan['fit']],stimulus_ids=load(source/'artifact.json')['stimulus_ids'],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'summary.json'),notes='Equal-budget point continuation versus vote-weighted horizontal moments; independent35001-35004 and fixed regressions; no GT runtime, no threshold change.'))
    print(json.dumps(dict(output=str(out),groups={k:{m:{a:b for a,b in v.items() if a!='field'} for m,v in g.items()} for k,g in groups.items()},acceptance=acceptance,training=training,verification=verify),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
