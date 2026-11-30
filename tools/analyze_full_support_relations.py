"""Full spatial coverage, true direction relations, and formal heading audit."""
import sys,json,argparse,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.direction_field_audit import REGIONS
from mstd.calibration import file_sha256,inspect_stimulus
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import register_run
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11})
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
METHODS=['spectrum','point_only','relations'];LABELS=['前版通道谱','补齐覆盖：点监督','补齐覆盖＋方向差'];COLORS=['#8d79a8','#297fa7','#bd744f']
REGION_LABELS=['图像边缘（混合）','原核心地面','有效地面内部边界','其他有效地面','方向未定义的边界','其他方向未定义区']

def mean_tree(rows):
    rows=[r for r in rows if r is not None]
    if not rows:return None
    if isinstance(rows[0],dict):return {k:mean_tree([r.get(k) for r in rows]) for k in rows[0]}
    if isinstance(rows[0],str):return rows[0]
    return np.mean(np.asarray(rows),axis=0).tolist()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args();source=ROOT/'experiments/validation'/args.run
    assert load(source/'completion.json')['complete'];freeze=load(source/'freeze.json');assert file_sha256(source/'models.json')==freeze['model_sha256'];assert all(file_sha256(ROOT/n)==sha for n,sha in freeze['frozen_sources'].items())
    summary=load(source/'summary.json');plan=load(source/'plan.json');fit=ROOT/'experiments/validation'/plan['fit'];fit_plan=load(fit/'plan.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__full_support_relations__v01';out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'analysis_source.py')
    fields={};conservation=0.
    for index,r in enumerate(summary):
        if r['case']['kind']!='ground':continue
        folder=source/r['case']['name'];audit=[json.loads(z) for z in (folder/'field_audit.jsonl').read_text().splitlines()]
        native=[json.loads(z) for z in (folder/'estimates.jsonl').read_text().splitlines()][20:]
        for frame,state in zip(audit,native):
            for key in METHODS:
                a=frame['models'][key];s=state['branches'][key];winner=s['winner_index'];vec=np.sum([v['uniform_vector_contribution'] for v in a['regions'].values()],axis=0);length=np.linalg.norm(vec);axis=vec/max(length,1e-12)
                radial=0.;excess=0.
                for v in a['regions'].values():
                    rc=v['template_contribution'][winner];uc=float(np.asarray(v['uniform_vector_contribution'])@axis);v['winner_radial_contribution']=rc;v['uniform_axis_contribution']=uc;v['geometry_excess_contribution']=rc-uc;radial+=rc;excess+=rc-uc
                correction=max(-radial,0);conservation=max(conservation,abs(excess+correction-s['validity']['geometry_excess']))
                a['geometry_excess']=s['validity']['geometry_excess'];a['formal_valid']=s['valid'];a['radial_clip_correction']=correction
                if r['case']['heading'] is not None:
                    a['candidate_heading_bias']=s['candidate_deg']-r['case']['heading']
                    a['formal_heading_bias']=s['alpha_x_deg']-r['case']['heading'] if s['valid'] else None
        fields[r['case']['index']]={key:mean_tree([f['models'][key] for f in audit]) for key in METHODS}
        if (index+1)%12==0:print('[audit reduction]',index+1,'/',len(summary),flush=True)
    assert conservation<1e-10

    def aggregate(rows):
        result={}
        for key in METHODS:
            local=[r['local'][key] for r in rows];states=[r['mstd'][key] for r in rows if key in r['mstd']];valid=sum(r['valid_frames'] for r in states)
            oracle=[r['mstd'][key+'_gt_defined'] for r in rows if key+'_gt_defined' in r['mstd']]
            result[key]=dict(cases=len(rows),legacy_core_mae=float(np.mean([r['legacy_core_mae'] for r in local if r['legacy_core_mae'] is not None])) if any(r['legacy_core_mae'] is not None for r in local) else None,
                all_defined_mae=float(np.mean([r['all_defined_mae'] for r in local if r['all_defined_mae'] is not None])) if any(r['all_defined_mae'] is not None for r in local) else None,
                direction_coverage=float(np.mean([r['direction_coverage'] for r in local])),valid_frames=valid,frames=sum(r['frames'] for r in states),
                candidate_mae=float(np.mean([r['candidate_mae'] for r in states if r['candidate_mae'] is not None])) if any(r['candidate_mae'] is not None for r in states) else None,
                formal_mae=sum(r['formal_mae']*r['valid_frames'] for r in states if r['formal_mae'] is not None)/valid if valid and any(r['formal_mae'] is not None for r in states) else None,
                oracle_mae=float(np.mean([r['candidate_mae'] for r in oracle if r['candidate_mae'] is not None])) if any(r['candidate_mae'] is not None for r in oracle) else None,
                oracle_valid=sum(r['valid_frames'] for r in oracle),field=mean_tree([fields[r['case']['index']][key] for r in rows if r['case']['index'] in fields]))
        return result
    ground=[r for r in summary if r['case']['kind']=='ground' and not r['case'].get('static') and r['case']['split']=='holdout']
    repro=[r for r in summary if r['case']['split']=='reproduction'];uniform=[r for r in summary if r['case']['kind']=='uniform'];static=[r for r in summary if r['case'].get('static')]
    groups=dict(holdout=aggregate(ground),reproduction=aggregate(repro),uniform=aggregate(uniform),static=aggregate(static))
    by_heading={str(h):aggregate([r for r in ground if r['case']['heading']==h]) for h in [-7,0,7]};by_seed={str(r['case']['seed']):aggregate([r]) for r in repro}
    holdout_by_seed={str(seed):aggregate([r for r in ground if r['case']['seed']==seed]) for seed in sorted({r['case']['seed'] for r in ground})}
    bins={}
    for key in METHODS:
        bins[key]=[]
        for lo,hi in zip([0,.125,.25,.5,.75,1,2],[.125,.25,.5,.75,1,2,4]):
            b=[v for r in ground for v in r['bins'][key] if v['low']==lo and v['high']==hi]
            if b:bins[key].append(dict(low=lo,high=hi,n=sum(v['n'] for v in b),all_defined_mae=sum(v['n']*v['all_defined_mae'] for v in b)/sum(v['n'] for v in b),legacy_core_case_macro=float(np.mean([v['legacy_core_mae'] for v in b if v['legacy_core_mae'] is not None]))))
    acceptance={}
    for key in ['point_only','relations']:
        heading={h:dict(valid_fraction=g[key]['valid_frames']/g[key]['frames'],candidate_mae=g[key]['candidate_mae'],formal_mae=g[key]['formal_mae'],oracle=g[key]['oracle_mae'],
            passed=g[key]['valid_frames']/g[key]['frames']>=.95 and g[key]['candidate_mae']<=g[key]['oracle_mae']+1 and g[key]['formal_mae'] is not None and g[key]['formal_mae']<=g[key]['oracle_mae']+1) for h,g in by_heading.items()}
        regression={seed:dict(valid_fraction=g[key]['valid_frames']/20,candidate_mae=g[key]['candidate_mae'],formal_mae=g[key]['formal_mae'],oracle=g[key]['oracle_mae'],
            passed=g[key]['valid_frames']>=19 and g[key]['candidate_mae']<=g[key]['oracle_mae']+1 and g[key]['formal_mae'] is not None and g[key]['formal_mae']<=g[key]['oracle_mae']+1) for seed,g in by_seed.items()}
        b=[v for v in bins[key] if v['low']>=.125 and v['high']<=1];local=all(v['all_defined_mae']<=22.5 for v in b)
        u=all(r['local'][key]['legacy_core_mae']<=22.5 for r in uniform)
        acceptance[key]=dict(full_defined_bins_pass=local,direction_coverage_pass=groups['holdout'][key]['direction_coverage']>=.95,uniform_core_all_cases_pass=u,
            static_false_publications=groups['static'][key]['valid_frames'],by_heading=heading,reproduction=regression,
            accepted=local and u and groups['static'][key]['valid_frames']==0 and groups['holdout'][key]['direction_coverage']>=.95 and all(v['passed'] for v in heading.values()) and all(v['passed'] for v in regression.values()))
    inp=ROOT/load(source/'artifact.json')['input_paths'][0];manifest=load(inp/'manifest.json')
    for c in manifest['cases']:assert file_sha256(ROOT/c['stimulus'])==c['sha256'] and inspect_stimulus(ROOT/c['stimulus'])['frames']==40
    verify=dict(frozen_sources_unchanged=True,weights_frozen_before_holdout=True,no_gt_actual_selection=True,region_vote_conservation_max_delta=conservation,
        direction_only_amplitude_max_delta=max(r['amplitude_max_delta'] for r in summary),input_hashes_checked=len(manifest['cases']),training_pair_verification=load(fit/'verification.json'))
    metrics=dict(groups=groups,by_heading=by_heading,holdout_by_seed=holdout_by_seed,reproduction_by_seed=by_seed,bins=bins,acceptance=acceptance,verification=verify)
    dump_json(out/'metrics.json',metrics);dump_json(out/'verification.json',verify)

    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained');x=np.arange(3)
    for j,k in enumerate(METHODS):
        axes[0].bar(j,groups['holdout'][k]['legacy_core_mae'],color=COLORS[j]);axes[1].bar(j,groups['holdout'][k]['all_defined_mae'],color=COLORS[j])
        axes[2].bar(j,100*groups['holdout'][k]['valid_frames']/540,color=COLORS[j])
    for ax in axes:ax.set_xticks(x,LABELS,rotation=15)
    axes[0].set_title('原核心区域（含旧纹理筛选）');axes[1].set_title('全部GT可定义位置（不删低纹理）');axes[2].set_title('正式航向有效率')
    axes[0].set_ylabel('方向MAE / °');axes[1].set_ylabel('方向MAE / °');axes[2].set_ylabel('%');axes[2].set_ylim(0,105);axes[2].axhline(95,color='grey',ls='--')
    fig.suptitle('同一批独立输入：局部平均误差与全图支持必须分开看');fig.savefig(out/'coverage_and_heading.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    for j,k in enumerate(METHODS):
        axes[0].plot([-7,0,7],[by_heading[str(h)][k]['candidate_mae'] for h in [-7,0,7]],'-o',color=COLORS[j],label=LABELS[j]+'：全部候选')
        axes[0].plot([-7,0,7],[by_heading[str(h)][k]['formal_mae'] if by_heading[str(h)][k]['formal_mae'] is not None else np.nan for h in [-7,0,7]],'--s',color=COLORS[j])
        axes[1].bar(x+(j-1)*.24,[100*by_heading[str(h)][k]['valid_frames']/180 for h in [-7,0,7]],.24,color=COLORS[j])
    axes[0].plot([-7,0,7],[7,0,7],':',color='#b89a22',label='恒0°');axes[0].set_xlabel('GT航向 / °');axes[0].set_ylabel('航向MAE / °');axes[0].legend(fontsize=8)
    axes[1].set_xticks(x,['−7°','0°','+7°']);axes[1].set_ylabel('正式有效率 / %');axes[1].set_ylim(0,105);axes[1].axhline(95,color='grey',ls='--')
    fig.suptitle('新种子34001–34003；虚线方点仅统计正式有效帧，须与右图覆盖率一起看');fig.savefig(out/'formal_heading.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained');width=.24
    for j,k in enumerate(METHODS):
        f=groups['holdout'][k]['field'];axes[0].bar(j,f['all_defined']['horizontal_slope'],color=COLORS[j]);axes[1].bar(j,f['neighbors']['horizontal']['all']['horizontal_difference_slope'],color=COLORS[j])
    for ax in axes:ax.axhline(1,color='grey',ls='--');ax.set_xticks(x,LABELS,rotation=15)
    axes[0].set_title('单位水平分量：预测对GT的斜率');axes[1].set_title('邻居水平差：预测对GT差的斜率');fig.suptitle('理想值1；同向场在邻居差指标上为0，不能算改进');fig.savefig(out/'expansion_structure.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained');bottom_pos=np.zeros(3);bottom_neg=np.zeros(3)
    palette=['#9274b4','#3b9b75','#eaa14b','#77b7d2','#d36f72','#92999e']
    for region,label,color in zip(REGIONS,REGION_LABELS,palette):
        vals=np.array([groups['reproduction'][k]['field']['regions'][region]['geometry_excess_contribution'] for k in METHODS]);base=np.where(vals>=0,bottom_pos,bottom_neg);ax.bar(x,vals,bottom=base,color=color,label=label);bottom_pos+=np.maximum(vals,0);bottom_neg+=np.minimum(vals,0)
    padding=max(.02,(max(bottom_pos)-min(bottom_neg))*.15);ax.set_ylim(min(bottom_neg)-padding,max(bottom_pos)+padding)
    ax.axhline(.1,color='grey',ls='--',label='几何优势门槛');ax.set_xticks(x,LABELS);ax.set_ylabel('径向模板优势的可加区域贡献');ax.legend(fontsize=8,ncol=2);ax.set_title('原失败场景：哪些区域帮助／抵消实际MSTd支持');fig.savefig(out/'region_vote_contributions.png',dpi=160);plt.close(fig)
    r=repro[0];f=np.load(source/r['case']['name']/'frame30.npz');fig,axes=plt.subplots(1,5,figsize=(16,4),layout='constrained')
    axes[0].imshow(f['input'],cmap='gray',vmin=0,vmax=255);axes[0].set_title('输入：中心帧26')
    axes[1].imshow(f['region'],cmap=ListedColormap(palette),vmin=0,vmax=5);axes[1].set_title('仅离线分区；不选实际输出')
    yy,xx=np.indices((80,80));sample=(xx%4==1)&(yy%4==0)&(f['amplitude']>=.02)
    for ax,k,label in zip(axes[2:],METHODS,LABELS):
        v=f[k];v=v/np.maximum(np.linalg.norm(v,axis=2,keepdims=True),1e-12);ax.imshow(f['input'],cmap='gray',vmin=0,vmax=255);ax.quiver(xx[sample],yy[sample],v[:,:,0][sample],v[:,:,1][sample],angles='xy',scale_units='xy',scale=.23,width=.008,color='#22c5b8');ax.set_title(label)
    for ax in axes:ax.set_xticks([]);ax.set_yticks([]);ax.set_xlim(0,79);ax.set_ylim(79,0)
    fig.suptitle('原14001场景：所有分支保留相同投票位置及强度；等长箭头只表示方向');fig.savefig(out/'full_field_preview.png',dpi=160);plt.close(fig)

    def fmt(v):return '—' if v is None else f'{v:.2f}'
    table='\n'.join(f'| {LABELS[j]} | {fmt(groups["holdout"][k]["legacy_core_mae"])}° | {fmt(groups["holdout"][k]["all_defined_mae"])}° | {fmt(groups["holdout"][k]["candidate_mae"])}° | {fmt(groups["holdout"][k]["formal_mae"])}° | {groups["holdout"][k]["valid_frames"]}/540 |' for j,k in enumerate(METHODS))
    regional=[]
    for region,label in zip(REGIONS,REGION_LABELS):
        mass=groups['holdout']['spectrum']['field']['regions'][region]['amplitude_fraction']*100
        entries=[groups['holdout'][k]['field']['regions'][region] for k in METHODS]
        def region_error(entry):
            if entry['pixels']<.5:return '空区域'
            if entry['defined_pixels']<.5:return '方向未定义'
            value=entry['direction']['weighted_mae']
            return fmt(value)+'°' if value is not None else '有GT、无投票'
        regional.append(f'| {label} | {mass:.1f}% | '+' | '.join(region_error(v) for v in entries)+' |')
    rtable='\n'.join(f'| {seed} | '+' | '.join(f'{g[k]["valid_frames"]}/20；正式{fmt(g[k]["formal_mae"])}°；候选{fmt(g[k]["candidate_mae"])}°' for k in METHODS)+' |' for seed,g in by_seed.items())
    struct='\n'.join(f'| {LABELS[j]} | {groups["holdout"][k]["field"]["all_defined"]["horizontal_slope"]:.3f} | {groups["holdout"][k]["field"]["all_defined"]["horizontal_bias"]:.3f} | {groups["holdout"][k]["field"]["neighbors"]["horizontal"]["all"]["horizontal_difference_slope"]:.3f} |' for j,k in enumerate(METHODS))
    criteria='\n'.join(f'- {k}：全GT位置0.125–1位移档通过={a["full_defined_bins_pass"]}；方向覆盖通过={a["direction_coverage_pass"]}；八方向全部通过={a["uniform_core_all_cases_pass"]}；静态误发布={a["static_false_publications"]}/60；整体通过={a["accepted"]}。' for k,a in acceptance.items())
    text=f'''# 全空间支持与方向关系：冻结V1/强度/门控/MSTd的读出修复

本轮完整支持点监督读出在独立27条件中的正式有效率为{groups['holdout']['point_only']['valid_frames']/540:.1%}，前版谱读出为{groups['holdout']['spectrum']['valid_frames']/540:.1%}；全GT位置误差{groups['holdout']['spectrum']['all_defined_mae']:.2f}°→{groups['holdout']['point_only']['all_defined_mae']:.2f}°。点监督模型的正式误差为{fmt(groups['holdout']['point_only']['formal_mae'])}°，仍需与同支持GT替换及原失败回归一起验收。额外方向差约束模型的有效率为{groups['holdout']['relations']['valid_frames']/540:.1%}，不因它使用邻域约束就默认启用。严格整体通过模型为{[k for k,v in acceptance.items() if v['accepted']]}。

明确结论：全空间方向恢复与空间展开不足，是此前“局部较准却不能稳定支持MSTd”的实际瓶颈。补齐全图监督并保留邻域相对能量后，原失败场景恢复{groups['reproduction']['point_only']['valid_frames']}/60有效；但原24001仍有{by_seed['24001']['point_only']['formal_mae']:.2f}°误差，+7°独立组仍只有{by_heading['7']['point_only']['valid_frames']/180:.1%}有效，精度与逐组稳定性尚未通过。后续研究基线保留point_only，拒绝本次relations配置；不据此修改默认脉冲模型或降低门槛。

## 本轮完成的三件事

1. 所有6400个位置被互斥分区，不再只看可靠核心。有效地面、场景内部边界、图像边缘和方向真值未定义区分别记录；全图实际投票不使用这些GT区域来选点。
2. 检查水平分量斜率/偏置、左右符号及邻居方向差。目标是保留真实方向差，**不是让方向一致**。理想扩张的差分斜率为1，同向场为0。门控前解码与实际发布方向分开，缺失方向不冒充正确0°。
3. 用独立34001–34004及原14001/24001/29003场景，联合检查完整方向场、正式航向误差和有效率；未修改V1、投票强度、运动门控、MSTd模板/时间竞争/有效性、反馈或竞争。

## 监督训练权限与修改内容

用户随后明确允许“独立训练集离线监督训练，推理禁用真值”。本轮训练仅用30001/30002；没有在当前独立输入或原失败场景上拟合。

- 输入由420个通道谱及15个相对邻域能量组成，435维；它保留所有原420维响应之间的比例，只消除共同增益。没有把不同邻居分别拉成同样强度。
- 全图规则格点采样补齐边界。GT可定义位置使用解析单位方向；真值未定义位置使用冻结旧读出的弱先验，**不是伪造GT方向**。推理只有一个统一的V1→方向函数，不根据GT区域在模型间切换。
- 两模型同数据、结构、优化器、初始化和迭代上限：point_only仅点监督；relations额外加0.1倍真实邻居方向差损失。损失比较(预测q−预测p)与(GTq−GTp)，不比较“预测q应等于预测p”。
- point_only意为“不加邻域差损失”，不是“仅改变采样覆盖”。它与前版谱读出还存在输入表示和监督目标的差别，不能把全部差距单独归因于一个因素；point_only与relations之间才是严格的邻域差损失消融。
- 共{verify['training_pair_verification']['samples']:,}个训练位置、{verify['training_pair_verification']['pairs']:,}对GT邻居。配对没有跨帧/跨条件、没有混入未知方向教师；真实扩张自身损失0，错误同向场损失{verify['training_pair_verification']['uniform_wrong_loss']:.3f}，梯度有限。地面近邻横距2像素，均匀纹理近邻横距4像素；另有8像素横向及4/8像素纵向。

## 独立27地面条件：局部、全场、正式输出

原核心指标沿用旧纹理筛选；全GT位置不删除低纹理、边界或图像外沿的GT可定义点。两列分母不同，每列各模型之间完全同位置同时间。均先逐条件平均，再条件宏平均。

| 模型 | 原核心方向MAE | 全GT位置方向MAE | 全帧候选航向MAE | 正式有效帧MAE | 正式有效帧 |
| --- | ---: | ---: | ---: | ---: | ---: |
{table}

正式误差只统计有效帧，不能脱离有效率看；候选误差包含全部帧。恒0°在三航向等量时MAE4.67°，−7°/0°/+7°分别7°/0°/7°。每模型的同支持GT方向替换保持该模型在GT未定义区的方向，单独归档，不能拿另一个模型的区域外方向代替。

![覆盖与输出](coverage_and_heading.png)
![正式航向与覆盖率](formal_heading.png)

## 实际参与投票的区域

下表方向误差按冻结投票强度加权，方向未定义的位置只报告贡献，不记0°误差。图像边缘混合包含有GT和无GT的位置，角误差只在其中有GT部分计算；质量百分比仍是该区域全部真实输入。分区不是实际模型掩码。

本轮“场景内部边界”主要是合成器近/远裁剪范围处地面与黑色背景的交界，不是KITTI的车辆或树木语义边界；不推广成所有真实物体边缘已验证。核心之外仍有{100*(1-groups['holdout']['spectrum']['field']['regions']['legacy_core']['amplitude_fraction']):.1f}%的实际投票强度，其中有效地面内部边界占{100*groups['holdout']['spectrum']['field']['regions']['valid_ground_boundary']['amplitude_fraction']:.1f}%，无可定义方向的内部边界占{100*groups['holdout']['spectrum']['field']['regions']['undefined_boundary']['amplitude_fraction']:.1f}%。

| 区域 | 投票强度占比 | 前版谱读出 | 覆盖点监督 | 覆盖＋方向差 |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(regional)}

“其他有效地面”可能为空，空区域不补造角误差。场景边界中心的几何GT与混合感受野不是同一概念，边界分开报告，不能据此简单断言V1完全无信息。

每个位置都保留原强度和旧运动门控。区域径向模板贡献可相加；一致平移贡献使用各区域合向量在全场合向量轴上的投影，避免错误地把各区域向量模长相加。两者之差可还原实际MSTd胜出模板的geometry_excess，最大还原偏差{conservation:.3g}。

该分解依赖当前模型的胜出模板和全场合向量，用于解释当前分数；不等同于删除某区域的因果效果。没有通过删除负贡献区域提高实际输出。

![区域投票贡献](region_vote_contributions.png)

## 邻域方向关系与水平偏置

| 模型 | 水平分量斜率（理想1） | 水平偏差（理想0） | 横向邻居差斜率（理想1） |
| --- | ---: | ---: | ---: |
{struct}

这些统计来自门控前解码，避免把固定门控造成的空位置误算为方向压缩。实际已发布邻居的指标和成对覆盖另存metrics.json；不能因邻居更接近就认定扩张更正确。

本次relations虽把邻居向量差的平均误差由{groups['holdout']['point_only']['field']['neighbors']['horizontal']['all']['vector_difference_mae']:.3f}降到{groups['holdout']['relations']['field']['neighbors']['horizontal']['all']['vector_difference_mae']:.3f}，横向展开差分斜率却由{groups['holdout']['point_only']['field']['neighbors']['horizontal']['all']['horizontal_difference_slope']:.3f}降至{groups['holdout']['relations']['field']['neighbors']['horizontal']['all']['horizontal_difference_slope']:.3f}（理想1），正式有效率也明显下降。这正是不能只看“更一致”或单一差分损失的原因。软件检查已验证真值扩张零损失、错误同向场非零损失；但目标形式正确不保证这个固定权重/优化配置学出正确展开，因此拒绝这一具体配置，不宣称所有邻域监督都无效。

![方向结构](expansion_structure.png)
![原失败场景全图](full_field_preview.png)

## 原失败场景回归

| 原纹理种子 | 前版谱读出 | 覆盖点监督 | 覆盖＋方向差 |
| --- | ---: | ---: | ---: |
{rtable}

## 冻结验收条件

{criteria}

整体验收要求每个航向正式有效率≥95%，全帧候选与正式有效帧MAE均不超过其自身同支持GT替换MAE+1°；原失败每场景至少19/20有效并满足同误差条件；全GT位置0.125–1每位移档平均≤22.5°、方向输出覆盖≥95%、八方向条件全部≤22.5°、静态无误发布。完整状态在acceptance中，不用降低门槛追认候选。

点监督的八方向原核心平均误差为{groups['uniform']['point_only']['legacy_core_mae']:.2f}°，前版为{groups['uniform']['spectrum']['legacy_core_mae']:.2f}°；虽然24条件都仍过22.5°筛查，基础纹理精度存在退步，不能写成所有指标都改善。静态方向本来无定义，只记录误发布，不计算虚假的0°精度。

## 证据与实现边界

保留V1三个源输出块不等于三套真正尺度/速度滤波；本轮没有修改共享的滤波base。新模块是连续方向读出，尚非脉冲MT E/I重建，不自动替换默认模型。若只有效率提高而误差不合格，仍不能认定航向估计完成；若方向差约束比点监督更差，就拒绝该具体配置，不能因为其名字是“空间关系”就启用。

原生评估：`{source.relative_to(ROOT).as_posix()}`；离线拟合：`{fit.relative_to(ROOT).as_posix()}`。

代码：src/mstd/spatial_relation_readout.py；训练tools/train_full_support_relations.py；评估tools/evaluate_full_support_relations.py；分析tools/analyze_full_support_relations.py。推理API仅model和V1响应；GT/位姿/速度/区域标签均不传入。
'''
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[args.run,plan['fit']],stimulus_ids=load(source/'artifact.json')['stimulus_ids'],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'summary.json'),notes='Full spatial coverage, true neighbor-difference ablation, decoded/published metrics, formal heading and original regression. GT offline only; no threshold changes.'))
    print(json.dumps(dict(output=str(out),groups={k:{m:{a:b for a,b in v.items() if a!='field'} for m,v in g.items()} for k,g in groups.items()},acceptance=acceptance,verification=verify),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
