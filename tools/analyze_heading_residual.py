"""Heading-level assessment: frozen actual branches, matched oracles and zero."""
import sys,json,argparse,shutil,csv
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from analyze_full_support_relations import mean_tree
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256,inspect_stimulus
from run_mt_spatial_controls import register_run
import matplotlib.pyplot as plt
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
ACTUAL=['baseline','candidate'];BRANCHES=ACTUAL+['baseline_gt_defined','candidate_gt_defined'];LABELS={'baseline':'原8纹理方向→MSTd','candidate':'残差方向→同一MSTd','baseline_gt_defined':'原版同支持GT方向','candidate_gt_defined':'新版同支持GT方向'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args();source=ROOT/'experiments/validation'/args.run
    assert load(source/'completion.json')['complete'];fr=load(source/'freeze.json');assert file_sha256(source/'candidate_model.json')==fr['candidate_sha256'] and all(file_sha256(ROOT/p)==s for p,s in fr['frozen_sources'].items())
    plan=load(source/'plan.json');fit=ROOT/'experiments/validation'/plan['fit'];assert file_sha256(fit/'models.json')==fr['fit_weights_sha256']
    summary=load(source/'summary.json');states={}
    for r in summary:
        case=r['case'];rows=[json.loads(z) for z in (source/case['name']/'estimates.jsonl').read_text().splitlines()];assert len(rows)==40
        states[case['run_case_index']]=rows
        path=ROOT/case['path'];assert file_sha256(path)==case['sha256'] and inspect_stimulus(path)['frames']==40
        monitor=source/case['name']/'monitors/mt_vectors';meta=load(monitor/'metadata.json');assert meta['shape']==[40,2,2,80,80] and (monitor/'values.f32').stat().st_size==int(np.prod(meta['shape']))*4
        assert file_sha256(monitor/'values.f32')==meta['values_sha256']
        sample=np.memmap(monitor/'values.f32',mode='r',dtype='<f4',shape=tuple(meta['shape']));assert np.isfinite(sample).all();np.testing.assert_allclose(np.linalg.norm(sample[:,0],axis=1),np.linalg.norm(sample[:,1],axis=1),atol=1e-7)
    def aggregate(rows,window='stable'):
        result={}
        for branch in BRANCHES:
            ss=[r[window][branch] for r in rows];n=sum(s['valid_frames'] for s in ss);frames=sum(s['frames'] for s in ss);moving=all(r['case']['heading'] is not None for r in rows);common=[];all_errors=[];candidate=[];bias=[]
            for r in rows:
                gt=r['case']['heading']
                if gt is None:continue
                frameset=states[r['case']['run_case_index']][20:] if window=='stable' else states[r['case']['run_case_index']]
                for frame in frameset:
                    b=frame['branches'];s=b[branch];candidate.append(abs(s['candidate_deg']-gt));bias.append(s['candidate_deg']-gt)
                    if s['valid']:all_errors.append(abs(s['alpha_x_deg']-gt))
                    if b['baseline']['valid'] and b['candidate']['valid'] and s['valid']:common.append(abs(s['alpha_x_deg']-gt))
            result[branch]=dict(cases=len(rows),frames=frames,valid=n,coverage=n/frames if frames else None,
                candidate_mae=float(np.mean(candidate)) if candidate else None,candidate_bias=float(np.mean(bias)) if bias else None,
                formal_mae=float(np.mean(all_errors)) if all_errors else None,formal_p95=float(np.percentile(all_errors,95)) if all_errors else None,
                common_valid=len(common),common_valid_mae=float(np.mean(common)) if common else None,
                formal_within1=sum(s['formal_within1'] for s in ss),formal_within3=sum(s['formal_within3'] for s in ss),formal_within5=sum(s['formal_within5'] for s in ss),
                constant_zero_mae=sum(abs(r['case']['heading'])*r[window][branch]['frames'] for r in rows)/frames if moving and frames else None,
                rejections={reason:sum(s['rejected_by'][reason] for s in ss) for reason in ['evidence','active_fraction','template_score','geometry_excess']},
                mean_geometry_excess=float(np.mean([s['mean_geometry_excess'] for s in ss])) if ss else None)
        return result
    moving=[r for r in summary if r['case']['heading'] is not None];fresh=[r for r in moving if r['case']['split']=='holdout'];difficult=[r for r in moving if r['case']['split']=='regression_texture'];original=[r for r in moving if r['case']['split']=='reproduction'];static=[r for r in summary if r['case']['heading'] is None]
    groups={n:aggregate(r) for n,r in [('moving_all',moving),('heldout27',fresh),('difficult9',difficult),('original3',original),('static3',static)]}
    all_frames={n:aggregate(r,'all_frames') for n,r in [('moving_all',moving),('static3',static)]}
    by_heading={str(h):aggregate([r for r in fresh if r['case']['heading']==h]) for h in [-7,0,7]};by_speed={str(s):aggregate([r for r in fresh if r['case']['speed']==s]) for s in [1.5,3,6]}
    def passes(actual,oracle):return bool(actual['coverage']>=.95 and actual['candidate_mae'] is not None and actual['formal_mae'] is not None and actual['candidate_mae']<=oracle['candidate_mae']+1 and actual['formal_mae']<=oracle['candidate_mae']+1)
    per_case=[]
    for r in moving:
        g=aggregate([r]);entry=dict(seed=r['case']['seed'],heading=r['case']['heading'],speed=r['case']['speed'],split=r['case']['split'],folder=r['case']['name'])
        for b in ACTUAL:entry[b]=dict(**g[b],matched_oracle_mae=g[b+'_gt_defined']['candidate_mae'],passed=passes(g[b],g[b+'_gt_defined']))
        per_case.append(entry)
    accepted={}
    for b in ACTUAL:
        h={k:passes(v[b],v[b+'_gt_defined']) for k,v in by_heading.items()};ori={str(v['seed']):v[b]['passed'] for v in per_case if v['split']=='reproduction'};hard=sum(v[b]['passed'] for v in per_case if v['split']=='regression_texture')
        accepted[b]=dict(heldout_heading=h,heldout_cases_passed=sum(v[b]['passed'] for v in per_case if v['split']=='holdout'),heldout_cases=27,
            original_cases=ori,difficult_cases_passed=hard,difficult_cases=9,stable_static_false_publications=groups['static3'][b]['valid'],including_warmup_static_false_publications=all_frames['static3'][b]['valid'],
            complete_suite_passed=all(h.values()) and all(ori.values()) and hard==9 and groups['static3'][b]['valid']==0)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__residual_heading__v01';out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'analysis_source.py')
    dump_json(out/'metrics.json',dict(groups=groups,all_frames=all_frames,by_heading=by_heading,by_speed=by_speed,per_case=per_case,heading_acceptance=accepted))
    fields=['split','seed','heading','speed']+[f'{b}_{k}' for b in ACTUAL for k in ['candidate_mae','formal_mae','valid','frames','matched_oracle_mae','passed']]
    with (out/'heading_cases.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for c in per_case:writer.writerow({k:c[k] for k in fields[:4]}|{f'{b}_{k}':c[b][k] for b in ACTUAL for k in ['candidate_mae','formal_mae','valid','frames','matched_oracle_mae','passed']})
    selected=['moving_all','heldout27','difficult9','original3'];group_labels=['全部平移39段','训练独立27段','困难纹理9段','原场景3段'];colors=['#5687af','#2d9a78'];fig,axes=plt.subplots(1,3,figsize=(15,4.7),layout='constrained');x=np.arange(4)
    for j,b in enumerate(ACTUAL):
        axes[0].bar(x+(j-.5)*.28,[groups[g][b]['candidate_mae'] for g in selected],.28,color=colors[j],label=LABELS[b])
        axes[1].bar(x+(j-.5)*.28,[groups[g][b]['formal_mae'] if groups[g][b]['formal_mae'] is not None else np.nan for g in selected],.28,color=colors[j])
        axes[2].bar(x+(j-.5)*.28,[100*groups[g][b]['coverage'] for g in selected],.28,color=colors[j])
        for i,g in enumerate(selected):
            if groups[g][b]['formal_mae'] is None:axes[1].text(i+(j-.5)*.28,.05,'无正式输出',rotation=90,ha='center',va='bottom',fontsize=8,color=colors[j])
    axes[0].plot(x,[groups[g]['baseline']['constant_zero_mae'] for g in selected],':o',color='#bd9a22',label='恒输出0°');axes[0].legend(fontsize=8)
    for ax in axes:ax.set_xticks(x,group_labels,rotation=12,fontsize=9)
    axes[0].set_ylabel('全部帧候选航向MAE / °');axes[1].set_ylabel('正式有效帧航向MAE / °');axes[2].set_ylabel('正式有效率 / %');axes[2].set_ylim(0,105);axes[2].axhline(95,color='grey',ls='--');fig.suptitle('同一完整输入和MSTd：未发布不是0°；正式误差与覆盖必须合看');fig.savefig(out/'heading_summary.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for j,b in enumerate(ACTUAL):
        axes[0].plot([-7,0,7],[by_heading[str(h)][b]['candidate_mae'] for h in [-7,0,7]],'-o',color=colors[j],label=LABELS[b]+'候选')
        axes[0].plot([-7,0,7],[by_heading[str(h)][b]['formal_mae'] if by_heading[str(h)][b]['formal_mae'] is not None else np.nan for h in [-7,0,7]],'--s',color=colors[j])
        axes[1].bar(np.arange(3)+(j-.5)*.3,[100*by_heading[str(h)][b]['coverage'] for h in [-7,0,7]],.3,color=colors[j])
    axes[0].plot([-7,0,7],[7,0,7],':',color='#bd9a22',label='恒0°');axes[0].legend(fontsize=8);axes[0].set_xlabel('GT相机平移水平航向 / °');axes[0].set_ylabel('航向MAE / °');axes[1].set_xticks(range(3),['−7°','0°','+7°']);axes[1].set_ylim(0,105);axes[1].axhline(95,color='grey',ls='--');axes[1].set_ylabel('正式有效率 / %');fig.suptitle('27个训练独立条件：实线候选／虚线正式；同一组未再调权重');fig.savefig(out/'heading_by_direction.png',dpi=170);plt.close(fig)
    examples=[next(r for r in summary if r['case']['seed']==seed and r['case']['heading']==h and r['case']['speed']==3) for seed,h in [(35002,0),(24001,0),(43002,7)]]
    fig,axes=plt.subplots(3,2,figsize=(14,10),layout='constrained')
    for i,r in enumerate(examples):
        c=r['case'];frames=states[c['run_case_index']][20:];xx=np.arange(20,40);gt=c['heading']
        for ax in axes[i]:ax.axhline(gt,color='#bd9a22',lw=2,label='GT平移航向');ax.set_xlabel('已处理帧');ax.set_ylabel('相机水平平移航向 / °')
        for j,b in enumerate(ACTUAL):
            axes[i,0].plot(xx,[f['branches'][b]['alpha_x_deg'] if f['branches'][b]['valid'] else np.nan for f in frames],'-o',markersize=3,color=colors[j],label=LABELS[b])
            axes[i,1].plot(xx,[f['branches'][b]['candidate_deg'] for f in frames],'-o',markersize=3,color=colors[j],label=LABELS[b]+'未门控候选')
        axes[i,0].set_title(f'种子{c["seed"]}／GT{gt}°：正式输出；旧{r["stable"]["baseline"]["valid_frames"]}/20→新{r["stable"]["candidate"]["valid_frames"]}/20；无效留空',fontsize=10)
        axes[i,1].set_title('全部候选（含被拒绝帧），不当作正式输出',fontsize=10)
    axes[0,0].legend(fontsize=8);axes[0,1].legend(fontsize=8);fig.suptitle('固定示例完整时序的稳定窗口：两侧曲线含义分开，不把空白当0°');fig.savefig(out/'heading_sequences.png',dpi=170);plt.close(fig)
    fmt=lambda v:'—' if v is None else f'{v:.2f}'
    table='\n'.join(f'| {name} | {LABELS[b]} | {fmt(groups[g][b]["candidate_mae"])}° | {fmt(groups[g][b]["formal_mae"])}° | {groups[g][b]["valid"]}/{groups[g][b]["frames"]} | {fmt(groups[g][b]["common_valid_mae"])}° | {fmt(groups[g][b]["constant_zero_mae"])}° |' for name,g in zip(group_labels,selected) for b in ACTUAL)
    htable='\n'.join(f'| {h}° | '+ ' | '.join(f'{fmt(g[b]["candidate_mae"])}°／{fmt(g[b]["formal_mae"])}°／{g[b]["valid"]}/{g[b]["frames"]}' for b in ACTUAL)+f' | {fmt(g["candidate_gt_defined"]["candidate_mae"])}° | {abs(int(h))}° |' for h,g in by_heading.items())
    orig_table='\n'.join(f'| {v["seed"]} | {fmt(v["baseline"]["formal_mae"])}° | {fmt(v["candidate"]["formal_mae"])}° | {v["baseline"]["valid"]}/20→{v["candidate"]["valid"]}/20 | {v["candidate"]["passed"]} |' for v in per_case if v['split']=='reproduction')
    old,new=groups['moving_all']['baseline'],groups['moving_all']['candidate'];benefit=new['candidate_mae']<old['candidate_mae'];coverage=new['coverage']>=old['coverage'];common_better=new['common_valid_mae'] is not None and new['common_valid_mae']<old['common_valid_mae']
    verdict=('候选误差、覆盖率和共同有效帧误差均改善' if benefit and coverage and common_better else '端到端结果存在收益与取舍，需逐项看误差和覆盖')
    report=f'''# 冻结残差方向读出→MSTd：完整序列航向对照

## 本轮回答的就是航向效果

**{verdict}。** 原方向与新方向使用同一MSTd、输入、证据强度、门控、模板、时间积分和发布阈值，没有重训。旧50%局部恢复目标不参与本轮航向评估；它没有被改写成“已通过”，也不再阻止本次端到端测量。

全部平移39段：全帧候选MAE{old['candidate_mae']:.2f}°→{new['candidate_mae']:.2f}°；正式有效率{100*old['coverage']:.1f}%→{100*new['coverage']:.1f}%；相同共同有效{new['common_valid']}帧的正式MAE{fmt(old['common_valid_mae'])}°→{fmt(new['common_valid_mae'])}°。正式全部有效帧MAE另列，因覆盖不同不能单独比较。

**范围：** 连续研究分支V1→方向读出→九模板MSTd的完整时序；不是默认脉冲E/I全模型或真实KITTI/SLAM位姿验收。航向是相机坐标系平移向量的水平角atan(Tx/Tz)，不是车身转向角、图像局部方向、速度或世界坐标yaw。本轮纯平移，无相机旋转。

## 数据、时间与公平性

复用已有42段80×80、50ms、40帧输入：35002困难纹理9段，原14001/24001/29003三段，训练独立43001–43003的−7°/0°/+7°×1.5/3/6m/s共27段，以及3静态段。没有新刺激。43000此前只看过单帧，此后权重完全未变；这里新增完整时序测量，不声称它是本轮全新挑选的独立数据。

每段处理全部40帧、MSTd从零状态开始；主评分20–39帧（每段20帧），V1中心延迟4帧。包括预热的40帧指标保存在metrics.json.all_frames；静态两种窗口同时报告。每帧保留原门控及向量模长，实际输出全部算完后才读取GT评分。

包含预热的全40帧统计：全部平移候选MAE{all_frames['moving_all']['baseline']['candidate_mae']:.2f}°→{all_frames['moving_all']['candidate']['candidate_mae']:.2f}°，正式覆盖{100*all_frames['moving_all']['baseline']['coverage']:.1f}%→{100*all_frames['moving_all']['candidate']['coverage']:.1f}%。前5帧GT诊断分支保留实际场，避免将滤波历史未完整时的替换当成理想模型；主验收沿用历史稳定窗口，未事后挑选。

有两条诊断GT分支：分别在GT定义位置替换原版/新版方向，保留各自未知GT区输出，幅度、空间支持和时间不变。它们没有进入实际推理。GT未知区域不能为图面整洁而删掉。

## 航向误差与有效率必须一起看

| 输入组 | 方法 | 全帧候选MAE | 正式有效帧MAE | 正式有效帧 | 共同有效帧MAE | 恒0°误差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{table}

无效输出为null，不是0°，不参与正式MAE；全部候选MAE保留其候选误差。相同帧比较只取两个实际版本同时有效的帧。恒0°仅作有平移真值时的角误差参照，不作为静态发布算法；0°组它必然为0，非零组更能检验方向辨别能力。

![航向汇总](heading_summary.png)
![逐航向](heading_by_direction.png)

## 训练独立27段逐航向

表中原/新三项依次为：候选MAE／正式MAE／有效帧数。

| GT航向 | 原方向→MSTd | 新方向→MSTd | 新版同支持GT候选MAE | 恒0° |
| --- | --- | --- | ---: | ---: |
{htable}

## 原场景及困难场景分别判断

| 原场景种子 | 原正式MAE | 新正式MAE | 有效帧 | 新版本条件达标 |
| --- | ---: | ---: | --- | --- |
{orig_table}

困难35002：旧{groups['difficult9']['baseline']['valid']}/180有效，新{groups['difficult9']['candidate']['valid']}/180有效；候选MAE{groups['difficult9']['baseline']['candidate_mae']:.2f}°→{groups['difficult9']['candidate']['candidate_mae']:.2f}°。新版同支持GT方向替换为{groups['difficult9']['candidate_gt_defined']['valid']}/180有效，候选MAE{groups['difficult9']['candidate_gt_defined']['candidate_mae']:.3f}°。不能把少量有效输出误说成这一组已可靠通过。

## 静态误发布

稳定窗口60帧：旧{groups['static3']['baseline']['valid']}次，新{groups['static3']['candidate']['valid']}次。包含初始化预热的全部120帧：旧{all_frames['static3']['baseline']['valid']}次，新{all_frames['static3']['candidate']['valid']}次。静止时平移航向无定义，不计算0°“正确率”。这只测试静态输入，不等同真实行车停止过程。

## 是否达到航向验收

沿用已有航向规则：每航向覆盖≥95%，候选与正式MAE均≤本模型同支持GT方向对照+1°；原场景逐段及困难场景逐段同样检查；静态稳定窗0误报。没有把新的局部50%恢复率混进来。

新版训练独立27段逐段达标{accepted['candidate']['heldout_cases_passed']}/27；逐航向达标{accepted['candidate']['heldout_heading']}；原三场景{accepted['candidate']['original_cases']}；困难场景逐段达标{accepted['candidate']['difficult_cases_passed']}/9。完整套件达标：{accepted['candidate']['complete_suite_passed']}。具体每段指标在heading_cases.csv，已通过条件和未通过条件分开，不撤销基础方向或理想输入的既有通过结论。

![正式输出和全部候选分开](heading_sequences.png)

## 可确认与不能外推

本轮可以直接回答局部改善是否传到了航向，不能把局部方向MAE当成航向MAE。真值对照表明固定空间支持下MSTd能够达到的参考水平，仍失败条件需看输入方向场、几何优势和拒绝原因；不能为了增加有效率直接降低门槛。

这仍是受控纯平移原型，不是所有真实纹理、旋转、车载视频下均可靠的航向器，更没有估计速度或完整位姿。模型冻结、本轮未调整修正幅度或V1时间算子；是否保留候选及下一步范围由本轮具体条件的结果决定，不能只按一个总体平均值。

## 复现与完整响应

拟合：`experiments/validation/{plan['fit']}`；本运行：`experiments/validation/{args.run}`。每段estimates.jsonl保留40帧原生模板分数/活动、候选、正式输出和拒绝原因；monitors/mt_vectors保存原/新实际向量场40帧，FBCYX、float32、单位是方向乘冻结证据，不是Hz或速度。metadata有时间与SHA256，GT分支可按记录重新生成。

42个原生DAT、完整向量录制、单帧结果重现、权重/源码哈希已检查，详见运行verification.json。有效MSTd配置在运行mstd_config.json（积分步长0.001s）。批处理重放与原生TensorMSTd逐步状态及读出等价的检查已通过。

复现：`python tools/evaluate_heading_residual.py --fit {plan['fit']}`；分析`python tools/analyze_heading_residual.py --run {args.run}`。每次新建运行，不覆盖历史结果。
'''
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    dump_json(fit/'heading_evaluation.json',dict(run=args.run,comparison=out.relative_to(ROOT).as_posix(),model_weights_unchanged=True,local_development_gate_unchanged=True,heading_acceptance=accepted,default_spiking_model_changed=False))
    (ROOT/'docs/RESIDUAL_HEADING_END_TO_END_V01.md').write_text(f'# 残差方向→MSTd完整序列结果\n\n{verdict}。\n\n全部39段候选航向MAE{old["candidate_mae"]:.2f}°→{new["candidate_mae"]:.2f}°，有效率{100*old["coverage"]:.1f}%→{100*new["coverage"]:.1f}%，共同有效帧误差{fmt(old["common_valid_mae"])}°→{fmt(new["common_valid_mae"])}°。不是局部方向误差。\n\n新版完整套件达标：{accepted["candidate"]["complete_suite_passed"]}；训练独立27段逐段{accepted["candidate"]["heldout_cases_passed"]}/27，原场景{accepted["candidate"]["original_cases"]}，困难{accepted["candidate"]["difficult_cases_passed"]}/9。\n\n[完整结果、恒0基线和静态误报](../{out.relative_to(ROOT).as_posix()}/REPORT.md)\n\n冻结旧权重，复用42输入。50%旧错恢复仅保留为局部开发历史，不阻止本轮航向测量；MSTd原阈值/动力学未改。连续研究分支的完整序列，不是默认脉冲全模型/真实KITTI/速度/位姿验收。\n',encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[args.run,plan['fit']],stimulus_ids=load(source/'artifact.json')['stimulus_ids'],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'summary.json'),notes='Frozen complete sequence heading-level comparison: candidate/formal errors with coverage, common valid frames, zero baseline, static false publications and matchedGT. Local recovery50% not a heading criterion; no tuning or production change.'))
    print(json.dumps(dict(output=str(out),verdict=verdict,groups=groups,by_heading=by_heading,acceptance=accepted),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
