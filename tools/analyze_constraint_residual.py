"""Direction-only development decision. Never reports unrun heading metrics."""
import sys,argparse,json,shutil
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
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
METHODS=['historical8','residual_control','constraint_residual'];LABELS=['原8纹理读出','原特征残差对照','时空约束残差候选'];COLORS=['#947aab','#5788aa','#279a7b']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args();source=ROOT/'experiments/validation'/args.run
    assert load(source/'completion.json')['complete'];plan=load(source/'plan.json');fr=load(source/'freeze.json');assert file_sha256(source/'models.json')==fr['model_sha256'] and all(file_sha256(ROOT/p)==s for p,s in fr['frozen_sources'].items())
    fit=ROOT/'experiments/validation'/plan['fit'];fitplan=load(fit/'plan.json');summary=load(source/'summary.json');fixed=load(source/'fixed_local_metrics.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__constraint_residual__v01';out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'analysis_source.py')
    def aggregate(rows):
        return {k:dict(cases=len(rows),mean_mae=float(np.mean([r['stats'][k]['all_defined_mae'] for r in rows])),mean_core_mae=float(np.mean([r['stats'][k]['core_mae'] for r in rows])),worst_case_mae=float(max(r['stats'][k]['all_defined_mae'] for r in rows)),worst_core_mae=float(max(r['stats'][k]['core_mae'] for r in rows))) for k in METHODS}
    ground=[r for r in summary if r['case']['split']=='holdout' and r['case']['kind']=='ground' and not r['case'].get('static')];uniform=[r for r in summary if r['case']['kind']=='uniform'];static=[r for r in summary if r['case'].get('static')]
    independent=dict(ground=aggregate(ground),uniform=aggregate(uniform),by_heading={str(h):aggregate([r for r in ground if r['case']['heading']==h]) for h in [-7,0,7]})
    bins={};screen_pass={}
    for k in METHODS:
        bins[k]=[]
        for lo,hi in zip([0,.125,.25,.5,.75,1,2],[.125,.25,.5,.75,1,2,4]):
            b=[v for r in ground for v in r['stats'][k]['bins'] if v['low']==lo and v['high']==hi]
            if b:bins[k].append(dict(low=lo,high=hi,n=sum(x['n'] for x in b),mae=sum(x['n']*x['mae'] for x in b)/sum(x['n'] for x in b)))
        screen_pass[k]=dict(local_bins_pass=all(v['mae']<=22.5 for v in bins[k] if v['low']>=.125 and v['high']<=1),uniform24_pass=all(r['stats'][k]['core_mae']<=22.5 for r in uniform))
    values=np.load(source/'fixed_samples.npz')['values'];original_probe=ROOT/'experiments/validation/20261123_225314__v1_information_probe__py_rate_cpu__r01';p=np.load(original_probe/'fixed_samples.npz')['values'];np.testing.assert_array_equal(values[:,:3],p[:,:3])
    pcols=load(original_probe/'sample_columns.json');probe_error=p[:,pcols.index('rates_patch9')]
    good=(values[:,10]<10)&(values[:,11]<10)&(values[:,8]>=.75)&(values[:,9]>.01);old_wrong=good&(values[:,12]>22.5);remaining=old_wrong&(values[:,16]>22.5)
    angles=[]
    for r in summary:
        c=r['case']
        if c['split']!='regression_texture':continue
        rows=values[values[:,0]==c['index']];a=np.load(source/c['name']/'frame30.npz');x,y=rows[:,1].astype(int),rows[:,2].astype(int);old=a['historical8'][y,x];new=a['constraint_residual'][y,x];gt=a['gt'][y,x]
        angle=lambda b:np.degrees(np.arctan2(old[:,0]*b[:,1]-old[:,1]*b[:,0],np.sum(old*b,axis=-1)))
        angles.append(np.column_stack([angle(gt),angle(new)]))
    angles=np.concatenate(angles);target,pred=angles[:,0],angles[:,1]
    bound=remaining&(abs(target)>112.5);wrong_sign=remaining&~bound&(target*pred<0)&(abs(pred)>=1);under=remaining&~bound&~wrong_sign&(abs(pred)<abs(target)-22.5);over=remaining&~bound&~wrong_sign&~under&(abs(pred)>abs(target)+22.5);other=remaining&~(bound|wrong_sign|under|over)
    audit=dict(remaining=int(remaining.sum()),diagnostic_probe_correct_among_remaining=int((remaining&(probe_error<=22.5)).sum()),
        categories=dict(insufficient_correction=int(under.sum()),wrong_sign=int(wrong_sign.sum()),angle_bound_limited=int(bound.sum()),overshoot=int(over.sum()),other=int(other.sum())),
        median_old_angle_error=float(np.median(abs(target[remaining]))),median_applied_rotation=float(np.median(abs(pred[remaining]))),
        interpretation='Observed output error categories only; no causal claim that preservation coefficient alone causes undercorrection')
    assert sum(audit['categories'].values())==audit['remaining']
    dump_json(out/'remaining_failure_audit.json',audit)
    manifest_dir=ROOT/load(source/'artifact.json')['input_paths'][0];manifest=load(manifest_dir/'manifest.json')
    for c in manifest['cases']:assert file_sha256(ROOT/c['path'])==c['sha256'] and inspect_stimulus(ROOT/c['path'])['frames']==40
    decisions={k:dict(local_gate=fixed['gates'][k]['passed'],independent_screen_pass=all(screen_pass[k].values()),eligible_for_full_mstd=fixed['gates'][k]['passed'] and all(screen_pass[k].values())) for k in METHODS[1:]}
    metrics=dict(fixed=fixed,independent=independent,bins=bins,screen_pass=screen_pass,remaining_audit=audit,decisions=decisions,static_old_gate_active_fraction=[r['old_gate_active_fraction'] for r in static],verification=load(source/'verification.json'))
    dump_json(out/'metrics.json',metrics)
    fig,axes=plt.subplots(1,3,figsize=(14,4.7),layout='constrained')
    for j,k in enumerate(METHODS):
        m=fixed['metrics'][k];axes[0].bar(j,m['all']['mae'],color=COLORS[j]);axes[1].bar(j,100*m['old_wrong']['within22p5']/2028,color=COLORS[j]);axes[2].bar(j,100*m['old_correct']['within22p5']/3828,color=COLORS[j])
    for ax in axes:ax.set_xticks(range(3),LABELS,rotation=15,fontsize=9)
    axes[0].set_ylabel('固定35002全部位置方向MAE / °');axes[1].set_ylabel('旧错点恢复率 / %');axes[2].set_ylabel('旧正确点保留率 / %');axes[1].axhline(50,color='grey',ls='--');axes[2].axhline(95,color='grey',ls='--');axes[1].set_ylim(0,105);axes[2].set_ylim(0,105)
    fig.suptitle('固定同位置、同九帧窗口：开发门槛训练前登记；不是航向成绩');fig.savefig(out/'fixed_residual_comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.7),layout='constrained')
    for j,k in enumerate(METHODS):
        axes[0].bar(j,independent['ground'][k]['mean_mae'],color=COLORS[j]);axes[1].bar(j,independent['uniform'][k]['mean_mae'],color=COLORS[j])
    for ax in axes:ax.set_xticks(range(3),LABELS,rotation=15,fontsize=9);ax.set_ylabel('局部方向MAE / °')
    axes[0].set_title('新独立27地面条件，单帧');axes[1].set_title('新独立24平移条件，单帧');fig.suptitle('43000种子：候选冻结后才评分；没有MSTd航向曲线');fig.savefig(out/'independent_directions.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.3),layout='constrained');vals=[audit['categories'][k] for k in ['insufficient_correction','wrong_sign','angle_bound_limited','overshoot','other']]
    ax.barh(['校正幅度不足','校正方向相反','角度上限不足','过度校正','其他'],vals,color=['#c38b56','#b96b65','#808ca7','#68a0a6','#999999']);ax.invert_yaxis();ax.set_xlabel('仍错误的位置样本数');ax.set_title(f'剩余{audit["remaining"]}旧错点：输出表现分类，不能直接当作训练原因');fig.savefig(out/'remaining_failures.png',dpi=170);plt.close(fig)
    c=next(r['case'] for r in summary if r['case']['split']=='regression_texture' and r['case']['heading']==0 and r['case']['speed']==3);a=np.load(source/c['name']/'frame30.npz');fig,axes=plt.subplots(1,4,figsize=(14,4.5),layout='constrained');y,x=np.mgrid[2:80:4,2:80:4];mask=a['defined'][y,x]
    for j,k in enumerate(['gt']+METHODS):
        ax=axes[j];ax.imshow(a['input'],cmap='gray',vmin=0,vmax=255);f=a[k];f=f/np.maximum(np.linalg.norm(f,axis=-1,keepdims=True),1e-12);f=f[y,x]
        ax.quiver(x[mask],y[mask],f[mask,0]*4,f[mask,1]*4,angles='xy',scale_units='xy',scale=1,color='#e9bd25' if k=='gt' else '#22d5c8',width=.005);ax.set_title('解析GT' if k=='gt' else LABELS[j-1],fontsize=10);ax.set_ylim(79.5,-.5);ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('35002／0°／3m/s，同帧方向；仅离线同位置展示，固定箭头长度不是速度');fig.savefig(out/'matched_directions.png',dpi=170);plt.close(fig)
    fmt=lambda v:f'{v:.2f}'
    table='\n'.join(f'| {LABELS[j]} | {fixed["metrics"][k]["all"]["mae"]:.2f}° | {fixed["metrics"][k]["old_wrong"]["within22p5"]}/2028 | {fixed["metrics"][k]["old_correct"]["within22p5"]}/3828 | {independent["ground"][k]["mean_mae"]:.2f}° |' for j,k in enumerate(METHODS))
    candidate=fixed['metrics']['constraint_residual'];gate=fixed['gates']['constraint_residual'];recovered=candidate['old_wrong']['within22p5'];retained=candidate['old_correct']['within22p5']
    report=f'''# 统一时空约束残差方向读出：开发与首轮筛查

## 当前决定

**方向读出有实际局部改善，但开发门槛尚未全部通过，不进入完整MSTd序列验收，不替换默认模型。** 候选恢复{recovered}/2028个旧错点（{gate['old_wrong_recovered_fraction']*100:.1f}%），保留{retained}/3828个旧正确点（{gate['old_correct_retained_fraction']*100:.1f}%）。目标为恢复≥50%、保留≥95%、全图误差不增；恢复率仍不足。

| 方法 | 固定35002全GT位置方向MAE | 旧错点恢复 | 旧正确点保留 | 新独立27地面方向MAE |
| --- | ---: | ---: | ---: | ---: |
{table}

这里全部是**局部图像运动方向误差**，不是相机航向误差，也不是MT实际脉冲发放率。每条件只评分第30帧、V1中心26，窗口22–30共9帧。本轮没有MSTd运行、正式航向有效率、跟踪延迟或真实KITTI成绩。

## 做了哪些代码改动

新增constraint_direction_readout.py：从冻结V1率提取32项可观测时空/邻域约束信息，包含法方程、方向候选、条件数代理、拟合残差和时间阶能量；加上435项原特征和原方向2项，共469维。两项配对均469–32–1网络，输出±90°有界旋转；原8纹理方向头作为冻结基线。零输出层初始化使两项初始输出严格等于原模型。

控制项将物理32维置零，候选使用真实观测值；两项使用相同随机初值、样本、标签、损失和100次最大LBFGS迭代。实际使用的信息量不同，不能声称有效自由度完全相同。训练损失包括方向目标、对独立训练集中原正确点/GT未知点的保留约束，以及旋转幅度正则。GT未知点保留冻结基线，不伪造GT方向。

推理只接收V1和模型参数，对所有像素使用同一规则。原正确/原错误标签仅在独立训练目标和离线评分使用，不是运行时门控或切换器。V1（包括已登记时间算子异常）、原实际强度/运动门控、MSTd、竞争和反馈均冻结。旋转前后原解码向量模长最大差{metrics['verification']['response_magnitude_max_delta']:.3g}，已知基线重放差{metrics['verification']['known_baseline_max_delta']:.3g}。

代数还原采用符号迭代、观测残差检查及原512候选精确兜底。在固定检查帧约0.094s，原约1.25s；潜在时延依赖场景，不是全模型FPS或GPU性能声明。新算法与原还原结果已做系数方向一致性检查，没有按GT选解。

## 训练和验证的分离

只用既有独立训练30001/30002/36001–36006，100800个相同位置、帧和角色预算；训练12/16/20帧。未使用35002固定诊断点、43000新种子、KITTI、真值航向/深度/速度作为运行输入。权重冻结后才生成43001–43004输入。

单帧筛查66条件：35002九条件、原三场景、27新地面、24新八方向平移、3静态输入。独立方向分档及24方向基础检查见metrics.json；静态只报告旧门控活动比例{metrics['static_old_gate_active_fraction']}，不等同完整MSTd静态误发布验收。

![固定点对照](fixed_residual_comparison.png)
![独立方向筛查](independent_directions.png)
![同帧方向](matched_directions.png)

相比上一轮直接诊断器恢复1600点但破坏969个旧正确点，本轮候选恢复{recovered}点、破坏{3828-retained}个旧正确点。保护已有正确方向明显更稳，仍存在“修得不够”的问题。不能用GT错误点选区替换来伪造更高恢复率。

## 剩下的问题已经收紧到哪里

还剩{audit['remaining']}个旧错点没恢复，其中{audit['diagnostic_probe_correct_among_remaining']}个在先前显式诊断器下可以读对。按候选实际输出分类：幅度不足{audit['categories']['insufficient_correction']}、符号相反{audit['categories']['wrong_sign']}、90°上限不足{audit['categories']['angle_bound_limited']}、过度校正{audit['categories']['overshoot']}、其他{audit['categories']['other']}。这些是输出表现，不是已做消融证明的训练原因。

这些剩余点原方向距真值的中位角差{audit['median_old_angle_error']:.2f}°，模型实际旋转中位数仅{audit['median_applied_rotation']:.2f}°。主要现象是残差幅度偏小；不能据此直接断言只要降低保留损失系数就解决，也不能将全部问题推回V1或MSTd。放宽90°上限只涉及少数点。

![剩余错误分类](remaining_failures.png)

## 下一次唯一开发范围及停止条件

保留本轮候选和原8纹理版本。下一次仍只改**方向残差的幅度映射**：显式提供新旧候选间的有符号夹角/一致性，验证能否在有可靠时空约束时给足校正，同时保持原正确点。先在独立训练集修改，不直接用这1265个回归点重新训练或选择运行区域；不扩大视频、不改V1、不降低MSTd门槛、不增加反馈。

局部门槛继续保持≥50%旧错恢复、≥95%旧正确保持、全图方向MAE不增；独立单帧筛查通过后才开始完整MSTd序列。完整阶段另须逐航向≥95%有效、候选/正式误差≤同支持GT对照+1°、原失败逐项通过、静态0误报。单帧筛查不能代替这些验收。

本轮未通过预登记局部门槛，停止在此，没有追加lambda/训练步数搜索。43000以后属于已看过的数据，不能重复称为新独立验收。

## 产物与复现

训练：`experiments/validation/{plan['fit']}`；筛查：`experiments/validation/{args.run}`。输入bundle：`{manifest_dir.relative_to(ROOT).as_posix()}`。66个DAT头及SHA256、冻结源码/权重已核对。模型决定在拟合目录model_decision.json；默认入口未切换。

复现：`python tools/train_constraint_residual.py`，取得新训练ID后`python tools/screen_constraint_residual.py --fit <训练ID>`；分析`python tools/analyze_constraint_residual.py --run <筛查ID>`。现有本机筛查已完成，不要求服务器重跑才能确认本轮结论。仍是连续方向读出CPU实验，不宣称GPU脉冲入口已集成。
'''
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    decision=dict(status='development_gate_failed',default_model_changed=False,new_mstd_run=False,candidate='constraint_residual',decisions=decisions,
        retain_for_controls=METHODS,remaining_primary_issue='insufficient residual rotation at1072/1265remaining known errors; observational category, not causal attribution',evaluation=args.run,comparison=out.relative_to(ROOT).as_posix(),no_gt_runtime_selection=True)
    dump_json(fit/'model_decision.json',decision)
    (ROOT/'docs/CONSTRAINT_RESIDUAL_READOUT_V01.md').write_text(f'# 时空约束残差读出首轮结论\n\n实际方向改善，局部开发门槛未通过；默认模型不变，未运行MSTd航向验收。\n\n| 方法 | 固定全场方向MAE | 旧错恢复 | 旧正确保留 | 新27地面方向MAE |\n| --- | ---: | ---: | ---: | ---: |\n{table}\n\n训练独立8纹理，已知35002只作回归，43000权重冻结后评分。推理只有V1与权重，无GT选点。V1/模长/门控/MSTd/反馈冻结。\n\n剩余1265点主要校正幅度不足1072点；下一次只改残差幅度映射，保留正确点，局部通过后才跑MSTd。不是新航向精度或实际MT脉冲Hz结果。\n\n[完整报告](../{out.relative_to(ROOT).as_posix()}/REPORT.md)\n',encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[args.run,plan['fit']],stimulus_ids=load(source/'artifact.json')['stimulus_ids'],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'summary.json'),notes='Identity-initialized observable constraint residual improves fixed/local independent directions; recovery37.6% fails predeclared50% gate, retention97.6% passes. No fullMSTd, no promotion, no GT runtime switching.'))
    print(json.dumps(dict(output=str(out),decisions=decisions,fixed=fixed,independent=independent,remaining=audit),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
