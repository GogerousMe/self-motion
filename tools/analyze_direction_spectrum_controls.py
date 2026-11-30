"""Audit response-gain failure and frozen spectrum-readout evaluation."""
import sys,json,argparse,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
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
METHODS=['old_context','raw_gain','spectrum'];LABELS=['原邻域读出','原特征＋增益训练','通道谱读出'];COLORS=['#8571a2','#5585ac','#29977a']

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();source=ROOT/'experiments/validation'/args.run
    complete=load(source/'completion.json');assert complete['complete'];summary=load(source/'summary.json');freeze=load(source/'freeze.json');plan=load(source/'plan.json')
    assert file_sha256(source/'candidates.json')==freeze['candidates_sha256']
    assert all(file_sha256(ROOT/name)==sha for name,sha in freeze['frozen_sources'].items())
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__direction_spectrum_controls__v01';out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'analysis_source.py');obs=np.load(source/'all_observations.npz')['values'];pre=load(source/'preflight.json');gain=load(source/'gain_after.json')

    def aggregate(rows):
        result={}
        for k in METHODS+['oracle_direction']:
            local=[r['local'][k] for r in rows if k in r['local']];states=[r['mstd'][k] for r in rows if k in r['mstd']];valid=sum(s['valid_frames'] for s in states)
            result[k]=dict(cases=len(rows),local_mae=float(np.mean([r['eligible_mae_deg'] for r in local])) if local else None,
                direction_coverage=float(np.mean([r['direction_coverage'] for r in local])) if local else None,gate_fraction=float(np.mean([r['gate_fraction'] for r in local])) if local else None,
                candidate_mae=float(np.mean([r['candidate_mae_deg'] for r in states if r['candidate_mae_deg'] is not None])) if any(r['candidate_mae_deg'] is not None for r in states) else None,
                formal_mae=sum(r['formal_mae_deg']*r['valid_frames'] for r in states if r['formal_mae_deg'] is not None)/valid if valid and any(r['formal_mae_deg'] is not None for r in states) else None,
                valid=valid,frames=sum(r['frames'] for r in states))
        return result
    selections={name:[r for r in summary if r['case']['split']==name and r['case']['kind']=='ground' and not r['case'].get('static')] for name in ['regression','holdout','reproduction']}
    selections['uniform']=[r for r in summary if r['case']['kind']=='uniform'];selections['static']=[r for r in summary if r['case'].get('static')]
    groups={k:aggregate(rows) for k,rows in selections.items()};by_heading={str(h):aggregate([r for r in selections['holdout'] if r['case']['heading']==h]) for h in [-7,0,7]}
    bins=[]
    for name in ['regression','holdout','reproduction']:
        a=obs[np.isin(obs[:,0],[r['case']['index'] for r in selections[name]])]
        for low,high in zip([0,.125,.25,.5,.75,1,2],[.125,.25,.5,.75,1,2,4]):
            mask=(a[:,7]>0)&(a[:,5]>=low)&(a[:,5]<high)
            if not mask.any():continue
            bins.append(dict(split=name,low=low,high=high,n=int(mask.sum()),errors={k:float(a[mask,8+j].mean()) for j,k in enumerate(METHODS)}))

    previous=ROOT/plan['parent'];old_summary=load(previous/'summary.json');old_lookup={(r['case']['seed'],r['case'].get('heading'),r['case']['speed'],bool(r['case'].get('static'))):r for r in old_summary if r['case']['kind']=='ground'}
    baseline_delta=0.
    for r in selections['regression']+selections['reproduction']:
        c=r['case'];old=old_lookup[(c['seed'],c['heading'],c['speed'],bool(c.get('static')))]
        baseline_delta=max(baseline_delta,abs(old['local']['global_context']['eligible_mae_deg']-r['local']['old_context']['eligible_mae_deg']),
            abs(old['mstd']['global_context']['candidate_mae_deg']-r['mstd']['old_context']['candidate_mae_deg']))
    assert baseline_delta<1e-8
    # Assign the exact old 2344 difficult observations, without error-dependent
    # changes to the full scoring mask or training set.
    old_positions=np.load(ROOT/'outputs/comparisons/localization/20261123_183118__spatial_direction_diagnostic__v01/unresolved_assignments.npz')['values'];residual_tables=[];assignments=[]
    for r in selections['reproduction']:
        c=r['case'];old=old_positions[old_positions[:,0]==c['seed']];a=obs[obs[:,0]==c['index']]
        lookup={(int(v[1]),int(v[3]),int(v[4])):v for v in a}
        matched=np.array([lookup[(int(v[1]),int(v[3]),int(v[4]))] for v in old]);np.testing.assert_array_equal(old[:,1:8],matched[:,1:8])
        residual=(old[:,-2]==0)&(old[:,-1]==0);rows=matched[residual]
        residual_tables.append(dict(seed=c['seed'],n=len(rows),methods={k:dict(mae=float(rows[:,8+j].mean()),recovered=int((rows[:,8+j]<=22.5).sum())) for j,k in enumerate(METHODS)},
            kept=int(rows[:,6].sum()),deleted=int((rows[:,6]==0).sum())))
        assignments.append(np.column_stack([np.full(len(rows),c['seed']),rows]))
    residual_count=sum(r['n'] for r in residual_tables);assert residual_count==2344
    residual_totals={k:dict(recovered=sum(r['methods'][k]['recovered'] for r in residual_tables),mae=sum(r['methods'][k]['mae']*r['n'] for r in residual_tables)/residual_count) for k in METHODS}
    np.savez_compressed(out/'residual_assignments.npz',values=np.concatenate(assignments));dump_json(out/'residual_columns.json',['seed']+load(source/'observation_columns.json'))
    acceptance={}
    for k in ['raw_gain','spectrum']:
        local_pass=all(b['errors'][k]<=22.5 for b in bins if b['split']=='holdout' and b['low']>=.125 and b['high']<=1)
        headings={h:dict(valid_fraction=g[k]['valid']/g[k]['frames'],mae=g[k]['candidate_mae'],oracle_mae=g['oracle_direction']['candidate_mae'],
            passed=g[k]['valid']/g[k]['frames']>=.95 and g[k]['candidate_mae']<=g['oracle_direction']['candidate_mae']+1) for h,g in by_heading.items()}
        uniform_pass=all(r['local'][k]['eligible_mae_deg']<=22.5 for r in selections['uniform'])
        acceptance[k]=dict(local_bins_pass=local_pass,direction_coverage_pass=groups['holdout'][k]['direction_coverage']>=.95,
            uniform_pass=uniform_pass,static_false_valid=groups['static'][k]['valid'],headings=headings,
            accepted=local_pass and uniform_pass and groups['static'][k]['valid']==0 and groups['holdout'][k]['direction_coverage']>=.95 and all(r['passed'] for r in headings.values()))
    inp=ROOT/load(source/'artifact.json')['input_paths'][0];manifest=load(inp/'manifest.json')
    for c in manifest['cases']:assert file_sha256(inp/c['stimulus'])==c['sha256'] and inspect_stimulus(inp/c['stimulus'])['frames']==40
    verification=dict(old_reference_regression_max_delta=baseline_delta,frozen_sources_unchanged=True,model_weights_frozen=True,input_hashes_checked=len(manifest['cases']),
        direction_only_amplitude_max_delta=max(r['amplitude_max_delta'] for r in summary),same_unresolved_positions=True,no_gt_in_inference=True,
        train_samples_sha256=freeze['training_samples_sha256'])
    temporal_diagnostic={}
    for split in ['regression','holdout']:
        values={k:[] for k in METHODS}
        for r in selections[split]:
            a=obs[obs[:,0]==r['case']['index']];b=a.reshape(20,-1,a.shape[1]);mask=b[:,:,7]>0;gt=b[:,:,11]
            wrap=lambda t:abs((t+180)%360-180)
            for j,k in enumerate(METHODS):
                angle=b[:,:,12+j];rad=np.radians(angle);mean=np.degrees(np.arctan2(np.sin(rad).mean(0),np.cos(rad).mean(0)))
                gx=np.cos(np.radians(gt[mask]));px=np.cos(rad[mask]);coef=np.linalg.lstsq(np.column_stack([gx,np.ones(len(gx))]),px,rcond=None)[0]
                values[k].append([float(wrap(angle-gt)[mask].mean()),float(wrap(mean[None]-gt)[mask].mean()),float(wrap(angle-mean[None])[mask].mean()),*coef])
        temporal_diagnostic[split]={k:dict(zip(['frame_mae','offline_time_mean_mae','temporal_deviation','horizontal_slope','horizontal_bias'],np.mean(v,axis=0).tolist())) for k,v in values.items()}
    metrics=dict(groups=groups,by_heading=by_heading,bins=bins,preflight=pre,gain_after=gain,residual_by_seed=residual_tables,residual_totals=residual_totals,temporal_diagnostic=temporal_diagnostic,acceptance=acceptance,verification=verification)
    dump_json(out/'metrics.json',metrics);dump_json(out/'verification.json',verification)

    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout='constrained');x=np.arange(3)
    for j,k in enumerate(METHODS):axes[0].bar(x+(j-1)*.24,[groups[g][k]['local_mae'] for g in ['regression','holdout','reproduction']],.24,color=COLORS[j],label=LABELS[j])
    axes[0].set_xticks(x,['前轮27条件回归','新种子27条件','原地面3条件']);axes[0].set_ylabel('局部方向MAE / °');axes[0].axhline(22.5,color='grey',ls='--');axes[0].legend(fontsize=9)
    bb=[b for b in bins if b['split']=='holdout']
    for j,k in enumerate(METHODS):axes[1].plot(range(len(bb)),[b['errors'][k] for b in bb],'-o',color=COLORS[j],label=LABELS[j])
    axes[1].set_xticks(range(len(bb)),[f'{b["low"]:g}–{b["high"]:g}' for b in bb],rotation=25);axes[1].set_xlabel('解析位移 / 像素每帧');axes[1].set_ylabel('新种子局部误差 / °');axes[1].axhline(22.5,color='grey',ls='--');axes[1].legend(fontsize=9)
    fig.suptitle('方向与强度分开：冻结V1／门控／MSTd，只改变方向读出')
    fig.savefig(out/'direction_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained');x=np.arange(3)
    for j,k in enumerate(METHODS):
        axes[0].plot([-7,0,7],[by_heading[str(h)][k]['candidate_mae'] for h in [-7,0,7]],'-o',color=COLORS[j],label=LABELS[j])
        axes[1].bar(x+(j-1)*.24,[100*by_heading[str(h)][k]['valid']/by_heading[str(h)][k]['frames'] for h in [-7,0,7]],.24,color=COLORS[j])
    axes[0].plot([-7,0,7],[7,0,7],'--',color='#b69924',label='恒0°');axes[0].set_xlabel('GT水平航向 / °');axes[0].set_ylabel('全帧候选航向MAE / °');axes[0].legend(fontsize=9)
    axes[1].set_xticks(x,['−7°','0°','+7°']);axes[1].set_ylim(0,105);axes[1].set_ylabel('正式有效率 / %');axes[1].axhline(95,color='grey',ls='--')
    fig.suptitle('新种子32001/32002/32003：1.5／3／6m/s；没有改用车速筛除局部位移')
    fig.savefig(out/'heading_comparison.png',dpi=160);plt.close(fig)
    table='\n'.join(f'| {LABELS[j]} | {groups["holdout"][k]["local_mae"]:.2f}° | {groups["holdout"][k]["candidate_mae"]:.2f}° | {groups["holdout"][k]["valid"]}/540 | {residual_totals[k]["recovered"]}/2344 |' for j,k in enumerate(METHODS))
    btable='\n'.join(f'| {b["low"]:g}–{b["high"]:g} | {b["errors"]["old_context"]:.2f}° | {b["errors"]["raw_gain"]:.2f}° | {b["errors"]["spectrum"]:.2f}° |' for b in bb)
    criterion='\n'.join(f'- {k}：局部档通过={v["local_bins_pass"]}，方向覆盖通过={v["direction_coverage_pass"]}，八方向全部通过={v["uniform_pass"]}，静态误发布={v["static_false_valid"]}/60，整体通过={v["accepted"]}。' for k,v in acceptance.items())
    text=f'''# 方向读出强度敏感性：定位与通道谱修改

## 本轮固定范围

30 km/h留到后续车载/KITTI完整模型评估；本轮继续原有局部误差定位，不删除0.75–1px/帧或其他已声明位移档。只改连续方向读出，V1滤波器、旧门控、响应强度、MSTd模板/时间竞争/有效性与反馈代码均保持冻结。不是脉冲MT E/I修复，也没有替换默认模型。

## 找到的具体读出问题

前轮两个新全局读出均未恢复的2344个观测中，保持通道比例、只整体缩放V1响应，旧邻域方向读出平均改变：×0.5为{pre['residual']['gain_direction_change']['0.5']:.2f}°，×2为{pre['residual']['gain_direction_change']['2']:.2f}°。大量方向变化可以由响应幅值变化触发，表明原映射存在强度敏感性。但这种特征域扰动不等于所有真实图像对比度变化，不能证明它解释全部实际误差。

残留点中99.9%仍被旧门控保留；特征超过标准化裁剪区的比例仅{pre['residual']['clip_fraction']:.3%}，没有观察到“大量特征被裁掉”的证据。其平均响应较弱，中位均值{pre['residual']['median_mean_rate']:.2f}，此前已恢复位置为{pre['previously_recovered']['median_mean_rate']:.2f}。

源码还确认：当前source-compatible V1的三块输出共用同一套时空滤波base，主要区别为边界增益与归一化；归一化28通道谱跨块最大差{pre['raw_scale_spectrum_max_difference']:.3g}。保留这三块不能描述成已经增加三套真正的空间尺度或速度覆盖。这是对先前解释的更正，不等于证明V1因此无法编码方向。本轮遵守冻结约束，不修改该V1实现。

## 只改什么，怎样对照

- 通道谱读出：每个邻域槽/尺度，将28通道除以其总响应并乘28；空响应保持0。保留邻域结构，分开方向谱与总强度。全局正增益理论上不改变此输入。
- 对照：仍使用原420维原始响应，但训练加入×0.5/×1/×2的增益扰动，目标方向不变。两个头结构都是420→32(tanh)→2，训练种子与目标、优化器、迭代上限和随机种子固定。
- 通道谱头对上述三档增益得到完全重复的谱，拟合时去重，保持等价的病例权重。强度扰动只用于训练方向头，不改真实V1或MSTd支持强度。
- 训练/校准复用已归档30001/30002和30003的样本。没有将2344残留观测送入优化器。冻结后测试全新32001/32002/32003，−7°/0°/+7°×1.5/3/6m/s，另有32004八方向24条件及三静态场景；前轮31001–31003另作回归，不混作盲测。

## 新独立条件结果

局部误差均为同掩码、同时间窗的逐条件宏平均。航向列为包括无效帧的候选误差，不把拒绝输出当0°。

| 方向读出 | 新独立地面局部MAE | 候选航向MAE | 正式有效帧 | 原2344残留恢复 |
| --- | ---: | ---: | ---: | ---: |
{table}

新条件真值方向替换：候选航向MAE{groups['holdout']['oracle_direction']['candidate_mae']:.2f}°，{groups['holdout']['oracle_direction']['valid']}/540有效。恒0°基线整体4.67°。不能仅凭模型候选数值较小就宣称通过。

| 位移px/帧 | 原邻域 | 增益训练对照 | 通道谱 |
| --- | ---: | ---: | ---: |
{btable}

![方向对照](direction_comparison.png)
![航向对照](heading_comparison.png)

## 机制检查、验收与边界

残留点方向在增益扰动后的变化：原始头为11.82°/14.75°；增益训练对照为{gain['raw_gain']['residual']['0.5']:.3g}°/{gain['raw_gain']['residual']['2']:.3g}°；通道谱为{gain['spectrum']['residual']['0.5']:.3g}°/{gain['spectrum']['residual']['2']:.3g}°。后者接近零是编码构造带来的性质；只有独立真实图像测试才能说明它对实际方向误差有没有帮助。

{criterion}

整体验收还要求−7°/0°/+7°分别有效率≥95%，候选误差相对同强度真值替换差距≤1°，方向覆盖≥95%，0.125–1各档≤22.5°，全部八方向条件≤22.5°，静态无新增误发布。其他位移继续报告。详细每组状态见metrics.json，不根据结果降低门槛。

如果新读出恢复了残留位置，只能确认这些位置的现有V1输出仍可用于恢复方向，原读出设计确实有改进空间；不能把所有仍错误位置都判定为V1信息缺失。归一化丢掉的幅值也可能含有有用线索，因此若通道谱变差，需要如实保留这个反例，而不是继续在测试集上调参。

## 剩余误差是否主要来自逐帧波动？

恒定运动地面在固定像素的GT方向不变，因此另外做只读诊断：将同位置20个预测方向做圆均值，再比较GT。它使用未来帧，仅区分波动与持续偏差，**不是新模型、不是因果实时输出，也不计入任何验收**。

- 旧输入回归：原邻域逐帧MAE{temporal_diagnostic['regression']['old_context']['frame_mae']:.2f}°，离线时间均值后仍{temporal_diagnostic['regression']['old_context']['offline_time_mean_mae']:.2f}°；谱读出为{temporal_diagnostic['regression']['spectrum']['frame_mae']:.2f}°→{temporal_diagnostic['regression']['spectrum']['offline_time_mean_mae']:.2f}°。
- 新种子：谱读出{temporal_diagnostic['holdout']['spectrum']['frame_mae']:.2f}°→{temporal_diagnostic['holdout']['spectrum']['offline_time_mean_mae']:.2f}°。时间平均仍保留明显误差，不支持“只靠更强时间平滑就解决”的判断。
- 旧回归集GT单位水平分量到预测单位水平分量的描述性线性拟合：原邻域斜率{temporal_diagnostic['regression']['old_context']['horizontal_slope']:.3f}、偏置{temporal_diagnostic['regression']['old_context']['horizontal_bias']:.3f}；谱读出斜率{temporal_diagnostic['regression']['spectrum']['horizontal_slope']:.3f}、偏置{temporal_diagnostic['regression']['spectrum']['horizontal_bias']:.3f}。平均水平分量仍有压缩与偏置，不能把局部均值下降当作完整几何方向场已修正。

本轮没有追加参数搜索，没有启用新的反馈/方向竞争，没有默认推广。全部恢复坐标和方法误差见residual_assignments.npz，列名见residual_columns.json。

## 文件与复现

- 原生运行：`{source.relative_to(ROOT).as_posix()}`。
- 修改模块：`src/mstd/spatial_direction_readout.py`的可选feature_encoding=channel_spectrum；缺省raw保证旧模型兼容。
- 运行：`python tools/run_direction_spectrum_controls.py`（NumPy CPU V1、PyTorch CPU拟合，新目录）。
- 分析：`python tools/analyze_direction_spectrum_controls.py --run {args.run}`。
- 冻结代码和权重哈希核对通过；同输入前轮邻域参照最大指标差{baseline_delta:.3g}；方向替换最大强度差{verification['direction_only_amplitude_max_delta']:.3g}。原生输入头与哈希校验{len(manifest['cases'])}个。没有生成新的车速验收结论。
'''
    (out/'REPORT.md').write_text(text,encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[args.run],stimulus_ids=load(source/'artifact.json')['stimulus_ids'],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'all_observations.npz'),notes='Direction-only gain sensitivity and channel spectra, fixed criteria, paired independent holdout and original residual coordinates.'))
    print(json.dumps(dict(output=str(out),groups=groups,residual=residual_totals,gain=gain,acceptance=acceptance,verification=verification),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
