"""Summarize a completed controlled layer-localization run with aligned curves."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mstd.calibration import file_sha256
from mstd.localization import motion_reference, sample_field, vectors_from_activity
from mstd.v1_recording import dump_json
from run_mt_spatial_controls import register_run
from run_layer_localization import STAGES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',help='completed children to review from a partial parent')
    args = parser.parse_args()
    run = args.run.resolve()
    artifact = json.loads((run/'artifact.json').read_text(encoding='utf-8-sig'))
    if artifact['status']!='completed' and not (artifact['status']=='partial' and args.cases):
        raise ValueError('completed source run required')
    plan = json.loads((run/'plan.json').read_text(encoding='utf-8-sig'))
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8-sig'))
    if args.cases:
        if set(args.cases)-set(summary):
            raise ValueError('selected case has no completed summary')
        plan['cases'] = [case for case in plan['cases'] if case['name'] in args.cases]
    for case in plan['cases']:
        native = json.loads((run/case['name']/'model_report.json').read_text(encoding='utf-8-sig'))
        if not native['complete']:
            raise ValueError('selected child recording must be complete')
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    output = ROOT/'outputs/comparisons/localization'/(stamp+'__layer_localization__v01')
    output.mkdir(parents=True,exist_ok=False)
    report = ['# 逐层运动编码定位', '',
              f'原运行 {run.name}。实际后端 {plan["backend"]}，设备 {plan["device"]}，种子 {plan["seed"]}，32积分子步。', '',
              f'父运行状态 {artifact["status"]}，本报告仅评价列出的完整子运行。', '',
              '冻结基础配置，关闭空间整合、附加方向竞争和反馈。保留基础MT E/I及MSTd动力学。局部真值区间结束于当前处理帧。所有稳态统计剔除前20帧。', '',
              '方向覆盖采用原活动证据≥0.02及一致性≥0.2。位移小于0.05像素的位置从运动方向评分中剔除，严格零位移位置用于静态误报。22.5°用于方向正确比例的诊断统计。', '']
    localization = {}
    for case in plan['cases']:
        name = case['name']
        stats = summary[name]
        global_errors = translation_global_errors(run/name,case) if case['kind']=='translation' else {}
        report += [f'## {name}', '', '| 阶段 | 局部MAE / ° | 覆盖率 | 正确且有效比例 | 瞬时航向候选MAE / ° |',
                   '|---|---|---|---|---|']
        def fmt(value,percent=False):
            if value is None:
                return '无定义'
            return f'{value:.1%}' if percent else f'{value:.3f}'
        for stage in STAGES:
            row = stats[stage]
            report.append(f'| {stage} | {fmt(row["direction_mae_deg"])} | {fmt(row["direction_coverage"],True)} | {fmt(row["correct_and_valid_fraction"],True)} | {fmt(row["instant_heading"]["candidate_mae_deg"])} |')
        dynamic = stats['dynamic']
        if global_errors:
            report += ['', '整幅平移方向的平均误差单独列出，方向向量在共同视野位置求和。', '']
            for stage,value in global_errors.items():
                report.append(f'- {stage} 的整幅平移方向MAE {fmt(value)}°。')
        report += ['',f'实际MT→MSTd动态候选MAE {fmt(dynamic["candidate_mae_deg"])}°，正式MAE {fmt(dynamic["formal_mae_deg"])}°，正式有效率 {fmt(dynamic["formal_valid_fraction"],True)}。',
                   f'实际MSTd接受比例 {fmt(dynamic["accepted_fraction"],True)}。该项同时用于静态/平行纹理误报诊断。']
        if 'ideal' in stats:
            report += [f'理想满场MSTd候选MAE {fmt(stats["ideal"]["candidate_mae_deg"])}°，接受比例 {fmt(stats["ideal"]["accepted_fraction"],True)}。']
        pairs = stats['paired_direction']
        report += ['', '| 共同位置比较 | 样本 | 第一阶段MAE / ° | 第二阶段MAE / ° |', '|---|---|---|---|']
        for pair,item in pairs.items():
            report.append(f'| {pair} | {item["samples"]} | {fmt(item["first_mae_deg"])} | {fmt(item["second_mae_deg"])} |')
        flags = []
        continuous = stats['v1_continuous']['direction_mae_deg']
        if continuous is not None and continuous>22.5:
            flags.append('continuous_projection_direction')
        for pair,item in pairs.items():
            if item['first_mae_deg'] is not None and item['second_mae_deg']-item['first_mae_deg']>5:
                flags.append(pair)
        localization[name] = dict(diagnostic_flags=flags,
             global_translation_direction_mae_deg=global_errors,
             interpretation='single-seed diagnostic flags; repeated seeds and controlled paired interventions needed for causal attribution')
        report += ['',f'固定诊断阈值触发项 {flags}。这些条目用于安排下一次配对检查。', '']
        rows = [json.loads(line) for line in (run/name/'diagnostics/per_frame.jsonl').read_text(encoding='utf-8-sig').splitlines()]
        render(output,name,case,rows,run/name/'diagnostics/timing',STAGES)
    report += ['## 判读范围', '',
        '- 理想输入采用同一内参下0.5强度的满场径向向量，主要检查MSTd几何和动态读出。图像可见点的局部评分单独统计。',
        '- 瞬时航向列使用同一模板和局部二次读出，动态航向使用正常模型实际逐tick活动。',
        '- 原始带符号驱动、实际V1采样后帧/迹线投影、MT帧内/迹线活动及E/I时序均在源运行diagnostics下。',
        '- 方向分组按实际像素位移保存于localization.json。连续切换的恢复指标要求连续3帧局部MAE≤22.5°且覆盖率≥80%，保留原生输出时刻。',
        '- KITTI局部参考采用Farneback诊断，航向使用外部位姿参考。真实数据的局部指标另行解释。',
        '- ±7°旧刺激使用场景211，0°和静态旧刺激使用场景97。每个条件分别对照自身真值，镜像配对共享场景。第二轮的各航向共享场景211。',
        '- 首次异常项依据固定诊断阈值生成，样本具有时空相关性，神经采样的稳定性由其他种子复核。', '']
    (output/'REPORT.md').write_text('\n'.join(report),encoding='utf-8')
    dump_json(output/'localization_flags.json',localization)
    register_run(output,dict(schema='mstd-artifact-v1',id=output.name,kind='comparison',status='completed',
        parent_run_ids=[artifact['id']],stimulus_ids=artifact['stimulus_ids'],input_paths=[run.relative_to(ROOT).as_posix()],
        source_hashes={'tools/review_layer_localization.py':file_sha256(Path(__file__))},
        notes='Aligned per-layer direction, candidate heading, published coverage and E/I timing; fixed diagnostic flags.'))
    print('OUTPUT',output)


def translation_global_errors(source,case):
    bundle = Path(case['bundle'])
    if not bundle.is_dir():
        bundle = ROOT/'input/stimuli/selfmotion/layer_localization__mixed__dt50ms__v01'
    truth = [json.loads(line) for line in (bundle/case['truth']).read_text(encoding='utf-8-sig').splitlines()]
    result = {}
    for stage in STAGES:
        folder = source/'monitors/mt_readout_activity' if stage=='mt_trace' else source/'diagnostics'/stage
        metadata = json.loads((folder/'metadata.json').read_text(encoding='utf-8-sig'))
        values = np.memmap(folder/'values.f32',mode='r',dtype='<f4',shape=tuple(metadata['shape']))
        errors = []
        for frame in range(case['warmup_frames'],len(values)):
            positions,reference,moving = motion_reference(case,truth,frame,case['width'],case['height'])
            predicted = sample_field(vectors_from_activity(values[frame],metadata['directions_rad']),positions)[moving].sum(axis=0)
            expected = reference[moving].sum(axis=0)
            denominator = np.linalg.norm(predicted)*np.linalg.norm(expected)
            if denominator>1e-12:
                errors.append(float(np.degrees(np.arccos(np.clip(np.dot(predicted,expected)/denominator,-1,1)))))
        result[stage] = float(np.mean(errors)) if errors else None
        values._mmap.close()
    return result


def render(output,name,case,rows,timing_path,stages):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(4,1,figsize=(12,12),constrained_layout=True)
    colors = ['#475cbd','#a374c9','#b88721','#e16a43','#228c79']
    frame = np.array([row['frame'] for row in rows])
    for stage,color in zip(stages,colors):
        axes[0].plot(frame,[row['stages'][stage]['direction']['direction_mae_deg'] for row in rows],label=stage,color=color)
        axes[1].plot(frame,[row['stages'][stage]['direction']['direction_coverage'] for row in rows],label=stage,color=color)
        if case.get('heading_deg') is not None:
            axes[2].plot(frame,[row['stages'][stage]['instant']['candidate_deg'] for row in rows],label=stage+' instantaneous',color=color,alpha=.6)
    axes[0].set(ylabel='Local direction MAE (deg)',title=name+' per-layer direction and timing')
    axes[1].set(ylabel='Direction output coverage',ylim=(0,1.02))
    if case.get('heading_deg') is not None:
        axes[2].axhline(case['heading_deg'],color='black',label='GT heading')
    axes[2].plot(frame,[row['dynamic']['candidate_deg'] for row in rows],color='#cf243b',label='actual MSTd dynamic candidate',linewidth=2)
    formal = [row['dynamic']['formal_deg'] for row in rows]
    axes[2].scatter(frame,[np.nan if value is None else value for value in formal],color='#cf243b',s=9,label='accepted heading')
    if rows and 'ideal' in rows[0]:
        axes[2].plot(frame,[row['ideal']['candidate_deg'] for row in rows],color='#172235',linestyle='--',label='ideal MSTd candidate')
    axes[2].set(ylabel='Horizontal heading (deg)',xlabel='Input frame index')
    for axis in axes[:3]:
        axis.axvspan(0,19,color='grey',alpha=.12)
        axis.grid(alpha=.2)
        axis.legend(fontsize=7,ncol=3)
    metadata = json.loads((timing_path/'metadata.json').read_text(encoding='utf-8-sig'))
    values = np.memmap(timing_path/'values.f32',mode='r',dtype='<f4',shape=tuple(metadata['shape']))
    time = np.array(metadata['timestamps_s'])*1000
    pixels = case.get('width',320)*case.get('height',96)*8
    dt_s = metadata['dt_ms']/1000
    for index,label in ((0,'MT-E observed spikes'),(1,'MT-I observed spikes')):
        rates = np.convolve(values[:,index]/pixels/dt_s,np.ones(5)/5,mode='full')[:len(values)]
        axes[3].plot(time,rates,label=label+' (5-tick causal mean)')
    axes[3].set(xlabel='Tick-end time (ms)',ylabel='Population mean rate (Hz)')
    second = axes[3].twinx()
    second.plot(time,values[:,2],color='#c64747',alpha=.6,label='E conductance')
    second.plot(time,values[:,3],color='#54789c',alpha=.6,label='I conductance')
    second.set_ylabel('Mean effective conductance')
    axes[3].legend(fontsize=7,loc='upper left')
    second.legend(fontsize=7,loc='upper right')
    fig.savefig(output/(name+'.png'),dpi=150)
    plt.close(fig)
    values._mmap.close()


if __name__=='__main__':
    main()
