"""Summarize one fixed additive rescue trial; never tune it on test outputs."""
import argparse,sys,json,csv,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_residual_entry_controls import load
from run_mt_spatial_controls import register_run


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=Path(args.run);run=run if run.is_absolute() else ROOT/run
    assert load(run/'completion.json')['complete'];plan=load(run/'plan.json');items=load(run/'summary.json')
    assert all(file_sha256(ROOT/f)==digest for f,digest in plan['frozen'].items())
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__motion_rescue_controls__v01';out.mkdir(parents=True,exist_ok=False)
    moving=[s for s in items if not s['case']['static']];static=[s for s in items if s['case']['static']]
    data=[]
    for s in moving:
        h=s['heading'];local=s['local'];c=s['case'];b=s['displacement_bins']['1_to_2']
        data.append(dict(scene=c['scene'],heading_deg=c['heading_deg'],speed_mps=c['speed_mps'],old_heading_mae=h['old']['formal_mae_deg'],new_heading_mae=h['rescue']['formal_mae_deg'],
            old_candidate_mae=h['old']['candidate_mae_deg'],new_candidate_mae=h['rescue']['candidate_mae_deg'],old_valid=h['old']['valid_frames'],new_valid=h['rescue']['valid_frames'],evaluation_frames=h['old']['frames'],
            common_valid_frames=s['common_valid_frames'],old_common_mae=s['common_valid_mae_deg']['old'],new_common_mae=s['common_valid_mae_deg']['rescue'],
            old_local_mae=local['old']['direction_mae_deg'],new_local_mae=local['rescue']['direction_mae_deg'],old_coverage=local['old']['coverage'],new_coverage=local['rescue']['coverage'],
            old_correct_emitted=local['old']['correct_and_emitted_fraction'],new_correct_emitted=local['rescue']['correct_and_emitted_fraction'],added_correct=local['new_correct'],added_wrong=local['new_wrong'],
            old_1to2_coverage=b['old']['coverage'],new_1to2_coverage=b['rescue']['coverage'],added_1to2_correct=b['new_correct'],added_1to2_wrong=b['new_wrong'],
            old_horizontal_slope=local['old']['horizontal_slope'],new_horizontal_slope=local['rescue']['horizontal_slope']))
    dump_json(out/'per_condition.json',data);dump_json(out/'full_metrics.json',items)
    with (out/'per_condition.csv').open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,list(data[0]));writer.writeheader();writer.writerows(data)
    improved=sum(v['new_heading_mae']<v['old_heading_mae'] for v in data)
    stats=dict(moving_conditions=len(data),heading_improved_conditions=improved,old_condition_mean_heading_mae=float(np.mean([v['old_heading_mae'] for v in data])),new_condition_mean_heading_mae=float(np.mean([v['new_heading_mae'] for v in data])),
        old_condition_mean_candidate_mae=float(np.mean([v['old_candidate_mae'] for v in data])),new_condition_mean_candidate_mae=float(np.mean([v['new_candidate_mae'] for v in data])),
        old_formal_valid=sum(v['old_valid'] for v in data),new_formal_valid=sum(v['new_valid'] for v in data),moving_evaluation_frames=sum(v['evaluation_frames'] for v in data),
        restored_correct=sum(v['added_correct'] for v in data),restored_wrong=sum(v['added_wrong'] for v in data),old_accepted_removed_pixels=sum(s['preservation']['old_accepted_removed_pixels'] for s in items),
        old_accepted_vector_max_delta=max(s['preservation']['old_accepted_vectors_max_delta'] for s in items),frozen_reliability_max_delta=max(s['preservation']['frozen_reliability_max_delta'] for s in items),
        static_added_pixels=sum(s['added_pixels_all_frames'] for s in static),static_old_false=sum(s['all_frame_static_false_publications']['old'] for s in static),static_new_false=sum(s['all_frame_static_false_publications']['rescue'] for s in static),static_frames=sum(s['case']['frames'] for s in static),promoted=False,
        interpretation='Preservation and identical-static safety alone do not constitute heading acceptance; retain as diagnostic opt-in candidate.')
    dump_json(out/'aggregate.json',stats)
    fmt=lambda x:'—' if x is None else f'{x:.2f}'
    lines=['# 旧门控误删：只补回候选的同V1配对检查','',f'父实验：{run.name}。候选先在独立训练种子12001/12002拟合，并在14001/14002校准；本次13001仅评分，不回调参数。该种子曾被项目观察，不称全新盲测。','',
        '## 修改和保持不变的部分','',
        '只在旧门控拒绝的位置增加运动判别分支。旧接受位置直接保留；新增点由V1可观测特征及p−4/p−5/p−7原图局部变化决定，并须保留原始模长≥0.02。模型不接收航向、位移、深度或方向正确性真值。运动标签只用于离线训练。',
        'V1、方向修正权重、旧门控、原模长配方、可靠性模型、MSTd模板/动力学/有效性阈值均不变；旧门控本身没有重训练。新增点保留各自原模长，全图总证据随支持增加而改变；可靠性概率数值逐像素不变。所有旧保留像素向量逐位核对。',
        '候选为连续MT研究分支，默认关闭；不是脉冲MT。重复静态图像的零新增来自明确的图像变化保护规则，不能据此外推到曝光变化、传感器噪声或轻微相机抖动。','',
        '## 同条件航向与局部方向结果','',
        '80×80、50ms、3m/s、零旋转，三类图像场景×−7°/0°/+7°。每组固定前20帧预热、20–39帧评分。局部真值固定补偿V1延迟4帧，评分位置与基线完全相同，不用真值选择实际输出。正式无效输出不当0°；每组有效数与候选误差保留在JSON/CSV中。','',
        '| 场景 | 真值航向 | 全20帧候选MAE：旧→补回 | 正式MAE：旧→补回 | 有效帧：旧→补回 | 局部覆盖：旧→补回 | 局部MAE：旧→补回 | 新增正确/错误样本 |',
        '|---|---:|---:|---:|---|---|---|---|']
    for v in data:lines.append(f'| {v["scene"]} | {v["heading_deg"]}° | {fmt(v["old_candidate_mae"])}→{fmt(v["new_candidate_mae"])}° | {fmt(v["old_heading_mae"])}→{fmt(v["new_heading_mae"])}° | {v["old_valid"]}→{v["new_valid"]}/20 | {v["old_coverage"]*100:.1f}→{v["new_coverage"]*100:.1f}% | {fmt(v["old_local_mae"])}→{fmt(v["new_local_mae"])}° | {v["added_correct"]}/{v["added_wrong"]} |')
    lines+=['','正确指局部方向误差≤22.5°，其余为错误；仅对新增且达到0.02输出阈值的样本离线统计。数目为像素×时间采样，不是独立场景数；点场景双线性采样可受到相邻新增像素影响，不能将采样向量变化误认为原像素被删除。','',
        '## 原问题所在的1–2像素/帧区间','',
        '| 场景 | 航向 | 覆盖：旧→补回 | 新增正确/错误 |','|---|---:|---|---|']
    for v in data:
        if v['scene']=='ground':lines.append(f'| ground | {v["heading_deg"]}° | {100*v["old_1to2_coverage"]:.1f}→{100*v["new_1to2_coverage"]:.1f}% | {v["added_1to2_correct"]}/{v["added_1to2_wrong"]} |')
    lines+=['','## 验证结果与结论','',
        f'旧接受位置被删除：{stats["old_accepted_removed_pixels"]}。旧接受位置向量最大差：{stats["old_accepted_vector_max_delta"]}。冻结可靠性概率最大差：{stats["frozen_reliability_max_delta"]}。三个重复静态组全{stats["static_frames"]}帧新增{stats["static_added_pixels"]}像素，正式误发布{stats["static_old_false"]}→{stats["static_new_false"]}。',
        f'新增正确{stats["restored_correct"]}、新增错误{stats["restored_wrong"]}个评分样本；九组等条件的全帧候选MAE {stats["old_condition_mean_candidate_mae"]:.3f}→{stats["new_condition_mean_candidate_mae"]:.3f}°，正式有效帧{stats["old_formal_valid"]}→{stats["new_formal_valid"]}/{stats["moving_evaluation_frames"]}。正式MAE改善{improved}/{len(data)}组。正式MAE在各自有效帧上计算，不能因拒绝帧增加而宣称精度改善；同一批共同有效帧的配对误差也保存于CSV。该均值只描述本轮条件，不能代替逐组回归。',
        '**旧门控删掉部分正确信息的问题确实存在，恢复正确点也已实测；但运动检测不等于方向可靠性判断，不能保证被补回的方向都正确。** 旧接受位置完整保留，也不能保证全图MSTd结果不受新增错误投票影响。',
        '**不把候选设为主模型，不因静态通过或覆盖提升就称航向问题解决。** 地面仍须同时达到局部MAE≤22.5°、覆盖≥95%，并达到已有航向筛查的有效率及相对理想径向诊断误差要求。',
        '下一次只针对新版方向场的补回可靠性进行处理：先离线报告旧拒绝区的正确/错误方向可观测特征差异，验证能否由独立训练数据预测局部方向是否可靠；不要再将“有运动”直接等同“适合MSTd投票”。此处没有新增方向可靠性训练，也没有用测试结果挑阈值。',
        '在受控地面航向回归通过之前，不要求服务器重跑整批KITTI，也不增加反馈或放宽MSTd门槛。真实非零航向验证、困难纹理、速度/帧率/视场变化仍独立保留缺口。','']
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    x=np.arange(len(data));fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True,constrained_layout=True)
    for ax,keys,title,scale in [(axes[0],('old_candidate_mae','new_candidate_mae'),'All-frame candidate MAE / deg',1),(axes[1],('old_coverage','new_coverage'),'Local output coverage / %',100),(axes[2],('old_local_mae','new_local_mae'),'Local direction MAE / deg',1)]:
        ax.bar(x-.18,[v[keys[0]]*scale for v in data],.36,label='Frozen baseline',color='#637ea4');ax.bar(x+.18,[v[keys[1]]*scale for v in data],.36,label='Additive motion rescue',color='#df8c40');ax.set_ylabel(title);ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    for i,v in enumerate(data):axes[0].text(i+.18,v['new_candidate_mae']+.07,f'{v["new_valid"]}/20',ha='center',fontsize=8)
    axes[0].legend();axes[0].set_ylim(top=max(v['new_candidate_mae'] for v in data)+.65);axes[1].axhline(95,color='gray',ls='--',lw=1);axes[2].axhline(22.5,color='gray',ls='--',lw=1)
    axes[-1].set_xticks(x,[f'{v["scene"]}\n{v["heading_deg"]:+d} deg' for v in data]);fig.suptitle('Same-V1 rescue test: preserved old outputs do not guarantee better heading\n80x80 / 50ms / speed3m/s / seed13001; frames20-39')
    fig.savefig(out/'paired_metrics.png',dpi=160);plt.close(fig)
    lines+=['![配对结果](paired_metrics.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(__file__,out/'analysis_snapshot.py')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[run.name],stimulus_ids=[Path(plan['cases'][0]['stimulus']).parent.name],input_paths=[run.relative_to(ROOT).as_posix()],input_sha256=file_sha256(run/'summary.json'),notes='Additive rescue preservation, recovered correct/error and same-V1 local/heading regressions; candidate not promoted.'))
    print(json.dumps(dict(output=str(out),aggregate=stats),ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
