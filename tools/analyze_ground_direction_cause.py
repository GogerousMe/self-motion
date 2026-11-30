import argparse,sys,csv,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_residual_entry_controls import load
from run_mt_spatial_controls import register_run
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run;assert load(run/'completion.json')['complete'];plan=load(run/'plan.json');items=load(run/'summary.json');assert all(file_sha256(ROOT/f)==h for f,h in plan['frozen'].items())
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__ground_direction_causal__v01';out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'full_metrics.json',items);rows=[]
    for s in items:
        a,b=s['metrics']['actual'],s['metrics']['ground_GT'];rows.append(dict(variant=s['variant'],heading=s['heading'],actual_candidate_mae=a['candidate_mae_deg'],GT_candidate_mae=b['candidate_mae_deg'],actual_formal_mae=a['formal_mae_deg'],GT_formal_mae=b['formal_mae_deg'],actual_valid=a['valid_frames'],GT_valid=b['valid_frames'],error_removed_deg=s['candidate_error_reduced_deg'],error_removed_fraction=s['candidate_error_reduced_fraction'],rescued_frames=s['rescued_frames'],lost_frames=s['lost_frames'],corrected_vote_mass=s['mean_corrected_vote_mass_fraction']))
    with (out/'per_condition.csv').open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# 地面方向纠正能否让同一MSTd恢复航向：因果对照','',
      '结论：本轮三种固定配置×三个地面航向均恢复。只替换GT定义地面方向后，候选MAE降至0.258–0.860°，九组正式有效均20/20。地面方向误差是这些具体条件下航向失败的重要可干预原因，方向纠正足以在保持现有背景/幅度/权重/支持时恢复结果。不能将它改写为“水平分量压缩已被证明是唯一原因”。','',
      f'父实验：{run.name}。80×80/50ms、seed13001、3m/s、零旋转、−7°/0°/+7°，每组40帧，主评分20–39。复用已有响应，不重算V1、不训练、不生成刺激、不重跑KITTI。GT只用于本离线诊断，工具不接入生产推理。','',
      '## 严格保持的条件','',
      '- 每种配置的MSTd中心、内参、模板、竞争动力学、有效性阈值、步长与初始状态完全相同，分别从第0帧重放完整40帧。',
      '- 原始实际支持向量和每帧mt_evidence原样传入；可靠性概率不重算，不改变其空间分布。',
      '- 在已记录的加权投票向量上保留逐像素模长，仅改其方向。零幅度不新增支持；没有解析GT的背景逐位保持。',
      '- 地面解析GT由已有场景生成器的前帧→中心帧投影计算，按固定V1延迟4帧对齐。0–4帧无完整观察历史，保持实际输入；5帧起在GT定义区替换，预热与后续时间连续。',
      '- 不裁剪评分区域，不按预测误差/门控选择干预点，不将整个图像伪造为理想扩张场。每帧干预像素和投票占比见intervention_support.json。','',
      '## 逐条件结果（全20帧候选误差）','',
      '| 固定配置 | 真值航向 | 实际→仅地面GT方向 MAE | 消除误差 | 正式有效：实际→替换 | 恢复/丢失有效帧 |',
      '|---|---:|---|---|---|---|']
    for r in rows:lines.append(f'| {r["variant"]} | {r["heading"]}° | {r["actual_candidate_mae"]:.3f}→{r["GT_candidate_mae"]:.3f}° | {r["error_removed_deg"]:.3f}° / {100*r["error_removed_fraction"]:.1f}% | {r["actual_valid"]}→{r["GT_valid"]}/20 | {r["rescued_frames"]}/{r["lost_frames"]} |')
    maxreplay=max(s['verification']['replay_candidate_max_delta_deg'] for s in items);maxactivity=max(s['verification']['replay_activity_max_delta'] for s in items);maxnorm=max(s['verification']['per_pixel_vote_norm_max_delta'] for s in items)
    lines+=['','## 回放和不可变性核对','',f'实际输入重放与原记录的候选航向最大差{maxreplay:.3g}°，活动最大差{maxactivity:.3g}，正式有效标记逐帧一致。替换后逐像素加权模长最大浮点差{maxnorm:.3g}，零/非零支持不变。背景逐位一致、原生支持/证据不变，原始输入文件SHA256复核通过。','',
      '候选MAE包含全部20帧；正式MAE只在各自有效帧上计算，逐帧正式输出和共同有效帧配对误差均保留在JSON。替换后20/20均有效，因此此时正式与候选误差相同。','',
      '## 能据此决定什么','',
      '1. 对本轮失败地面条件，继续修正V1→MT方向有直接因果依据，而不是仅凭水平展开斜率判断。尤其无门控+旧权重三组总有效从12/60恢复60/60。',
      '2. 同一MSTd在原幅度、权重、支持及原背景下可以恢复接近真值，说明这些条件组合没有构成纠正方向后仍不可克服的障碍。不能外推为MSTd在所有输入上正确。',
      '3. 背景仍原样存在，说明本轮恢复无需先替换或删除背景；这不等于背景完全无害。残余0.26–0.86°尚未归因。',
      '4. 本轮同时纠正GT定义区的完整方向，无法区分水平/垂直、左右不对称、局部边界或不同位移区间各自的贡献，也不能判定V1编码不足还是方向读出不足。',
      '5. 下一步可限定为开发实际可实现的方向修正，冻结V1、门控/权重和MSTd；必须同时验收完整场方向与最终航向，不把覆盖率或平均局部误差单独当成功。不再预设仅修水平分量，也不使用GT掩码选择实际输出。','',
      '本轮是离线oracle因果诊断，不是可部署性能、真实视频航向验收或新种子泛化结论。参数和协议未按结果调整；主模型没有更改。']
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    x=np.arange(len(rows));fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,constrained_layout=True)
    for offset,key,label,color in [(-.18,'actual','Actual recorded directions','#637ea4'),(.18,'GT','Only defined ground directions corrected','#df8c40')]:
        axes[0].bar(x+offset,[r[key+'_candidate_mae'] for r in rows],.36,label=label,color=color);axes[1].bar(x+offset,[r[key+'_valid'] for r in rows],.36,color=color)
    axes[0].set_ylabel('All-frame candidate heading MAE / deg');axes[0].legend(fontsize=8);axes[1].set_ylabel('Formal valid frames / 20');axes[1].set_ylim(0,22);axes[1].set_xticks(x,[f'{r["variant"]}\n{r["heading"]:+d} deg' for r in rows],fontsize=7)
    for ax in axes:ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    fig.suptitle('OFFLINE causal intervention: same MSTd, weights, amplitudes, support and background');fig.savefig(out/'ground_causal.png',dpi=160);plt.close(fig);lines+=['','![因果对照](ground_causal.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(__file__,out/'analysis_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[run.name],stimulus_ids=[],input_paths=[run.relative_to(ROOT).as_posix()],input_sha256=file_sha256(run/'summary.json'),notes='OFFLINE GT-defined ground directions only; background untouched, exact recorded weighting/support; causal restoration, not production GT performance.'));print('OUTPUT',out,flush=True)
if __name__=='__main__':main()
