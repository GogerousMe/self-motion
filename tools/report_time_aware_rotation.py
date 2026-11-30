"""Report time-aware prototype without relabeling development replay as acceptance."""
import sys,shutil,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_airsim_rotation_baseline import load,read_rows
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from check_yaw_timing_factorial import RUN

def main():
    parent=Path(sys.argv[1]);parent=parent if parent.is_absolute() else ROOT/parent
    rows=load(parent/'per_condition.json');synthetic=load(parent/'trajectory_controls.json');plan=load(ROOT/RUN/'plan.json');bundle=ROOT/plan['bundle']
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__time_aware_rotation__v01');out.mkdir(parents=True,exist_ok=False)
    select=lambda name,key:next(r['metrics'] for r in rows if r['case']==name and r['variant']==key)
    lines=['# 时间感知旋转补偿原型：固定配置回放','',
    '本轮仅新增研究接口：用观察窗口中点标记角速度，稳健拟合其随时间的变化，在固定MT中心p−4处求值；像素尺度与旋转像素场采用同一中心的对称瞬时接口。所有观察端点≤p−1，未使用输出p之后的图像；保留原有MT中心延迟，并分别评分中心与当前时刻，未移动真值曲线。冻结V1、MT、权重、门控、MSTd及发布门槛，缺测回退原方向，不填零或真值。额外像素位移模长来自图像方法，不能称为纯MT内部的速度估计。','',
    '结论：两组反向混合的中心整段MAE由1.970°/1.852°降至0.907°/0.964°；当前时刻MAE由2.293°/2.239°降至1.304°/1.467°。反向后61–64帧中心MAE由5.393°/4.162°降至2.157°/0.355°，说明时间接口是已证实的重要误差贡献。左侧短窗口与个别尖峰仍未解决；右反向全段最大中心误差7.442°、当前最大8.274°。纯平移+7°略有退步（0.568°→0.653°）。因此保留为研究候选，不替换正式入口。','',
    '该九组已用于定位失败，以下是开发回归，不是新的独立验收。独立轨迹仅检验时间估计机制，不能替代图像运动的端到端验收。','',
    '## 独立轨迹（81011/81012/81013，噪声/缺测/离群点）','',
    '| 轨迹 | 原中位数MAE °/s | 时间感知MAE °/s | 原→新有效覆盖 |','|---|---:|---:|---|']
    for name in ['steady','acceleration','smooth_reversal','start_stop']:
        rr=[[r for r in synthetic if r['trajectory']==name and r['condition']=='noise_missing_outlier' and r['method']==method] for method in ['frozen_median','time_aware']];a,b=[float(np.mean([r['mae_deg_s'] for r in group])) for group in rr];cov=[sum(r['valid'] for r in group)/sum(r['total'] for r in group) for group in rr];lines.append(f'| {name} | {a:.4f} | {b:.4f} | {cov[0]:.1%}→{cov[1]:.1%} |')
    lines+=['','固定长度局部线性拟合对平滑变化有明显收益，但匀速噪声和突变起停并非全都改善；没有依据声称滤波噪声/延迟取舍已全面解决。时间拟合残差与空间删块敏感度只是不确定性代理，未校准为概率。','',
    '## 整段20–99帧，所有回退帧计入','',
    '| 条件 | 中心MAE 原→新 | 当前MAE 原→新 | 新当前P95 | 正式有效 原→新 |','|---|---:|---:|---:|---|']
    for c in plan['cases']:
        name=c['name'];a=select(name,'frozen');b=select(name,'time_aware')
        if a['translation_heading_defined']:lines.append(f'| {name} | {a["center_candidate_mae_deg"]:.3f}°→{b["center_candidate_mae_deg"]:.3f}° | {a["current_candidate_mae_deg"]:.3f}°→{b["current_candidate_mae_deg"]:.3f}° | {b["current_candidate_p95_deg"]:.3f}° | {a["valid_frames"]}/80→{b["valid_frames"]}/80 |')
        else:lines.append(f'| {name} | 无平移航向定义 | 无定义 | — | 全段误发布{a["false_publications_all"]}→{b["false_publications_all"]}/100 |')
    phases=[];lines+=['','## 变化阶段（中心GT）','', '| 条件 | 阶段 | 原MAE | 新MAE | 新当前MAE | 新最大中心误差 | 新发布 |','|---|---|---:|---:|---:|---:|---|']
    for name in ['mixed_reversal_left','mixed_reversal_right']:
        c=next(c for c in plan['cases'] if c['name']==name);truth=read_rows(bundle/c['truth']);record={key:load(parent/(name+'__'+key+'.json')) for key in ['frozen','time_aware']}
        for label,lo,hi in [('start',20,30),('after_start',31,34),('reverse',50,60),('after_reverse',61,64),('stop',80,90),('after_stop',91,94)]:
            metrics={}
            for key,rr in record.items():
                ids=range(lo,hi+1);ce=[abs(rr[i]['candidate_alpha_x_deg']-truth[i-4]['expected_heading_deg']) for i in ids];cu=[abs(rr[i]['candidate_alpha_x_deg']-truth[i]['expected_heading_deg']) for i in ids];metrics[key]=dict(center_mae=float(np.mean(ce)),current_mae=float(np.mean(cu)),center_max=float(np.max(ce)),published=sum(rr[i]['bearing_valid'] for i in ids),frames=hi-lo+1)
            a,b=metrics['frozen'],metrics['time_aware'];phases.append(dict(case=name,window=label,metrics=metrics));lines.append(f'| {name} | {label} | {a["center_mae"]:.3f}° | {b["center_mae"]:.3f}° | {b["current_mae"]:.3f}° | {b["center_max"]:.3f}° | {b["published"]}/{b["frames"]} |')
    dump_json(out/'full_phase_metrics.json',phases)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for (ax,err),name in zip(axes,['mixed_reversal_left','mixed_reversal_right']):
        c=next(c for c in plan['cases'] if c['name']==name);truth=read_rows(bundle/c['truth']);gt=np.array([truth[max(0,i-4)]['expected_heading_deg'] for i in range(100)],float)
        ids=np.arange(20,100);ax.plot(ids,gt[20:],color='#aa8600',label='GT fixed MT center p-4');ax.plot(ids,[r['expected_heading_deg'] for r in truth[20:]],color='#aa8600',ls=':',alpha=.6,label='GT current p')
        for key,col in [('frozen','#b45050'),('time_aware','#168590')]:
            rr=load(parent/(name+'__'+key+'.json'));pred=np.array([r['candidate_alpha_x_deg'] for r in rr]);ax.plot(ids,pred[20:],color=col,label=key);err.plot(ids,np.abs(pred-gt)[20:],color=col,label=key)
        for a in [ax,err]:a.set_xlim(20,99);a.axvspan(61,64,alpha=.12,color='gray');a.grid(alpha=.2);a.set_xlabel('Output frame');a.legend(fontsize=7)
        ax.set_title(name);ax.set_ylabel('Heading / deg');err.set_title('Absolute error vs fixed center');err.set_ylabel('Error / deg')
    fig.suptitle('Time-aware rotation / development regression, frozen V1-MT-MSTd');fig.savefig(out/'heading_timing_curves.png',dpi=160);plt.close(fig)
    lines+=['','## 判读边界','',
    '这轮能检验时间接口是否带来可重复收益；它同时更换角速度时刻估计和与其对齐的像素尺度，不能把全部增益单独归给某个数值项。原接口逐帧重放核验在replay_verification.json，最大差<1e−6°。支持、原生MT模长及可靠性保持；对称尺度的一致性检查只决定哪些位置实施补偿，不使用真值选取投票点。','',
    '下一步范围：冻结本候选，采用新的偏航变化时刻、变化快慢和缺测条件做独立图像验收；同时保留静止、纯平移、纯旋转检查。延用整段中心及当前MAE≤2°、P95≤5°、有效≥76/80，静止/纯旋转不误发布；另外单列原有阶段窗口和最大误差，不让整段平均掩盖尖峰。参数和既有门槛不变。本轮无需重新跑服务器神经响应。若新条件仍失败，先做相同支持/模长下的旋转或图像尺度替换诊断，区分残余时间误差和尺度/MT方向误差，再决定修改，不能直接重训V1或MT。左侧短窗口和个别尖峰须作为明确残差保留。当前没有接入正式模型入口，也没有修改阈值或推送Git。','',
    '![航向与误差](heading_timing_curves.png)','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    for f in ['per_condition.json','trajectory_controls.json','replay_verification.json','plan.json']:shutil.copy2(parent/f,out/f)
    shutil.copy2(__file__,out/'report_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[parent.name],stimulus_ids=[],input_paths=[parent.relative_to(ROOT).as_posix()],input_sha256=file_sha256(parent/'per_condition.json'),notes='Time-aware prototype trajectory controls and fixed failed-holdout development regression; center/current and short phases preserved; no independent heading acceptance or production integration.'));print('OUTPUT',out)
if __name__=='__main__':main()
