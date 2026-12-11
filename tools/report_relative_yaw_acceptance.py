"""Detailed frozen yaw acceptance report; never changes scores or thresholds."""
import json,sys,shutil,math
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from relative_yaw_acceptance import load,verify_freeze
from run_airsim_rotation_baseline import read_rows
from run_holdout_yaw_observer import truth_delta
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def main():
    p=Path(sys.argv[1]).resolve();p.relative_to(ROOT);assert load(p/'completion.json')['complete'];rows=load(p/'per_condition.json');decision=load(p/'acceptance.json');plan=load(p/'plan.json');capture=ROOT/plan['source_capture'];limit=rows[0]['composition_limit_deg'];stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__relative_yaw_independent_acceptance__v01');out.mkdir(exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='running',parent_run_ids=[p.name,capture.name],stimulus_ids=[],input_paths=[p.relative_to(ROOT).as_posix(),capture.relative_to(ROOT).as_posix()],input_sha256=file_sha256(p/'per_condition.json'),notes='Frozen independent relative-yaw acceptance: all conditions, phase windows, spikes, recovery, false rotations and four composition anchors. No adaptation, no normal model integration.')
    try:
        lines=['# 相对偏航独立验收：冻结协议结果','',f"总判定：**{decision['passed']}**；{sum(r['passed'] for r in rows)}/{len(rows)}条件通过。原始输入11条件1100帧，原image_relative_yaw_v03直接观察器；不使用链式跟踪，不运行神经模型。本轮只评价图像相对偏航，不评价平移航向、绝对朝向、6DoF或SLAM。",'',f'累计门槛按实际原始内参计算，1像素角预算为{limit:.6f}°；最大单窗口角误差上限2像素约{math.degrees(math.atan(2/plan["native_intrinsics"]["fx_px"])):.6f}°。这些阈值均采集前写定，未因本批结果修改。','','## 整段：端点20–99','','| 条件 | 有效 | 角增量MAE/P95 | 角速度MAE/P95 | 符号正确率 | 通过 |','|---|---|---|---|---|---|']
        for r in rows:
            w=r['whole'];sign='无适用样本' if w['sign_fraction'] is None else f"{w['sign_fraction']:.1%}";lines.append(f"| {r['case']} | {w['valid']}/80 | {w['angle_mae_deg']:.5f}/{w['angle_p95_deg']:.5f}° | {w['rate_mae_deg_s']:.5f}/{w['rate_p95_deg_s']:.5f}°/s | {sign} | {r['passed']} |")
        lines+=['','每个端点p估计p−4到p的0.416秒增量，角速度是同一区间平均值，不是末端瞬时值。误差在有效观测上计算，覆盖率独立计入。缺失不填0；累计链缺口另判失败。','','## 尖峰、恢复与伪旋转','','| 条件 | 最大角误差 | 连续速率误差>0.5°/s | 变化后恢复帧数 | 全部完整窗口伪旋转次数 |','|---|---|---|---|---|']
        for r in rows:
            rec='; '.join(f"{x['event']}:{x['delay_frames']}" for x in r['recovery']) or '—';false='不适用' if r['false_rotation_crossings'] is None else str(r['false_rotation_crossings']);lines.append(f"| {r['case']} | {r['spikes']['maximum_angle_error_deg']:.5f}° | {r['spikes']['maximum_consecutive_over_line']} | {rec} | {false} |")
        lines+=['','恢复：从变化结束端点起，首次连续3帧有效且窗口速率误差≤0.2°/s，要求≤8帧。伪旋转：仅静止/纯平移，端点4–99中有效估计绝对值≥0.3°/s，要求0次。不是旧阶段的平移航向误发布。','','## 固定8端点窗口','','| 条件 | 事件/锚点/帧 | 有效 | 角MAE | 速率MAE/P95 |','|---|---|---|---|---|']
        for r in rows:
            for s in r['short']:
                m=s['metrics'];lines.append(f"| {r['case']} | {s['event']}/{s['anchor']}/{s['frames']} | {m['valid']}/8 | {m['angle_mae_deg']:.5f}° | {m['rate_mae_deg_s']:.5f}/{m['rate_p95_deg_s']:.5f}°/s |")
        lines+=['','## 四种起点累计检查','','每种起点0/1/2/3都需24个完整有效块，覆盖9.984秒。缺块即累计检查失败，不能跳过或跨缺口累计。前缀最大误差及末端误差绝对值均≤1像素预算。','','| 条件 | 起点 | 有效块 | 前缀最大误差 | 末端有符号误差 | 完整 |','|---|---|---|---|---|---|']
        fmt=lambda v:'不可评分（缺口）' if v is None else f'{v:.5f}°'
        for r in rows:
            for c in r['composition']:lines.append(f"| {r['case']} | {c['anchor']} | {c['valid']}/{c['blocks']} | {fmt(c['prefix_max_error_deg'])} | {fmt(c['final_error_deg'])} | {c['complete']} |")
        lines+=['','## 未通过检查','']+[f"- {r['case']}: "+', '.join(k for k,v in r['checks'].items() if not v) for r in rows if not r['passed']]
        lines+=['','原始采集与冻结合同核验后评分；实际相机位姿仅用于评分，未进入观察器推理。角增量按指定104ms序列时间解释，未把RPC耗时当作帧间隔。实际处理延迟尚未测试。所有结果均保留，既有冻结与阈值未改。当前结果不能自动接入正常模型或SLAM。若后续修改，本批即用于开发回归，需要另留新的独立验收数据。','','![旋转率误差](rate_error_curves.png)','','![四种起点累计误差](composition_curves.png)']
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,axes=plt.subplots(4,3,figsize=(15,12),constrained_layout=True);fig2,axes2=plt.subplots(4,3,figsize=(15,12),constrained_layout=True)
        for ax,ac,r in zip(axes.flat,axes2.flat,rows):
            name=r['case'];rr=load(p/(name+'__intervals.json'));raw=read_rows(capture/name/'frames.jsonl');gt=[None if i<4 else truth_delta(raw[i-4]['scene_pose'],raw[i]['scene_pose']) for i in range(100)];ids=np.arange(20,100);err=[np.nan if not rr[i]['valid'] else abs(rr[i]['yaw_delta_deg']-gt[i])/.416 for i in ids];ax.plot(ids,err);ax.axhline(.2,color='gray',ls=':');ax.axhline(.5,color='gray',ls='--');ax.set_title(name,fontsize=9);ax.set_xlabel('endpoint frame');ax.set_ylabel('window rate error deg/s');ax.grid(alpha=.2)
            for anchor in [0,1,2,3]:
                xs=[];ys=[];error=0.
                for i in range(anchor+4,100,4):
                    if not rr[i]['valid']:
                        ac.scatter([i],[error],color='red',marker='x');break
                    error+=rr[i]['yaw_delta_deg']-gt[i];xs.append(i);ys.append(error)
                ac.plot(xs,ys,label=f'anchor {anchor}')
            ac.axhline(limit,color='gray',ls='--');ac.axhline(-limit,color='gray',ls='--');ac.set_title(name,fontsize=9);ac.set_xlabel('endpoint frame');ac.set_ylabel('cumulative yaw error deg');ac.grid(alpha=.2);ac.legend(fontsize=7)
        for a in list(axes.flat)[len(rows):]+list(axes2.flat)[len(rows):]:a.set_visible(False)
        fig.savefig(out/'rate_error_curves.png',dpi=130);fig2.savefig(out/'composition_curves.png',dpi=130);plt.close(fig);plt.close(fig2)
        (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        for f in ['plan.json','per_condition.json','acceptance.json']:shutil.copy2(p/f,out/f)
        if (p/'capture_integrity_audit.json').exists():shutil.copy2(p/'capture_integrity_audit.json',out/'capture_integrity_audit.json')
        shutil.copy2(__file__,out/'report_snapshot.py');verify_freeze(runtime=True);artifact['status']='completed'
    except BaseException as exc:artifact['status']='failed';(out/'error.json').write_text(json.dumps(dict(type=type(exc).__name__,message=str(exc))),encoding='utf-8');raise
    finally:register_run(out,artifact)
    for folder in [p,out]:(folder/'verification.json').write_text(json.dumps(dict(files_sha256={f.name:file_sha256(f) for f in folder.iterdir() if f.is_file() and f.name!='verification.json'}),indent=2),encoding='utf-8')
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
