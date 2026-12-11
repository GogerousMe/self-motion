"""Standalone yaw development metrics, with gaps and uncovered tail explicit."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from time_interface_acceptance import load,verify_freeze
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def main():
    p=Path(sys.argv[1]).resolve();p.relative_to(ROOT);assert load(p/'completion.json')['complete'];rs=load(p/'per_condition.json');stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__relative_yaw_standalone_development__v01');out.mkdir(exist_ok=False)
    lines=['# 相对偏航独立输出：首轮开发评估','','采用原image_relative_yaw_v03保存观测，未使用链式候选。此为开发结果，不是新的独立验收。原平移补偿基线及正常模型入口未改。','','## 输出与时间','','端点p描述图像p−4到p，时长0.416秒，相机右转为正。输出角增量及窗口平均角速度，不是单帧增量、瞬时速度或地图朝向。available_after_frame只表达处理端点帧后可用，处理延迟未知，不以指定序列时间代替处理耗时。无效角度为null而非0。','','## 主评分：端点20–99','','| 条件 | 有效 | 角增量MAE | 角增量P95 | 角增量最大误差 | 角速度MAE | 零旋转越线帧 |','|---|---|---|---|---|---|---|']
    for r in rs:
        w=r['whole'];cross='—' if w['rate_line_crossings'] is None else str(w['rate_line_crossings'])
        lines.append(f"| {r['case']} | {w['valid']}/{w['total']} | {w['angle_mae_deg']:.5f}° | {w['angle_p95_deg']:.5f}° | {w['angle_max_deg']:.5f}° | {w['rate_mae_deg_s']:.5f}°/s | {cross} |")
    lines+=['','误差仅在有效观测上计算，覆盖率单列，不补零。静止及纯平移均没有越过0.3°/s诊断线；该线沿用原分辨尺度，不是已验收的独立偏航发布门槛。所有适用非零旋转符号检查均为100%。4–99全部完整窗口指标另保存在per_condition.json。','','## 固定启动/反向/停止窗口','','按轨迹事件开始及结束帧各取8个端点，不搜索时延或错误后选窗。真值也对应4帧区间，不与末端瞬时角速度混比。','','| 条件 | 事件/锚点/帧 | 有效 | 角增量MAE | 最大角误差 |','|---|---|---|---|---|']
    for r in rs:
        for w in r['short']:
            m=w['metrics'];lines.append(f"| {r['case']} | {w['event']}/{w['anchor']}/{w['frames']} | {m['valid']}/{m['total']} | {m['angle_mae_deg']:.5f}° | {m['angle_max_deg']:.5f}° |")
    lines+=['','## 不重叠区间与局部累计','','固定选择0→4、4→8、…、92→96，共24块，覆盖9.984秒；96→99的0.312秒未估计，不缩短窗口补齐。滑动输出不能直接累加；缺失块使局部累计段断开，不跨缺口接续。','','| 条件 | 有效块 | 连续段 | 段末累计误差（估计−真值） |','|---|---|---|---|']
    for r in rs:
        segments=[(s['start_frame'],s['end_frame']) for s in r['valid_segments']]
        errors=', '.join('{:.5f}°'.format(s['signed_error_deg']) for s in r['valid_segments'])
        lines.append(f"| {r['case']} | {r['nonoverlap_valid']}/{r['nonoverlap_blocks']} | {segments} | {errors} |")
    lines+=['','固定起点的24块均有效，但端点38/39的无效滑动窗口恰好不在固定端点上，不能用24/24替代滑动窗口覆盖率，也不能据此宣称任意起点都无缺失。缺口断开行为已由测试验证。','','静止累计误差约0.00101°，+9°纯平移约0.34478°；没有超过0.3°/s不代表微小偏差不会累计。本阶段尚未制定累计漂移验收线，不能据此宣布通过。标量累计仅针对本批偏航轨迹，不是一般三轴旋转组合。','','## 接口与评分文件分开','','__intervals.json与__nonoverlap_blocks.json不包含GT；__block_scores.json、__valid_segments_scores.json及汇总是离线真值评分，不能反馈推理。阶段接口说明位于docs/RELATIVE_YAW_STAGE_V01.md。5项接口测试通过，冻结88项哈希保持不变。','','## 下一步','','应先写定单独的偏航验收协议，明确角增量误差、覆盖率、静止/纯平移误报、变化窗口及累计漂移要求，并检查不同非重叠起点和缺失，再冻结方法并采集新轨迹独立验收。漂移标准应根据后续用途确定，不从本批数据反推恰好通过的门槛。现有11条件已参与开发。暂停的平移补偿排错不在本轮恢复，不拓展到速度、完整位姿或SLAM。','','![开发指标](angle_metrics.png)']
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True);names=[r['case'] for r in rs];x=list(range(len(rs)))
    axes[0].bar(x,[r['whole']['angle_mae_deg'] for r in rs]);axes[0].set_ylabel('four-frame yaw increment MAE / deg')
    axes[1].bar(x,[r['valid_segments'][0]['signed_error_deg'] for r in rs]);axes[1].set_ylabel('yaw sum error, frame 0 to 96 / deg');axes[1].axhline(0,color='gray')
    for ax in axes:ax.set_xticks(x,names,rotation=80,fontsize=7);ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'angle_metrics.png',dpi=150);plt.close(fig);(out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    for f in ['plan.json','per_condition.json']:shutil.copy2(p/f,out/f)
    shutil.copy2(__file__,out/'report_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[p.name],stimulus_ids=[],input_paths=[p.relative_to(ROOT).as_posix()],input_sha256=file_sha256(p/'per_condition.json'),notes='Standalone relative-yaw stage, explicit intervals and nonoverlap segments; development only, no absolute heading/pose or independent acceptance.'))
    for folder in [p,out]:(folder/'verification.json').write_text(json.dumps(dict(files_sha256={f.name:file_sha256(f) for f in folder.iterdir() if f.is_file() and f.name!='verification.json'}),indent=2),encoding='utf-8')
    print('FROZEN',len(verify_freeze()['files_sha256']));print('OUTPUT',out)

if __name__=='__main__':main()
