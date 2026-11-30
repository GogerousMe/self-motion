"""Image-only rotation observer evaluation; no joint-heading integration yet."""
import sys,csv,shutil,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from prototypes.image_relative_yaw_v03 import estimate,yaw_from_relative_rotation
from run_airsim_rotation_baseline import load,read_rows
from prepare_airsim_heading_stimuli import intrinsics_from_projection,verify_checksums
from validate_airsim_capture import rotation
from run_mt_spatial_controls import register_run
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
SOURCE='experiments/validation/20261128_192312_159648__airsimnh_road090_yaw_holdout_v01_capture__airsim_rpc__r01'
CONFIG='configs/prototypes/image_relative_yaw_v03.json'
ACTIVE_OUT=None

def truth_delta(previous,current):
    # Ground truth evaluation only; optical coordinate change from FRD camera poses.
    s=np.array([[0,1,0],[0,0,1],[1,0,0]],dtype=float)
    r21=s@rotation(current['orientation_xyzw']).T@rotation(previous['orientation_xyzw'])@s.T
    return yaw_from_relative_rotation(r21)

def main():
    global ACTIVE_OUT
    cv2.setNumThreads(1);cfg=load(ROOT/CONFIG);config_sha=file_sha256(ROOT/CONFIG);module=ROOT/'tools/prototypes/image_relative_yaw_v03.py';module_sha=file_sha256(module);source=ROOT/SOURCE
    assert load(source/'completion.json')['complete'] and load(source/'restore.json')['ok'];source_files=verify_checksums(source);k=intrinsics_from_projection(load(source/'camera_info.json')['scene_projection_matrix'],640,192)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__holdout_image_yaw4_v03__opencv_cpu__r01');out.mkdir(parents=True,exist_ok=False);ACTIVE_OUT=out
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[source.name,'20261128_170531__image_yaw_v03_controls__opencv_cpu__r01'],stimulus_ids=[],input_paths=[SOURCE,CONFIG],input_sha256=file_sha256(source/'checksums.json'),notes='Image-only causal4-frame relative yaw observer; no GT/depth/pose/labels at inference, no joint-template integration. Uses original640x192 images.')
    criteria=dict(rate_mae_max_deg_s=.2,rate_p95_max_deg_s=.5,minimum_valid_fraction=.95,nonzero_sign_fraction=.95)
    dump_json(out/'artifact.json',artifact);dump_json(out/'completion.json',dict(complete=False));dump_json(out/'plan.json',dict(config=cfg,config_sha256=config_sha,module_sha256=module_sha,intrinsics=k,criteria=criteria,input_resolution=[640,192],source_files_verified=source_files,GT_inference=False,causal=True,nominal_duration_s=.416));shutil.copy2(module,out/'observer_snapshot.py');shutil.copy2(__file__,out/'runner_snapshot.py')
    summaries=[];traces={}
    for c in load(source/'summary.json')['cases']:
        folder=source/c['name'];raw=read_rows(folder/'frames.jsonl');images=[cv2.imread(str(folder/r['scene_path']),0) for r in raw];records=[]
        if any(im is None or im.shape!=(192,640) for im in images):raise ValueError('Missing/wrong image')
        # Observation phase has no access to pose or motion labels.
        for i in range(100):
            if i<cfg['window_frames']:record=dict(frame=i,valid=False,yaw_delta_deg=None,yaw_rate_deg_s=None,method='warmup',reason='no_previous_window',tracks=0)
            else:record=dict(frame=i,**estimate(images[i-cfg['window_frames']],images[i],k,cfg))
            records.append(record)
            if i in [19,39,59,79,99]:print('OBSERVE',c['name'],i+1,flush=True)
        # Only now read ground truth poses to score the saved image observations.
        for i,r in enumerate(records):
            lo=max(0,i-cfg['window_frames']);delta=None if lo==i else truth_delta(raw[lo]['scene_pose'],raw[i]['scene_pose']);r['GT_yaw_delta_deg']=delta;r['GT_yaw_rate_deg_s']=None if delta is None else delta/((i-lo)*cfg['frame_ms']/1000)
        selected=records[20:];valid=[r for r in selected if r['valid']];errors=[r['yaw_rate_deg_s']-r['GT_yaw_rate_deg_s'] for r in valid];delta_errors=[r['yaw_delta_deg']-r['GT_yaw_delta_deg'] for r in valid]
        signed=[r for r in valid if abs(r['GT_yaw_rate_deg_s'])>=.3];moving_rotation=bool(signed);sign=float(np.mean([r['yaw_rate_deg_s']*r['GT_yaw_rate_deg_s']>0 for r in signed])) if signed else None
        m=dict(frames=80,valid=len(valid),valid_fraction=len(valid)/80,rate_mae=float(np.mean(np.abs(errors))) if valid else None,rate_p95=float(np.percentile(np.abs(errors),95)) if valid else None,rate_bias=float(np.mean(errors)) if valid else None,delta_mae=float(np.mean(np.abs(delta_errors))) if valid else None,sign_correct=sign,mean_estimated_rate=float(np.mean([r['yaw_rate_deg_s'] for r in valid])) if valid else None,jackknife_span_rate_median=float(np.median([r['jackknife_span_deg']/.416 for r in valid if r.get('jackknife_span_deg') is not None])) if any(r.get('jackknife_span_deg') is not None for r in valid) else None,methods={method:sum(r['method']==method for r in selected) for method in ['near_static','rotation_only','essential','unavailable']})
        passed=len(valid)>=76 and m['rate_mae']<=.2 and m['rate_p95']<=.5 and (not moving_rotation or sign>=.95)
        summaries.append(dict(case=c['name'],passed=passed,**m));dump_json(out/(c['name']+'__observations.json'),records);traces[c['name']]=dict(pred=[r['yaw_rate_deg_s'] if r['valid'] else None for r in records],GT=[r['GT_yaw_rate_deg_s'] for r in records]);print('SCORED',c['name'],json.dumps(m),flush=True)
    assert file_sha256(ROOT/CONFIG)==config_sha and file_sha256(module)==module_sha
    dump_json(out/'per_condition.json',summaries);dump_json(out/'traces.json',traces)
    with (out/'per_condition.csv').open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,list(summaries[0]));w.writeheader();w.writerows(summaries)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(12,9),constrained_layout=True)
    for ax,s in zip(axes.flat,summaries):
        t=traces[s['case']];ax.plot(t['GT'],color='#b68d00',label='GT window average');ax.plot(t['pred'],color='#52869e',label='Image-only estimate');ax.axvspan(0,19,color='gray',alpha=.15);ax.set_title(s['case']+(' PASS' if s['passed'] else ' FAIL'));ax.set_xlabel('Available frame');ax.set_ylabel('Signed relative yaw / deg per s');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.suptitle('Causal4-frame relative yaw rate / original640x192 correspondences / GT only for scoring');fig.savefig(out/'yaw_rate_curves.png',dpi=160);plt.close(fig)
    lines=['# 图像相对偏航观测：首轮六组验证','',
      '估计量是当前与前4帧之间相机相对偏航角，以及0.416秒指定序列时间内平均角速度；正号向右、负号向左，不是地图090/180°绝对朝向，也不是逐帧独立瞬时量。原始640×192图像和内参为唯一几何输入，未使用位姿、深度、真值速度、偏航率或运动标签。','',
      '图像角点+双向LK对应，先检查近静止和旋转模型一致性，不能解释为旋转时使用包含平移的本质矩阵/旋转恢复。离组重算跨度只是敏感性指标，不是校准置信区间。原V1/MT/MSTd及联合原型均未改，不进行第三步航向约束。','',
      '| 条件 | 角速度MAE | P95 | 平均估计角速度 | 角增量MAE | 有效 | 通过 |','|---|---:|---:|---:|---:|---:|---|']
    fmt=lambda x:'无' if x is None else f'{x:.3f}'
    for s in summaries:lines.append(f'| {s["case"]} | {fmt(s["rate_mae"])}°/s | {fmt(s["rate_p95"])}°/s | {fmt(s["mean_estimated_rate"])}°/s | {fmt(s["delta_mae"])}° | {s["valid"]}/80 | {s["passed"]} |')
    lines+=['','预先固定检查线：每条件角速度MAE≤0.2°/s、P95≤0.5°/s、有效≥76/80；非零旋转符号正确率≥95%。静止/纯平移检查误估旋转，不把其真值0写入推理。无效观测不填0，误差仅对有效观测计算并始终同时报告覆盖率。','',
      '四帧窗口只用过去与当前，估计可用时刻为当前帧；增加了时间平均，不能当成无延迟单帧传感器。104ms是该AirSim采集指定时间，不是RPC墙钟间隔，未来真实序列必须使用自身时间戳。640×192旋转观察通路与原320×96神经输入分辨率不同，不能把收益说成同分辨率神经模型升级。','',
      '先看混合运动旋转是否通过，再决定是否将估计旋转及其敏感性输入联合模板；本轮不使用GT替代估计旋转来展示航向改善。若失败，应定位对应点质量、旋转/平移模型退化或模型选择误差，不在这六组上反复调参。','', '![相对角速度曲线](yaw_rate_curves.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');artifact['status']='completed';dump_json(out/'completion.json',dict(complete=True,rotation_observer_passed=all(s['passed'] for s in summaries),heading_integration_done=False));register_run(out,artifact);print('OUTPUT',out,flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        if ACTIVE_OUT is not None:
            a=load(ACTIVE_OUT/'artifact.json');a['status']='failed';dump_json(ACTIVE_OUT/'error.json',dict(type=type(e).__name__,message=str(e)));register_run(ACTIVE_OUT,a)
        raise

