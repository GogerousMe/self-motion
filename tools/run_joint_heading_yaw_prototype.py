"""Frozen joint-template controls first, then exploratory six-case MT replay."""
import sys,csv,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from prototypes.joint_heading_yaw import JointHeadingYaw,depth_profiles
from run_airsim_rotation_baseline import load,read_rows,score
from analyze_airsim_baseline import array
from run_mt_spatial_controls import register_run
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
RUN='experiments/validation/20261127_220344_459__airsim_road090_yaw1_baseline_320x96_f000600__py_rate_cuda__r01'
CONFIG='configs/prototypes/joint_heading_yaw_v02.json'
ACTIVE_OUT=None

def synthetic(width,height,k,heading,ratio,profile,seed,noise=0):
    rng=np.random.default_rng(seed);yy,xx=np.indices((height,width));x=(xx-k['cx_px'])/k['fx_px'];y=(yy-k['cy_px'])/k['fy_px'];xn=xx/(width-1);yn=yy/(height-1)
    if profile=='static':return np.zeros((2,height,width),'f4')
    if profile=='pure_rotation':rho=np.ones((height,width))
    elif profile=='random_smooth':
        coarse=rng.normal(size=(5,5)).astype('f4');smooth=cv2.resize(coarse,(width,height),interpolation=cv2.INTER_CUBIC);rho=np.exp(.6*np.sin(2*np.pi*xn)+.4*np.cos(3*np.pi*yn)+.3*smooth)
    elif profile=='two_depth_layers':
        rho=.3+1.3*(yn>.45);rho+=2*((xn>.2)&(xn<.48)&(yn>.15)&(yn<.75));rho+=.3*np.sin(3*xn)
    else:rho=depth_profiles([profile],x.ravel(),y.ravel())[0].reshape(height,width)
    rho/=rho.mean();r=np.stack((k['fx_px']*(x-np.tan(np.deg2rad(heading))),k['fy_px']*y));g=np.stack((-k['fx_px']*(1+x*x),-k['fy_px']*x*y))
    f=g*np.sign(ratio) if profile=='pure_rotation' else rho*r+ratio*g
    angle=np.arctan2(f[1],f[0])+np.deg2rad(rng.normal(0,noise,(height,width)));amplitude=np.full((height,width),.3);amplitude[rng.random((height,width))<.05]=0
    return (np.stack((np.cos(angle),np.sin(angle)))*amplitude).astype('f4')

def controlled(cfg):
    width=80;height=80;k=dict(fx_px=45.,fy_px=45.,cx_px=39.5,cy_px=39.5);model=JointHeadingYaw(width,height,k,cfg);records=[]
    for group,profiles,seeds,noise in [('matched', ['uniform','ground','sides'],[21001],0),('holdout',['random_smooth','two_depth_layers'],[13001,13002,13003],3)]:
        for profile in profiles:
            for seed in seeds:
                for heading in [-13,-7,0,7,13]:
                    for ratio in [-.08,-.04,0,.04,.08]:
                        # Truth constructs the field and scores the output; infer sees only vectors.
                        result=model.infer(synthetic(width,height,k,heading,ratio,profile,seed,noise));error=abs(result['candidate_alpha_x_deg']-heading)
                        records.append(dict(group=group,profile=profile,seed=seed,heading=heading,ratio=ratio,error=error,**result))
    special=[]
    for profile,ratio in [('static',0),('pure_rotation',-.04),('pure_rotation',.04)]:special.append(dict(profile=profile,ratio=ratio,**model.infer(synthetic(width,height,k,0,ratio,profile,31001))))
    summary={}
    for group in ['matched','holdout']:
        rows=[r for r in records if r['group']==group];summary[group]=dict(cases=len(rows),candidate_mae=float(np.mean([r['error'] for r in rows])),candidate_p95=float(np.percentile([r['error'] for r in rows],95)),valid=sum(r['bearing_valid'] for r in rows),frames=len(rows),maximum=max(r['error'] for r in rows))
    passed=all(s['candidate_mae']<=2 and s['candidate_p95']<=5 and s['valid']/s['frames']>=.95 for s in summary.values()) and not any(s['bearing_valid'] for s in special)
    return dict(passed=passed,groups=summary,special=special),records

def main():
    global ACTIVE_OUT
    cfg=load(ROOT/CONFIG);frozen_config=file_sha256(ROOT/CONFIG);frozen_module=file_sha256(ROOT/'tools/prototypes/joint_heading_yaw.py');run=ROOT/RUN;plan=load(run/'plan.json');bundle=ROOT/plan['bundle']
    assert load(run/'completion.json')['complete'] and all(file_sha256(ROOT/f)==h for f,h in {**plan['source_hashes'],**plan['frozen_weights']}.items())
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__joint_heading_yaw_offline_v02__numpy_cpu__r01');out.mkdir(parents=True,exist_ok=False)
    ACTIVE_OUT=out
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[run.name],stimulus_ids=[],input_paths=[RUN,CONFIG],input_sha256=file_sha256(run/'plan.json'),notes='Independent frozen direction-only joint heading/yaw template prototype; fixed relative inverse-depth priors, no GT inference; controlled before exploratory six-case MT replay.')
    dump_json(out/'artifact.json',artifact);dump_json(out/'completion.json',dict(complete=False));shutil.copy2(ROOT/CONFIG,out/'prototype_config.json');shutil.copy2(ROOT/'tools/prototypes/joint_heading_yaw.py',out/'prototype_snapshot.py');shutil.copy2(__file__,out/'runner_snapshot.py')
    controls,details=controlled(cfg);dump_json(out/'controlled_summary.json',controls);dump_json(out/'controlled_cases.json',details);print('CONTROLLED',json.dumps(controls),flush=True)
    # Freeze happened before real data access. Failed controls do not authorize integration;
    # replay remains explicitly exploratory and cannot rescue a failed mechanism claim.
    model=JointHeadingYaw(320,96,plan['intrinsics'],cfg);summaries=[];traces={};candidates=[]
    for c in plan['cases']:
        name=c['name'];folder=run/name;v=array(folder,'mt_vectors');confidence=array(folder,'heading_weighting_confidence');truth=read_rows(bundle/c['truth']);old=read_rows(folder/'estimates.jsonl');rr=[]
        for i in range(100):
            result=model.infer(v[i],confidence[i]);result['frame']=i;rr.append(result)
        metrics=score(rr,truth,c['phase']);oldmetrics=score(old,truth,c['phase']);moving=metrics['translation_heading_defined']
        passed=(metrics['center_candidate_mae_deg']<=2 and metrics['center_candidate_p95_deg']<=5 and metrics['valid_frames']>=76) if moving else metrics['false_publications_stable']==0
        record=dict(case=name,phase=c['phase'],prototype=metrics,baseline=oldmetrics,passed=passed,mode_counts={mode:sum(r['motion_mode']==mode for r in rr[20:]) for mode in ['translation','rotation','mixed','insufficient']},mean_near_peak_span=float(np.mean([r.get('heading_near_peak_span_deg',40) for r in rr[20:]])))
        summaries.append(record);dump_json(out/(name+'__estimates.json'),rr);traces[name]=dict(GT_center=[truth[max(0,i-4)]['expected_heading_deg'] for i in range(100)],baseline=[r['candidate_alpha_x_deg'] for r in old],prototype=[r['candidate_alpha_x_deg'] for r in rr],valid=[r['bearing_valid'] for r in rr]);print('REAL',name,json.dumps(record),flush=True)
        v._mmap.close();confidence._mmap.close()
    assert file_sha256(ROOT/CONFIG)==frozen_config and file_sha256(ROOT/'tools/prototypes/joint_heading_yaw.py')==frozen_module
    dump_json(out/'per_condition.json',summaries);dump_json(out/'traces.json',traces);dump_json(out/'freeze_verification.json',dict(config_sha256=frozen_config,prototype_sha256=frozen_module,frozen_before_real=True,production_sources_weights_unchanged=True,GT_inference=False,depth_inference=False,pose_or_yaw_rate_inference=False,no_absolute_yaw_rate=True))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(12,9),constrained_layout=True)
    for ax,s in zip(axes.flat,summaries):
        t=traces[s['case']];ax.plot(t['baseline'],color='#b6615b',label='Frozen baseline candidate');ax.plot(t['prototype'],color='#4c92a5',label='Joint prototype candidate');ax.plot(t['GT_center'],color='#b68b00',label='GT center');ax.axvspan(0,19,color='gray',alpha=.15);ax.set_title(s['case']);ax.set_ylabel('heading / deg');ax.set_xlabel('response frame');ax.set_ylim(-22,22);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.suptitle('Direction-only joint template prototype: candidates shown even if rejected\nFixed nuisance depth priors; no GT/pose/depth at inference');fig.savefig(out/'heading_curves.png',dpi=160);plt.close(fig)
    lines=['# 平移—偏航联合模板离线原型v01','',
      '冻结原纯平移模型，不修改V1/MT、权重、原MSTd或门控。本独立连续数字原型读取已有MT矢量、可观测可靠性与内参，固定采样8像素网格。联合匹配17航向×81无量纲旋转比例×7个相对逆深度形状先验，并比较纯平移/纯旋转候选。没有绝对速度/偏航率输出，没有GT、相机位姿、深度或运动种类输入。','',
      '模板中的逆深度形状是明确的固定假设，不是实际估计深度；其可辨识性和跨场景能力需由独立控制检验，不能叫已实现全场景平移旋转分离。配置与实现哈希在受控测试前冻结，实际六组不用于调参。','',
      '## 受控检验先于实际MT','',
      '| 组别 | 全候选MAE | P95 | 有效 |','|---|---:|---:|---:|']
    for name,s in controls['groups'].items():lines.append(f'| {name} | {s["candidate_mae"]:.3f}° | {s["candidate_p95"]:.3f}° | {s["valid"]}/{s["frames"]} |')
    lines+=['',f'控制检查整体通过：{controls["passed"]}。matched使用已有形状，holdout使用未列入模板的随机平滑/双层深度、种子13001/13002/13003及3°方向噪声。纯旋转及静止另计误发布，详见controlled_summary.json。若此处未通过，实际MT只作为探索性失败定位，不得凭少数实际改善宣布原型验收或接入正式入口。','',
      '## 实际六组MT（只重放，不重跑V1）','',
      '| 条件 | 原→联合候选MAE | 联合P95 | 联合正式有效 | 原→联合误发布（稳定80帧） |','|---|---:|---:|---:|---|']
    for s in summaries:
        a,b=s['baseline'],s['prototype']
        if b['translation_heading_defined']:lines.append(f'| {s["case"]} | {a["center_candidate_mae_deg"]:.3f}° → {b["center_candidate_mae_deg"]:.3f}° | {b["center_candidate_p95_deg"]:.3f}° | {b["valid_frames"]}/80 | 无定义 |')
        else:lines.append(f'| {s["case"]} | 航向无定义 | 无定义 | {b["valid_frames"]}/80 | {a["false_publications_stable"]} → {b["false_publications_stable"]} |')
    lines+=['','固定前20帧预热，主评分p−4，当前p时刻误差和有效帧MAE另见per_condition.json。所有候选含拒绝帧均评分，模式来自输入匹配，GT仅离线评分。正式是否可用必须同时满足混合改善、纯旋转无误报和纯平移保持，不能只取一个改善条件。','',
      '## 能力限制与后续出口','',
      '方向场缺少像素速度和深度；未知逐点逆深度与旋转存在混淆。当前有限形状先验可使受限问题可解，但不能据此宣称一般可辨识。近峰航向跨度和所选先验保存在逐帧记录，失败先分解为先验不适配、近似同分歧义、方向噪声或运动分类问题，不能直接用真值深度/旋转率替换来算部署精度。','如果holdout或任一六组不通过，保留为研究原型，不替换正式模型，不在同一验收集上继续调参。下一版本必须先以独立开发集明确新增约束/可观测输入，再换独立验收条件。','', '![六组候选航向](heading_curves.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');artifact['status']='completed';dump_json(out/'completion.json',dict(complete=True,controlled_passed=controls['passed'],real_six_passed=all(r['passed'] for r in summaries),production_integrated=False));register_run(out,artifact);print('OUTPUT',out,flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        if ACTIVE_OUT is not None:
            artifact=load(ACTIVE_OUT/'artifact.json');artifact['status']='failed';dump_json(ACTIVE_OUT/'error.json',dict(type=type(e).__name__,message=str(e)));dump_json(ACTIVE_OUT/'completion.json',dict(complete=False,production_integrated=False));register_run(ACTIVE_OUT,artifact)
        raise
