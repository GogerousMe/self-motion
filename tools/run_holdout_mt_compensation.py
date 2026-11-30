"""Frozen estimated-yaw + observed pixel scale compensation, not a GT oracle."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from prototypes.rotation_constrained_mt_v02 import compensate,image_displacement,rotational_displacement,filtered_observation
from run_airsim_rotation_baseline import load,read_rows,score
from analyze_airsim_baseline import array
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from mstd.data import V1Spec
from mstd.v1 import ArrayOps
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig,heading_readout
from mstd.tensor_pipeline import TensorMSTd
RUN='experiments/validation/20261128_205641_354__airsim_road090_yaw_holdout_baseline_320x96_f000900__py_rate_cuda__r01'
OBSERVER='experiments/validation/20261129_140522__holdout_image_yaw4_v03__opencv_cpu__r01'
CONFIG='configs/prototypes/rotation_constrained_mt_v02.json'
ACTIVE_OUT=None

def mst_model(width,height,k,config):
    op=ArrayOps('numpy','cpu');spec=V1Spec(width,height,tuple(np.arange(8)*np.pi/4),**k);centers=[(k['cx_px']+k['fx_px']*np.tan(np.deg2rad(h)),k['cy_px']) for h in np.linspace(-20,20,9)]
    return TensorMSTd(op,spec,centers,DynamicsConfig(**config['mstd_dynamics']),ValidityConfig(**config['mstd_validity']),ReadoutConfig(**config['mstd_readout']))

def step(model,v,confidence,evidence,original_support,index,force_reject=False):
    state=model.step(dict(vectors=np.asarray(v.astype(float)*confidence[None],dtype='f4'),support_vectors=original_support,evidence=evidence),.104)
    candidate=heading_readout(state['activity'],model.centers,model.spec,state['winner_index'],True,model.readout_config)['alpha_x_deg'];state.update(frame=index,candidate_alpha_x_deg=candidate)
    if force_reject:state.update(bearing_valid=False,alpha_x_deg=None,alpha_y_deg=None,adapter_rejected_by='rotation_dominant')
    return state

def controls(adapter_config,base_config):
    rng=np.random.default_rng(71001);width,height=80,48;k=dict(fx_px=45.,fy_px=45.,cx_px=39.5,cy_px=23.5);yy,xx=np.indices((height,width));x=(xx-39.5)/45;y=(yy-23.5)/45;results=[]
    for seed in [71011,71012,71013]:
        random=np.random.default_rng(seed)
        for heading in [-7,0,7]:
            for rate in [-1,1]:
                depth=8+30*np.exp(.4*np.sin(xx/13)+.3*np.cos(yy/11)+random.normal(0,.1,(height,width)));translation=np.stack((45*(x-np.tan(np.deg2rad(heading))),45*y))*(8.33*.104/depth);rotation=rotational_displacement(width,height,k,rate,104);flow=translation+rotation
                angle=np.arctan2(flow[1],flow[0])+np.deg2rad(random.normal(0,3,(height,width)));v=np.stack((np.cos(angle),np.sin(angle))).astype('f4')*.3
                # Sensor-noise model supplies image observations, not labels to inference.
                observed_flow=flow*(1+random.normal(0,.05,(1,height,width)));obs=dict(valid=True,yaw_rate_deg_s=rate+float(random.normal(0,.05)),duration_s=.416,jackknife_span_deg=.03)
                corrected,diag=compensate(v,np.ones((height,width),'f4'),observed_flow,np.ones((height,width),bool),k,obs,adapter_config)
                models=[mst_model(width,height,k,base_config) for _ in range(2)]
                for frame in range(30):old=step(models[0],v,np.ones((height,width),'f4'),.3,v,frame);new=step(models[1],corrected,np.ones((height,width),'f4'),.3,v,frame,diag['rotation_dominant'])
                results.append(dict(seed=seed,heading=heading,rate=rate,baseline_error=abs(old['candidate_alpha_x_deg']-heading),compensated_error=abs(new['candidate_alpha_x_deg']-heading),valid=new['bearing_valid']))
    return dict(cases=len(results),candidate_mae=float(np.mean([r['compensated_error'] for r in results])),candidate_p95=float(np.percentile([r['compensated_error'] for r in results],95)),valid=sum(r['valid'] for r in results),baseline_mae=float(np.mean([r['baseline_error'] for r in results]))),results

def main():
    global ACTIVE_OUT
    cv2.setNumThreads(1);cfg=load(ROOT/CONFIG);hash_config=file_sha256(ROOT/CONFIG);module=ROOT/'tools/prototypes/rotation_constrained_mt_v02.py';hash_module=file_sha256(module);run=ROOT/RUN;observer=ROOT/OBSERVER;plan=load(run/'plan.json');bundle=ROOT/plan['bundle'];k=plan['intrinsics'];obsplan=load(observer/'plan.json')
    assert load(observer/'completion.json')['complete'];assert file_sha256(ROOT/'configs/prototypes/image_relative_yaw_v03.json')==obsplan['config_sha256'];assert file_sha256(ROOT/'tools/prototypes/image_relative_yaw_v03.py')==obsplan['module_sha256'];assert all(file_sha256(ROOT/f)==h for f,h in {**plan['source_hashes'],**plan['frozen_weights']}.items());assert file_sha256(bundle/'manifest.json')==plan['manifest_sha256']
    contract=load(bundle/'manifest.json')['frozen_contract']
    for group in ['neural_files','neural_source_sha256','observer_adapter_sha256']:
        assert all(file_sha256(ROOT/f)==h for f,h in contract[group].items()),group
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'experiments/validation'/(stamp+'__holdout_estimated_rotation_mt_scale_v02__numpy_cpu__r01');out.mkdir(parents=True,exist_ok=False);ACTIVE_OUT=out
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[run.name,observer.name],stimulus_ids=[c['stimulus_id'] for c in plan['cases']],input_paths=[RUN,OBSERVER,CONFIG],input_sha256=file_sha256(run/'plan.json'),notes='Independent estimated-yaw plus extra image pixel-displacement magnitude adapter; no GT/depth/pose inference; frozen MT magnitude/support/confidence/MSTd; image-reference ablation.')
    dump_json(out/'artifact.json',artifact);dump_json(out/'completion.json',dict(complete=False));dump_json(out/'plan.json',dict(config=cfg,config_sha256=hash_config,module_sha256=hash_module,GT_inference=False,extra_observables=['estimated4frame relative yaw','observable sensitivity','image pixel displacement magnitude','forward/backward flow consistency'],timing='At MT outputp center=c=p-4, observer uses availableq=p-2 window[p-6,p-2] centeredc; image scale uses c->c+1, all available byp. Forward one-frame flow approximates instantaneous center flow.'))
    shutil.copy2(module,out/'adapter_snapshot.py');shutil.copy2(__file__,out/'runner_snapshot.py');baseconfig=load(ROOT/plan['profile']);controlled,control_rows=controls(cfg,baseconfig);dump_json(out/'controlled_summary.json',controlled);dump_json(out/'controlled_cases.json',control_rows);print('CONTROLS',json.dumps(controlled),flush=True)
    summaries=[];traces={};replay=[]
    for c in plan['cases']:
        name=c['name'];folder=run/name;basecfg=load(folder/'model_config.json');v=array(folder,'mt_vectors');prob=array(folder,'heading_weighting_confidence');old=read_rows(folder/'estimates.jsonl');obsrows=[{key:r[key] for key in ['frame','valid','yaw_rate_deg_s','duration_s','jackknife_span_deg','method'] if key in r} for r in load(observer/(name+'__observations.json'))];truth=read_rows(bundle/c['truth']);images=np.memmap(bundle/c['dat'],dtype='u1',offset=25,mode='r',shape=(100,96,320));models={variant:mst_model(320,96,k,basecfg) for variant in ['baseline','mt_compensated','image_reference']};records={variant:[] for variant in models};diagnostics=[];cache={}
        assert file_sha256(bundle/c['dat'])==c['sha256'] and file_sha256(bundle/c['truth'])==c['truth_sha256']
        for i in range(100):
            center=max(0,i-4);q=i-2
            if center not in cache:cache[center]=image_displacement(np.array(images[center]),np.array(images[min(center+1,99)]),cfg)
            flow,mask=cache[center];rawobs=obsrows[q] if q>=0 else None
            # Whitelist estimated quantities; saved scoring GT never enters adapter.
            observation=filtered_observation(obsrows,q,cfg)
            diag_frame=dict(frame=i,center_frame=center,observer_frame=q,rotation_history_observation=observation,source_observer_valid=observation is not None and observation['valid'])
            for variant,model in models.items():
                if variant=='baseline':current=np.array(v[i]);diag=dict(applied=False,reason='baseline',rotation_dominant=False)
                else:current,diag=compensate(v[i],prob[i],flow,mask,k,observation,cfg,reference_direction=variant=='image_reference')
                records[variant].append(step(model,current,prob[i],old[i]['mt_evidence'],v[i],i,diag['rotation_dominant']));diag_frame[variant]=diag
            diagnostics.append(diag_frame)
        maxerr=max(abs(r['candidate_alpha_x_deg']-s['candidate_alpha_x_deg']) for r,s in zip(records['baseline'],old));samevalid=all(r['bearing_valid']==s['bearing_valid'] for r,s in zip(records['baseline'],old));assert maxerr<.001 and samevalid;replay.append(dict(case=name,max_candidate_difference=maxerr,validity_same=samevalid))
        for variant,rr in records.items():
            metrics=score(rr,truth,c['phase']);moving=metrics['translation_heading_defined'];passed=(metrics['center_candidate_mae_deg']<=2 and metrics['center_candidate_p95_deg']<=5 and metrics['valid_frames']>=76) if moving else metrics['false_publications_stable']==0
            summaries.append(dict(case=name,variant=variant,passed=passed,metrics=metrics));dump_json(out/(name+'__'+variant+'.json'),rr);traces[name+'__'+variant]=dict(candidate=[r['candidate_alpha_x_deg'] for r in rr],valid=[r['bearing_valid'] for r in rr],GT_center=[truth[max(0,i-4)]['expected_heading_deg'] for i in range(100)])
        dump_json(out/(name+'__diagnostics.json'),diagnostics);print('CASE',name,[(r['variant'],r['metrics']['center_candidate_mae_deg'],r['metrics']['valid_frames']) for r in summaries if r['case']==name],flush=True);v._mmap.close();prob._mmap.close();images._mmap.close()
    assert file_sha256(ROOT/CONFIG)==hash_config and file_sha256(module)==hash_module
    dump_json(out/'per_condition.json',summaries);dump_json(out/'traces.json',traces);dump_json(out/'replay_verification.json',replay)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(15,11),constrained_layout=True)
    for ax,c in zip(axes.flat,plan['cases']):
        name=c['name']
        for variant,color in [('baseline','#ba6158'),('mt_compensated','#4b8d77'),('image_reference','#698bb4')]:ax.plot(traces[name+'__'+variant]['candidate'],label=variant,color=color)
        ax.plot(traces[name+'__baseline']['GT_center'],color='#b38c00',label='GT center');ax.axvspan(0,19,color='gray',alpha=.15);ax.set_title(name);ax.set_xlabel('response frame');ax.set_ylabel('heading / deg');ax.set_ylim(-22,22);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.suptitle('Estimated rotation + EXTRA observed pixel-scale adapter / candidates even if rejected\nMT magnitude remains native, no GT at inference; normal model entry untouched');fig.savefig(out/'heading_curves.png',dpi=160);plt.close(fig)
    lines=['# 估计旋转＋图像像素尺度：MT方向补偿离线对照','',
      'v03图像旋转观察器、原V1/MT和MSTd全部冻结。单位关系：由估计角速度与内参得到旋转像素位移；额外从图像运动估计像素位移模长，乘MT单位方向，再减旋转位移。补偿后的方向重新乘原MT模长，可靠性、支持与MSTd参数保留。没有把无量纲MT模长当像素速度。','',
      '这比“只把旋转符号放入旧联合模板”多了明确的图像运动尺度观测，不是方向型MT单独完成分离。图像像素尺度采用320×96原DAT的相邻帧Farneback及前后向一致性，无GT深度/位姿/旋转率；v03旋转仍来自640×192对应。原始MT通道和正规入口未改。','',
      f'受控18场景：估计旋转误差模型0.05°/s、图像位移模长5%噪声、方向3°噪声，未见种子71011/71012/71013。基线MAE={controlled["baseline_mae"]:.3f}°，补偿MAE={controlled["candidate_mae"]:.3f}°，P95={controlled["candidate_p95"]:.3f}°，有效{controlled["valid"]}/18。控制输入模拟观测噪声，不能当实际图像性能。','',
      '| 条件 | 分支 | 中心全部候选MAE | 中心P95 | 正式有效/80 | 静止/纯旋转误发布 |','|---|---|---:|---:|---:|---:|']
    fmt=lambda z:'无定义' if z is None else f'{z:.3f}°'
    for s in summaries:
        m=s['metrics'];lines.append(f'| {s["case"]} | {s["variant"]} | {fmt(m["center_candidate_mae_deg"])} | {fmt(m.get("center_candidate_p95_deg"))} | {m["valid_frames"]}/80 | {m.get("false_publications_stable","无定义")} |')
    lines+=['','baseline：原MT方向重放；mt_compensated：估计旋转＋观测图像位移模长＋实际MT方向；image_reference：在相同补偿激活条件下，用完整图像流方向作参考分支，仍复用原MT支持/模长/可靠性，不是MT分支成果。','',
      '旋转采用明确因果5端点中位数，至少3个有效观测、最多跨2帧缺测，既不填真值也不默认零；阶跃测试额外滞后2帧约0.208秒。旋转模型一致时保护平移发布。历史不足的缺失旋转、不可分辨的小旋转、像素尺度可靠权重不足时显式回退原MT方向，不填零旋转或真值。依据图像残余位移比例判断旋转主导时，保留原方向并额外拒绝发布平移航向；不是按GT运动标签设置。帧级应用/回退原因全部保存。所有候选包括回退/拒绝帧均评分。','',
      '时间对齐：输出p的MT中心c=p−4，选择已可用观察器q=p−2，其四帧窗口[p−6,p−2]中心正好c；图像尺度用c→c+1，早于输出p可用。它是有限相邻位移对中心瞬时运动的近似，非消除了系统延迟。当前时刻误差同时保存。','',
      '验收仍要求两混合MAE≤2°、P95≤5°、有效≥76/80，纯平移保持，静止/纯旋转无误报。此处已有六组是回归，不能作为全新真实留出。若不通过，不降低门槛、不用oracle替代，先看图像参考是否通过，以区分MT方向／尺度适配与图像观测问题。若通过也只是离线候选，尚未接入正常模型入口。','', '![六组航向对照](heading_curves.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');artifact['status']='completed';dump_json(out/'completion.json',dict(complete=True,mt_branch_nine_passed=all(s['passed'] for s in summaries if s['variant']=='mt_compensated'),image_reference_nine_passed=all(s['passed'] for s in summaries if s['variant']=='image_reference'),normal_entry_integrated=False));register_run(out,artifact);print('OUTPUT',out,flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        if ACTIVE_OUT is not None:
            a=load(ACTIVE_OUT/'artifact.json');a['status']='failed';dump_json(ACTIVE_OUT/'error.json',dict(type=type(e).__name__,message=str(e)));register_run(ACTIVE_OUT,a)
        raise

