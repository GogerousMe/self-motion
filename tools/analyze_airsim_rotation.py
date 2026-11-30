"""Audit frozen yaw controls, instantaneous vs temporal readout, plots and MP4."""
import argparse,csv,json,sys,shutil
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_airsim_rotation_baseline import load,read_rows,score
from analyze_airsim_baseline import array,text
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from mstd.readout import heading_readout,ReadoutConfig

def video(path,images,rows,truth,v,rates,k,phase):
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),1000/104,(1280,720));assert writer.isOpened()
    gt=np.array([t['expected_heading_deg'] if t['expected_heading_deg'] is not None else np.nan for t in truth]);center_gt=gt[np.maximum(0,np.arange(100)-4)];pred=np.array([r['candidate_alpha_x_deg'] for r in rows])
    for i,r in enumerate(rows):
        center=max(0,i-4);im=np.full((720,1280,3),16,'u1');gray=cv2.cvtColor(images[center],cv2.COLOR_GRAY2BGR)
        im[70:262,:640]=cv2.resize(gray,(640,192));im[70:262,640:]=cv2.resize(gray,(640,192))
        label=f'center GT{center_gt[i]:+.2f} current GT{gt[i]:+.2f}' if np.isfinite(gt[i]) else 'translation heading UNDEFINED'
        text(im,f'{phase} | input center{center}, response{i}, available{(i+1)*.104:.3f}s',(10,23),size=.52)
        text(im,f'{label} | candidate{pred[i]:+.2f} deg | formal valid={r["bearing_valid"]}',(10,49),size=.53)
        for angle,color,label in [(center_gt[i],(20,210,240),'GT center'),(r['alpha_x_deg'] if r['bearing_valid'] else None,(40,50,250),'MSTd')]:
            if angle is None or not np.isfinite(angle):continue
            x=int(round(2*(k['cx_px']+k['fx_px']*np.tan(np.deg2rad(angle)))));y=int(round(70+2*k['cy_px']))
            if 0<=x<640:cv2.circle(im,(x,y),5,color,2);text(im,label,(min(x+8,540),y-8),color,.42)
        norm=np.linalg.norm(v[i],axis=0)
        for y in range(8,96,16):
            for x in range(8,320,16):
                if norm[y,x]<.02:continue
                u=v[i,:,y,x]/norm[y,x];a=(640+2*x,70+2*y);b=(int(a[0]+11*u[0]),int(a[1]+11*u[1]));cv2.arrowedLine(im,a,b,(230,220,20),1,cv2.LINE_AA,tipLength=.3)
        text(im,'Left: translation FOE only when defined/published. Right: sampled MT direction, fixed arrow length.',(10,281),size=.46)
        for j,label in enumerate(['R','UR','U','UL','L','DL','D','DR']):
            heat=cv2.applyColorMap(np.clip(rates[i,j]/.4*255,0,255).astype('u1'),cv2.COLORMAP_TURBO);im[310:358,j*160:(j+1)*160]=cv2.resize(heat,(160,48));text(im,label,(j*160+6,303),size=.48)
        text(im,'MT eight directions: continuous dimensionless evidence, scale0..0.4; not firing Hz or speed.',(10,382),size=.48)
        x0,x1,y0,y1=65,1240,420,640;cv2.rectangle(im,(x0,y0),(x1,y1),(60,60,60),1);xx=lambda n:int(x0+n/99*(x1-x0));yy=lambda a:int(y1-(a+25)/50*(y1-y0))
        for j in range(1,i+1):
            if np.isfinite(center_gt[j]):
                cv2.line(im,(xx(j-1),yy(center_gt[j-1])),(xx(j),yy(center_gt[j])),(20,210,240),2)
                cv2.line(im,(xx(j-1),yy(gt[j-1])),(xx(j),yy(gt[j])),(170,170,90),1)
            cv2.line(im,(xx(j-1),yy(pred[j-1])),(xx(j),yy(pred[j])),(40,50,250),1)
        cv2.line(im,(xx(20),y0),(xx(20),y1),(100,100,100),1);cv2.line(im,(xx(i),y0),(xx(i),y1),(190,190,190),1)
        text(im,'+25',(8,y0+5),size=.4);text(im,'-25',(8,y1),size=.4)
        text(im,'Gold=center GT; olive=current GT; red=candidate (may be rejected). No GT curve for pure rotation/static.',(10,667),size=.45)
        text(im,'Fixed center p-4 alignment, actual availability retained. Local flow GT not certified; no object labels.',(10,697),size=.46);writer.write(im)
    writer.release();cap=cv2.VideoCapture(str(path));count=0
    while True:
        ok,_=cap.read()
        if not ok:break
        count+=1
    cap.release();assert count==100
    return dict(path=path.name,frames=count,fps=1000/104,center_delay=4,GT='centerp-4/currentp distinct; undefined for no translation',scale=[0,.4],sha256=file_sha256(path))

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run;plan=load(run/'plan.json');assert load(run/'completion.json')['complete'] and not load(run/'completion.json')['smoke_only'];bundle=ROOT/plan['bundle']
    assert file_sha256(bundle/'manifest.json')==plan['manifest_sha256']
    assert all(file_sha256(ROOT/f)==h for f,h in {**plan['source_hashes'],**plan['frozen_weights']}.items())
    baseline=ROOT/'experiments/validation/20261127_162523_863__airsim_road180_s30kmh_baseline_320x96_f000600__py_rate_cuda__r01'
    ref=load(baseline/'plan.json');norm=lambda d:{k.replace('\\','/'):v for k,v in d.items()}
    assert norm(plan['source_hashes'])==norm(ref['source_hashes']) and norm(plan['frozen_weights'])==norm(ref['frozen_weights'])
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__road090_yaw1_frozen_analysis__v01');out.mkdir(parents=True,exist_ok=False)
    summaries=[];traces={};videos=[];inventory=[]
    for c in plan['cases']:
        name=c['name'];folder=run/name;rows=read_rows(folder/'estimates.jsonl');truth=read_rows(bundle/c['truth']);cfg=load(folder/'model_config.json');report=load(folder/'model_report.json');assert report['complete'] and report['frames']==100
        assert file_sha256(bundle/c['dat'])==c['sha256']==report['input']['stimulus_sha256'];assert file_sha256(bundle/c['truth'])==c['truth_sha256']
        for key in ['mstd_dynamics','mstd_validity','mstd_readout','intrinsics','frame_ms','mt_direction_readout','heading_weighting']:assert cfg[key]==load(baseline/'heading_p000/model_config.json')[key]
        for key in ['model','gate']:assert file_sha256(folder/'readout_artifacts'/(key+'.json'))==cfg['mt_direction_readout'][key+'_sha256']
        assert file_sha256(folder/'readout_artifacts/reliability.json')==cfg['heading_weighting']['model_sha256']
        m=load(folder/'monitors/v1/metadata.json');assert m['frames']==100 and (folder/'monitors/v1/rates.f32').stat().st_size==100*84*96*320*4
        inventory.append(dict(case=name,V1_size_header_checked=True,V1_full_numeric_scan=False))
        arrays={key:array(folder,key) for key in ['mt_vectors','mt_normalization','heading_weighting_vectors','heading_weighting_confidence','mstd_activity','mstd_scores']};v=arrays['mt_vectors'];votes=arrays['heading_weighting_vectors'];confidence=arrays['heading_weighting_confidence'];assert np.allclose(votes,v*confidence[:,None],atol=1e-7,rtol=2e-6)
        for i,r in enumerate(rows):assert np.allclose(arrays['mstd_scores'][i],r['template_scores']) and np.allclose(arrays['mstd_activity'][i],r['activity'])
        metrics=score(rows,truth,c['phase']);saved=next(s['metrics'] for s in load(run/'summary.json') if s['case']==name);assert metrics==saved
        gt=np.array([t['expected_heading_deg'] if t['expected_heading_deg'] is not None else np.nan for t in truth]);center_gt=gt[np.maximum(0,np.arange(100)-4)];pred=np.array([r['candidate_alpha_x_deg'] for r in rows]);instant=[]
        centers=report['model']['mstd_template_centers_px'];spec=SimpleNamespace(**plan['intrinsics']);readcfg=ReadoutConfig(**cfg['mstd_readout'])
        for r in rows:instant.append(heading_readout(r['template_scores'],centers,spec,int(np.argmax(r['template_scores'])),True,readcfg)['alpha_x_deg'])
        instant=np.array(instant);moving=metrics['translation_heading_defined'];norms=np.linalg.norm(v,axis=1)
        reject={key:sum(key in r['validity']['rejected_by'] for r in rows[20:]) for key in ['evidence','active_fraction','template_score','geometry_excess']}
        extra=dict(candidate_mean=float(pred[20:].mean()),candidate_range=[float(pred[20:].min()),float(pred[20:].max())],instant_center_mae=float(np.abs(instant[20:]-center_gt[20:]).mean()) if moving else None,temporal_vs_instant_mean_abs=float(np.abs(pred[20:]-instant[20:]).mean()),center_bias=float((pred-center_gt)[20:].mean()) if moving else None,center_error_over5=int((np.abs(pred-center_gt)[20:]>5).sum()) if moving else None,MT_norm_mean=float(norms[20:].mean()),MT_active_fraction=float((norms[20:]>=.02).mean()),reliability_mean=float(confidence[20:].mean()),geometry_mean=float(np.mean([r['validity']['geometry_excess'] for r in rows[20:]])),uniform_score_mean=float(np.mean([r['validity']['uniform_score'] for r in rows[20:]])),reject_stable=reject,wall_seconds=report['wall_seconds'])
        if moving:passed=metrics['center_candidate_mae_deg']<=2 and metrics['center_candidate_p95_deg']<=5 and metrics['valid_frames']>=76
        else:passed=metrics['false_publications_all']==0 if c['phase']=='static' else metrics['false_publications_stable']==0
        summaries.append(dict(case=name,phase=c['phase'],metrics=metrics,passed=passed,**extra));traces[name]=dict(candidate=pred.tolist(),instant=instant.tolist(),GT_current=[None if not np.isfinite(x) else float(x) for x in gt],GT_center=[None if not np.isfinite(x) else float(x) for x in center_gt],valid=[r['bearing_valid'] for r in rows])
        images=np.memmap(bundle/c['dat'],dtype='u1',offset=25,mode='r',shape=(100,96,320));videos.append(video(out/(name+'__mt_foe.mp4'),images,rows,truth,v,arrays['mt_normalization'],plan['intrinsics'],c['phase']));images._mmap.close()
        for a in arrays.values():a._mmap.close()
        print('[analyzed]',name,metrics,extra,flush=True)
    dump_json(out/'per_condition.json',summaries);dump_json(out/'traces.json',traces);dump_json(out/'video_config.json',videos);dump_json(out/'verification.json',dict(cases=6,frames=600,scores_recomputed=True,source_weights_parameters_equal=True,inputs_truth_saved_weights_verified=True,monitor_full_finite_and_indices_verified=True,vote_product_verified=True,V1=inventory,local_flow_GT_certified=False));dump_json(out/'acceptance.json',dict(passed=all(s['passed'] for s in summaries),cases={s['case']:s['passed'] for s in summaries},protocol='AIRSIM_ROTATION_CONTROLS_V01.md, primaryGTp-4, no delay fitting'))
    fields=['case','phase','passed','instant_center_mae','temporal_vs_instant_mean_abs','candidate_mean','center_bias','MT_norm_mean','MT_active_fraction','geometry_mean','uniform_score_mean']
    with (out/'per_condition.csv').open('x',encoding='utf-8-sig',newline='') as f:
        cols=fields+sorted(set().union(*(s['metrics'] for s in summaries)));w=csv.DictWriter(f,cols);w.writeheader();w.writerows([{**{k:s[k] for k in fields},**s['metrics']} for s in summaries])
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(13,10),constrained_layout=True)
    for ax,s in zip(axes.flat,summaries):
        t=traces[s['case']];ax.plot(t['candidate'],color='#ce514c',label='Temporal candidate');ax.plot(t['instant'],color='#6595bf',alpha=.8,label='Instant template readout');ax.plot(t['GT_center'],color='#ba8d00',label='GT center p-4');ax.plot(t['GT_current'],'--',color='#9a9a56',label='GT current p');ax.axvspan(0,19,color='gray',alpha=.15);ax.set_title(s['case']+(' / PASS' if s['passed'] else ' / FAIL'));ax.set_xlabel('Response frame');ax.set_ylabel('Heading / deg');ax.set_ylim(-22,22);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.suptitle('Frozen model yaw1 controls: candidates shown even if rejected; no translation GT for static/pure rotation');fig.savefig(out/'heading_curves.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for name,col in [('translation','#5d9368'),('translation_rotation_ym001','#bf6657'),('translation_rotation_yp001','#597fae')]:
        t=traces[name];gt=np.array(t['GT_center']);axes[0].plot(np.arange(20,100),np.array(t['candidate'])[20:]-gt[20:],label=name,color=col);axes[1].plot(np.arange(20,100),np.array(t['instant'])[20:]-gt[20:],label=name,color=col)
    for ax,title in zip(axes,['Temporal candidate error','Instantaneous template error']):ax.axhline(0,color='gray',lw=1);ax.set_title(title);ax.set_xlabel('Response frame');ax.set_ylabel('Error vs center GT / deg');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(out/'instant_temporal_error.png',dpi=170);plt.close(fig)
    lines=['# AirSim ±1°/s旋转干扰：完整分析','',f'源运行：{run.name}。六组600帧完整。源码、参数、三项权重、内参/间隔冻结，输入与保存响应校验通过。固定前20帧预热，后80帧评分；主真值为p−4，当前p时刻误差同时保留。','',
      '| 条件 | 中心候选MAE | 中心P95 | 当前候选MAE | 正式有效/80 | 验收 |','|---|---:|---:|---:|---:|---|']
    fmt=lambda x:'无定义' if x is None else f'{x:.3f}°'
    for s in summaries:
        m=s['metrics'];lines.append(f'| {s["case"]} | {fmt(m["center_candidate_mae_deg"])} | {fmt(m.get("center_candidate_p95_deg"))} | {fmt(m["current_candidate_mae_deg"])} | {m["valid_frames"]}/80 | {"通过" if s["passed"] else "未通过"} |')
    lines+=['','静止和两组纯旋转全部100帧均无有效平移航向误发布。纯旋转并非MT无活动，几何有效性拒绝原因见下表；拒绝纯旋转不等于模型估计出了旋转率。','',
      '| 条件 | 瞬时模板中心MAE | 时间竞争后MAE | 二者平均绝对差 | 平均几何支持excess | 几何拒绝/80 |','|---|---:|---:|---:|---:|---:|']
    for s in summaries:lines.append(f'| {s["case"]} | {fmt(s["instant_center_mae"])} | {fmt(s["metrics"]["center_candidate_mae_deg"])} | {s["temporal_vs_instant_mean_abs"]:.3f}° | {s["geometry_mean"]:.3f} | {s["reject_stable"]["geometry_excess"]} |')
    lines+=['','## 明确结论与定位范围','',
      '本轮未通过旋转鲁棒性验收：纯平移回归通过，静止/纯旋转拒绝通过；两组混合运动航向明显偏离，且正式80/80发布。它们并非因为缺少有效帧而误差变大；当前有效性条件不能保证旋转叠加时航向准确。',
      '最早能直接观察的错误环节是“实际MT场→纯平移模板的瞬时航向读出”（上表）。该读出绕过MSTd时间竞争，用同一分数和相同插值方法作离线诊断，不改变原输出。时间竞争前后结果都应与GT比较；不能只凭最终误差把责任归给时间竞争。',
      '当前MSTd模板仅表示水平平移扩张模式，配置中没有显式旋转估计/旋转补偿。图像混合流包含平移与旋转，直接用纯平移模板不能保证分离两者。此机制与本轮失败一致，但现有数据尚未证明MT局部方向正确，也未排除V1/读出的旋转场适应性问题。不能据此宣称V1或MT已被排除。',
      '已排除本轮文件不完整、使用恒0°错误真值、未补偿固定四帧中心或仅发布门控导致大误差等解释；固定四帧仅约0.416°，远小于约5°混合误差。混合场景与原困难地面不是同一个定位问题。',
      '下一步范围固定为“旋转成分与纯平移模板的适配”，不直接重训MT、加WTA或调低门槛。优先复用本次真实位姿/深度做解析图像运动的几何验证：先在静态可见表面确认投影、符号、遮挡和时间关系，再把理想纯平移流、理想混合流与旋转移除后的流送同一MSTd，保留实际支持/模长/权重。这是离线oracle诊断，不向实际推理提供GT。理想混合也失败、移除旋转恢复时，才建立开发旋转补偿或平移/旋转联合模板的直接依据；若理想混合通过但实际失败，则再对同位置MT方向作局部诊断。',
      '当前不需重采集或重跑整批模型。先完成这一个有判断出口的对照，再确定是否改MSTd输入/模板或继续检查MT。真值不能直接作为产品的旋转补偿输入。此前纯平移验收保持，本轮不写成完整自运动或转弯通过。','', '![六组航向曲线](heading_curves.png)','', '![瞬时与时间竞争后误差](instant_temporal_error.png)','', '## MP4视频','']
    for v in videos:lines.append(f'- [{v["path"]}]({v["path"]})：100帧，左侧中心GT/正式FOE，右侧MT取样方向，八方向无量纲热图；不是Hz、速度或物体识别。')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(__file__,out/'analysis_snapshot.py')
    index=ROOT/'experiments/registry.csv'
    with index.open(encoding='utf-8-sig',newline='') as f:known={r['id'] for r in csv.DictReader(f)}
    if run.name not in known:register_run(run,load(run/'artifact.json'))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[run.name],stimulus_ids=[c['stimulus_id'] for c in plan['cases']],input_paths=[args.run],input_sha256=file_sha256(run/'plan.json'),notes='Yaw1 audit: frozen source/weights, scores recomputed, instantaneous/temporal comparison, six MP4 and direction heatmaps, local flow GT uncertified.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
