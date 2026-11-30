"""Read-only AirSim response audit, plots and MP4; no model fitting."""
import sys,argparse,csv,shutil,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_airsim_baseline import load,read_rows,score
from run_mt_spatial_controls import register_run

def array(folder,name):
    d=folder/'monitors'/name;m=load(d/'metadata.json');assert m['complete'] and m['shape'][0]==100 and m['sample_indices']==list(range(100));p=d/m['file'];assert p.stat().st_size==int(np.prod(m['shape']))*4
    a=np.memmap(p,dtype='<f4',mode='r',shape=tuple(m['shape']));assert np.isfinite(a).all();return a
def text(im,s,xy,color=(225,225,225),size=.55):cv2.putText(im,s,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)

def video(dest,images,rows,truth,vec,rates,intrinsics):
    w=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),1/.104,(1280,720));assert w.isOpened();maxerr=25.;labels=['R','UR','U','UL','L','DL','D','DR'];gt=np.array([t['expected_heading_deg'] if t['expected_heading_deg'] is not None else np.nan for t in truth]);pred=np.array([r['candidate_alpha_x_deg'] for r in rows])
    for i,r in enumerate(rows):
        im=np.full((720,1280,3),16,'u1');center=max(0,i-4);gray=cv2.cvtColor(images[center],cv2.COLOR_GRAY2BGR);im[64:256,:640]=cv2.resize(gray,(640,192));im[64:256,640:1280]=cv2.resize(gray,(640,192))
        gtlabel=f'{gt[i]:+.3f} deg' if np.isfinite(gt[i]) else 'undefined (static)'
        text(im,f'Input center frame {center}; MT response {i}; available {(i+1)*.104:.3f}s',(12,25));text(im,f'GT {gtlabel} | candidate {pred[i]:+.3f} deg | formal valid={r["bearing_valid"]}',(12,49))
        v=vec[i];norm=np.linalg.norm(v,axis=0)
        for y in range(8,96,16):
            for x in range(8,320,16):
                if norm[y,x]<.02:continue
                u=v[:,y,x]/norm[y,x];a=(640+2*x,64+2*y);b=(int(a[0]+11*u[0]),int(a[1]+11*u[1]));cv2.arrowedLine(im,a,b,(230,220,20),1,cv2.LINE_AA,tipLength=.3)
        for angle,color,label in [(gt[i],(20,210,240),'GT'),(r['alpha_x_deg'] if r['bearing_valid'] else None,(40,50,250),'MSTd')]:
            if angle is None or not np.isfinite(angle):continue
            x=int(round(2*(intrinsics['cx_px']+intrinsics['fx_px']*np.tan(np.deg2rad(angle)))));y=int(round(64+2*intrinsics['cy_px']))
            if 0<=x<640:cv2.circle(im,(x,y),5,color,2);text(im,label,(min(x+7,560),y-8),color,.45)
        text(im,'Left: GT/formal MSTd FOE. Right: sampled MT directions, fixed arrow length; not speed.',(12,279),size=.48)
        for j,label in enumerate(labels):
            heat=cv2.applyColorMap(np.clip(rates[i,j]/.4*255,0,255).astype('u1'),cv2.COLORMAP_TURBO);im[310:358,j*160:(j+1)*160]=cv2.resize(heat,(160,48));text(im,label,(j*160+8,302),size=.5)
        text(im,'Eight direction evidence maps; shared fixed scale0..0.4, dimensionless (not Hz).',(12,380),size=.48)
        x0,x1,y0,y1=65,1240,420,640;cv2.rectangle(im,(x0,y0),(x1,y1),(70,70,70),1)
        yy=lambda a:int(y1-(a+maxerr)/(2*maxerr)*(y1-y0));xx=lambda n:int(x0+n/99*(x1-x0))
        for j in range(1,i+1):
            if np.isfinite(gt[j]):cv2.line(im,(xx(j-1),yy(gt[j-1])),(xx(j),yy(gt[j])),(20,210,240),2)
            cv2.line(im,(xx(j-1),yy(pred[j-1])),(xx(j),yy(pred[j])),(40,50,250),1)
        cv2.line(im,(xx(20),y0),(xx(20),y1),(150,150,150),1);cv2.line(im,(xx(i),y0),(xx(i),y1),(180,180,180),1)
        text(im,'+25',(8,y0+5),size=.4);text(im,'-25',(8,y1),size=.4);text(im,'Gold=GT; red=candidate (not always published). Dashed reference at frame20: fixed warmup.',(12,666),size=.48)
        text(im,'Displayed input is p-4 aligned; time/availability retained. No local flow GT certification or object labels.',(12,696),size=.46);w.write(im)
    w.release();cap=cv2.VideoCapture(str(dest));count=0
    while True:
        ok,_=cap.read()
        if not ok:break
        count+=1
    cap.release();assert count==100;return dict(path=dest.name,frames=count,fps=1/.104,source_frame='max(0,p-4)',heatmap_scale=[0,.4],arrows='direction only, sampled16px, norm>=.02',sha256=file_sha256(dest))

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();run=ROOT/args.run;plan=load(run/'plan.json');assert load(run/'completion.json')['complete'];bundle=ROOT/plan['bundle'];assert file_sha256(bundle/'manifest.json')==plan['manifest_sha256'];assert all(file_sha256(ROOT/f)==h for f,h in plan['frozen_weights'].items())
    road=Path(plan['bundle']).name.split('__')[0].removeprefix('airsimnh_')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/f'{stamp}__{road}_baseline_analysis__v01';out.mkdir(parents=True,exist_ok=False);summaries=[];traces={};videos=[];inventory=[];source_changes={f:dict(saved=h,current=file_sha256(ROOT/f)) for f,h in plan['source_hashes'].items() if (ROOT/f).exists() and file_sha256(ROOT/f)!=h}
    for c in plan['cases']:
        name=c['name'];folder=run/name;report=load(folder/'model_report.json');cfg=load(folder/'model_config.json');rows=read_rows(folder/'estimates.jsonl');truth=read_rows(bundle/c['truth']);assert report['complete'] and report['frames']==100 and cfg['frame_ms']==104 and cfg['intrinsics']==plan['intrinsics'];assert report['model']['mt_backend']=='learned_continuous' and report['model']['device']=='cuda';assert cfg['mt_direction_readout'].get('motion_gate_enabled',True) and not cfg['mt_direction_readout'].get('rescue_enabled',False);assert report['input']['stimulus_sha256']==c['sha256']==file_sha256(bundle/c['dat'])
        for key in ['mstd_dynamics','mstd_validity','mstd_readout']:assert cfg[key]==load(ROOT/plan['profile'])[key]
        for key in ['model','gate']:assert file_sha256(folder/'readout_artifacts'/(key+'.json'))==cfg['mt_direction_readout'][key+'_sha256']
        assert file_sha256(folder/'readout_artifacts/reliability.json')==cfg['heading_weighting']['model_sha256']
        v1=folder/'monitors/v1';m=load(v1/'metadata.json');expected=100*84*96*320*4;assert m['frames']==100 and (v1/'rates.f32').stat().st_size==expected;inventory.append(dict(case=name,V1_bytes=expected,V1_content='size/header verified; not full numerical scan'))
        arrays={k:array(folder,k) for k in ['mt_vectors','mt_normalization','heading_weighting_vectors','heading_weighting_confidence','mstd_activity','mstd_scores']};v=arrays['mt_vectors'];votes=arrays['heading_weighting_vectors'];prob=arrays['heading_weighting_confidence'];assert np.allclose(votes,v*prob[:,None],atol=1e-7,rtol=2e-6)
        norm=np.linalg.norm(v,axis=1);static=c['phase']=='static';metrics=score(rows,truth,static);saved=next(s['metrics'] for s in load(run/'summary.json') if s['case']==name)
        for key in ['candidate_mae_deg','formal_mae_deg','valid_frames']:assert metrics[key] is None and saved[key] is None or np.isclose(metrics[key],saved[key],atol=1e-10)
        pred=np.array([r['candidate_alpha_x_deg'] for r in rows]);gt=np.array([t['expected_heading_deg'] if t['expected_heading_deg'] is not None else np.nan for t in truth]);err=np.abs(pred-gt);stable=slice(20,None);extra=dict(candidate_mean_deg=float(pred[stable].mean()),candidate_std_deg=float(pred[stable].std()),bias_deg=None if static else float((pred-gt)[stable].mean()),max_error_deg=None if static else float(err[stable].max()),frames_over3deg=None if static else int((err[stable]>3).sum()),frames_over5deg=None if static else int((err[stable]>5).sum()),sign_correct_fraction=None if static or abs(c['heading_deg'])<1 else float((pred[stable]*gt[stable]>0).mean()),first_valid_frame=next((i for i,r in enumerate(rows) if r['bearing_valid']),None),MT_active_fraction_mean=float((norm[stable]>=.02).mean()),MT_evidence_mean=float(norm[stable].mean()),reliability_mean=float(prob[stable].mean()),weighted_MT_evidence=float(np.linalg.norm(votes[stable],axis=1).mean()),geometry_excess_mean=float(np.mean([r['validity']['geometry_excess'] for r in rows[20:]])),reject_stable={k:sum(k in r['validity']['rejected_by'] for r in rows[20:]) for k in ['evidence','active_fraction','template_score','geometry_excess']},wall_seconds=report['wall_seconds'])
        summaries.append(dict(case=name,heading=c['heading_deg'],static=static,metrics=metrics,**extra));traces[name]=dict(pred=pred.tolist(),gt=[float(g) if np.isfinite(g) else None for g in gt],valid=[r['bearing_valid'] for r in rows]);images=np.memmap(bundle/c['dat'],dtype='u1',offset=25,mode='r',shape=(100,96,320));videos.append(video(out/(name+'__mt_foe.mp4'),images,rows,truth,v,arrays['mt_normalization'],plan['intrinsics']));images._mmap.close()
        for a in arrays.values():a._mmap.close()
        print('[analyzed]',name,metrics,extra,flush=True)
    dump_json(out/'per_condition.json',summaries);dump_json(out/'traces.json',traces);dump_json(out/'video_config.json',videos);dump_json(out/'verification.json',dict(all_cases=6,frames=600,source_code_changes_since_run=source_changes,native_inventory=inventory,weights_config_inputs_verified=True,other_monitors='complete/index/size/full finite and vote product checked',GT_flow_certified=False))
    moving=[s for s in summaries if not s['static']];mean=float(np.mean([s['metrics']['candidate_mae_deg'] for s in moving]));zero=float(np.mean([s['metrics']['constant_zero_mae_deg'] for s in moving]));heads=np.array([s['heading'] for s in moving]);est=np.array([s['candidate_mean_deg'] for s in moving]);slope,bias=np.polyfit(heads,est,1);dump_json(out/'aggregate.json',dict(macro_MAE=mean,zero_baseline_macro_MAE=zero,valid_frames=sum(s['metrics']['valid_frames'] for s in moving),frames=400,response_slope=float(slope),response_bias=float(bias)))
    with (out/'per_condition.csv').open('x',encoding='utf-8-sig',newline='') as f:
        rows=[dict(case=s['case'],heading=s['heading'],**s['metrics'],**{k:s[k] for k in ['bias_deg','max_error_deg','candidate_std_deg','frames_over3deg','frames_over5deg','MT_active_fraction_mean','MT_evidence_mean','reliability_mean','geometry_excess_mean']}) for s in summaries];keys=sorted(set().union(*(r.keys() for r in rows)));w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(12,9),constrained_layout=True)
    for ax,s in zip(axes.flat,summaries):
        t=traces[s['case']];ax.plot(t['pred'],color='#da5549',label='MSTd candidate');ax.plot(t['gt'],color='#c79500',label='GT');ax.axvspan(0,19,color='gray',alpha=.15);ax.set_title(s['case']);ax.set_ylim(-22,22);ax.set_xlabel('Frame');ax.set_ylabel('Horizontal heading / deg');ax.grid(alpha=.2)
    axes[0,0].legend();fig.suptitle('Frozen AirSim baseline: all candidates, original frame time; gray=warmup\nStatic has no defined GT heading and no formal published output');fig.savefig(out/'heading_curves.png',dpi=160);plt.close(fig)
    fmt=lambda v:'—' if v is None else f'{v:.3f}'
    lines=[f'# AirSim {road}冻结基线：完整分析','',f'运行：{run.name}。六个条件600帧完整，固定前20帧预热后评分。模型与三项权重校验通过，输入DAT/内参/104ms间隔核对通过；MT/MSTd监视器完整，V1验证头和字节数。','',
      '| 条件 | MAE/° | P95/° | 最大误差/° | 有效帧 | 恒0°MAE/° | >3°帧数 | >5°帧数 |','|---|---:|---:|---:|---|---:|---:|---:|']
    for s in moving:
        m=s['metrics'];lines.append(f'| {s["heading"]:+d}° | {m["candidate_mae_deg"]:.3f} | {m["candidate_p95_deg"]:.3f} | {s["max_error_deg"]:.3f} | {m["valid_frames"]}/80 | {m["constant_zero_mae_deg"]:.3f} | {s["frames_over3deg"]} | {s["frames_over5deg"]} |')
    nvalid=sum(s['metrics']['valid_frames'] for s in moving);nframes=sum(s['metrics']['frames'] for s in moving)
    static_metrics=next(s['metrics'] for s in summaries if s['static'])
    lines+=['',f'五运动条件全部候选MAE={mean:.3f}°，恒0°参照={zero:.3f}°；正式有效{nvalid}/{nframes}。正式MAE仅在有效帧计算，详见per_condition.json，不能将拒绝帧当零误差。静止预热后{static_metrics["static_false_publications"]}/80误发布，含预热{static_metrics["static_false_publications_all"]}/100；这不等于静态MT没有响应。',
      f'五个条件的平均预测角与GT的描述性拟合斜率{slope:.3f}、截距{bias:.3f}°，未用它校正输出或训练模型。相机段内无旋转，±7/15°为相机坐标平移航向，非转弯。',
      '本轮说明冻结模型能够在这条AirSim道路、这个高度/速度/相机配置下识别稳定非零航向，不能仅解释为恒输出0°碰巧准确；0°条件仍应报告恒0°参照更优。不是所有场景或真实车辆的普遍验收。',
      '此前程序生成的困难地面仍保留失败回归。本轮更好不证明旧输入无效，也没有排除V1编码或读出问题；它收缩了“整个系统无法处理非零航向”的解释。不同场景、分辨率、帧率、视场不能当单因素前后改进。',
      '局部光流GT尚未认证，不能由航向准确反推出每个像素MT方向准确。视频箭头只显示取样方向，长度固定；八方向图为连续无量纲证据，不是Hz、px/s或车速。视频输入采用p−4中心对齐，但保留p帧输出的实际可用时间；不是消除了模型延迟。',
      '后续保持模型冻结，结合对应速度/路线比较报告确定扩展条件。需要继续定位V1/读出分岔时，先认证深度/位姿重投影的局部流及遮挡/动态区域，不把图像参照当GT。','', '![航向曲线](heading_curves.png)','', '## 响应视频','']
    for v in videos:lines.append(f'- [{v["path"]}]({v["path"]})：100帧MP4，原采样播放节奏。')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(__file__,out/'analysis_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[run.name],stimulus_ids=[c['stimulus_id'] for c in plan['cases']],input_paths=[args.run],input_sha256=file_sha256(run/'plan.json'),notes='Frozen AirSim baseline response audit, five nonzero/zero headings+static, heading errors/formal coverage, six MP4 overlays and eight direction maps; local flow GT uncertified.'));print('OUTPUT',out,flush=True)
if __name__=='__main__':main()
