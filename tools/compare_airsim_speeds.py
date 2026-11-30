"""Frozen road090 speed comparison. Pose GT used only for offline scoring."""
import sys,csv,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_airsim_baseline import load,read_rows,score
from run_mt_spatial_controls import register_run
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
RUNS={
 '10.8kmh':'experiments/validation/20261126_191253_671__airsim_road090_baseline_320x96_f000600__py_rate_cuda__r01',
 '30kmh':'experiments/validation/20261127_105210_479__airsim_road090_s30kmh_baseline_320x96_f000600__py_rate_cuda__r01'}

def stats(rows,truth,ids):
    e=np.array([rows[i]['candidate_alpha_x_deg']-truth[i]['expected_heading_deg'] for i in ids])
    valid=[i for i in ids if rows[i]['bearing_valid']]
    formal=[abs(rows[i]['alpha_x_deg']-truth[i]['expected_heading_deg']) for i in valid]
    return dict(frames=len(ids),valid=len(valid),mae=float(abs(e).mean()),p95=float(np.percentile(abs(e),95)),maximum=float(abs(e).max()),bias=float(e.mean()),formal_mae=float(np.mean(formal)) if formal else None,over3=int((abs(e)>3).sum()),over5=int((abs(e)>5).sum()))

def main():
    plans={k:load(ROOT/v/'plan.json') for k,v in RUNS.items()}
    norm=lambda d:{k.replace('\\','/'):v for k,v in d.items()}
    a,b=plans.values()
    assert norm(a['source_hashes'])==norm(b['source_hashes'])
    assert norm(a['frozen_weights'])==norm(b['frozen_weights'])
    assert a['intrinsics']==b['intrinsics'] and a['frame_ms']==b['frame_ms']==104
    out=ROOT/'outputs/comparisons/airsim'/(datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'__road090_speed10p8_30_frozen_comparison__v01')
    records=[];traces={};rejects=[];verification=[]
    keys=['frame_ms','intrinsics','backend','device','mt_backend','mt_direction_readout','heading_weighting','mstd_dynamics','mstd_validity','mstd_readout','layers','monitors']
    for speed,rel in RUNS.items():
        run=ROOT/rel;p=plans[speed];assert load(run/'completion.json')['complete']
        bundle=ROOT/p['bundle'];assert file_sha256(bundle/'manifest.json')==p['manifest_sha256']
        capture=ROOT/load(bundle/'manifest.json')['source_capture'];traces[speed]={}
        for c in p['cases']:
            folder=run/c['name'];cfg=load(folder/'model_config.json');ref=load(ROOT/RUNS['10.8kmh']/c['name']/'model_config.json')
            for k in keys:assert cfg[k]==ref[k],(c['name'],k)
            rr=read_rows(folder/'estimates.jsonl');tt=read_rows(bundle/c['truth']);raw=read_rows(capture/c['name']/'frames.jsonl')
            m=score(rr,tt,c['phase']=='static')
            saved=next(s['metrics'] for s in load(run/'summary.json') if s['case']==c['name'])
            assert m==saved
            assert file_sha256(bundle/c['dat'])==c['sha256']
            if c['phase']=='static':
                verification.append(dict(speed=speed,static_false_all=m['static_false_publications_all']))
                continue
            positions=np.array([r['scene_pose']['position_ned_m'] for r in raw]);dist=np.linalg.norm(positions-positions[0],axis=1)
            # Prespecified physical interval; no selection using model success or GT directions.
            low=20*.104*(30/3.6);high=99*.104*3
            ids=[i for i in range(20,100) if low-1e-4<=dist[i]<=high+1e-4]
            center_ids=[i for i in range(20,100) if low-1e-4<=dist[max(0,i-4)]<=high+1e-4]
            for subset,index in [('stable_all',list(range(20,100))),('common_position_at_response',ids),('common_position_at_center_pminus4',center_ids)]:
                records.append(dict(speed=speed,case=c['name'],heading=c['heading_deg'],subset=subset,frame_ids=index,**stats(rr,tt,index)))
            for i in range(20,100):
                if not rr[i]['bearing_valid']:
                    rejects.append(dict(speed=speed,case=c['name'],frame=i,candidate=rr[i]['candidate_alpha_x_deg'],GT=tt[i]['expected_heading_deg'],validity=rr[i]['validity']))
            traces[speed][c['name']]=dict(pred=[r['candidate_alpha_x_deg'] for r in rr],GT=[t['expected_heading_deg'] for t in tt],valid=[r['bearing_valid'] for r in rr],distance_m=dist.tolist())
    out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'per_condition.json',records);dump_json(out/'rejected_frames.json',rejects)
    aggregate={}
    for speed in RUNS:
        aggregate[speed]={}
        for subset in ['stable_all','common_position_at_response','common_position_at_center_pminus4']:
            rows=[r for r in records if r['speed']==speed and r['subset']==subset]
            aggregate[speed][subset]=dict(mae=float(np.mean([r['mae'] for r in rows])),formal_mae=float(sum(r['formal_mae']*r['valid'] for r in rows)/sum(r['valid'] for r in rows)),valid=sum(r['valid'] for r in rows),frames=sum(r['frames'] for r in rows),max_error=max(r['maximum'] for r in rows),over3=sum(r['over3'] for r in rows),over5=sum(r['over5'] for r in rows))
    dump_json(out/'aggregate.json',aggregate)
    dump_json(out/'verification.json',dict(source_hashes_equal=True,weights_equal=True,model_parameters_equal=True,static=verification,common_distance_m=[low,high],GT_flow_certified=False,frame_alignment='Full/stable output frames20..99; common segment both at response input position and p-4 center; unequal samples and filter history, not exact paired experiment.'))
    with (out/'per_condition.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,2,figsize=(12,9),constrained_layout=True)
    for ax,name in zip(axs.flat,plans['30kmh']['cases'][1:]):
        case=name['name']
        for speed,color in [('10.8kmh','#507ca8'),('30kmh','#d45848')]:
            t=traces[speed][case];pred=np.array(t['pred']);gt=np.array(t['GT']);x=np.arange(20,100)
            ax.plot(x,pred[20:]-gt[20:],label=speed,color=color)
            invalid=[i for i in x if not t['valid'][i]]
            ax.scatter(invalid,(pred-gt)[invalid],marker='x',color=color,s=60)
        ax.axhline(0,color='gray',lw=1);ax.set_title(case);ax.set_ylabel('Candidate error / deg');ax.set_xlabel('Response frame');ax.grid(alpha=.2)
    axs.flat[-1].axis('off');axs.flat[0].legend();fig.suptitle('Same frozen model / different speed and covered distance\nAll candidates; crosses = rejected formal output; stable frames20..99')
    fig.savefig(out/'speed_heading_error_curves.png',dpi=170);plt.close(fig)
    lines=['# road090：10.8km/h与30km/h冻结模型对照','',
      '两次运行源码哈希、权重、V1/MT/MSTd参数、门控与可靠性、内参、320×96分辨率及104ms指定间隔一致。没有修改或再训练模型。固定评分输出帧20–99，五段各80帧；下表是全部候选误差，不通过拒绝困难帧改善平均数。','',
      '| 航向 | 10.8km/h MAE | 30km/h MAE | 30km/h P95 | 低速→高速正式有效 |','|---|---:|---:|---:|---|']
    def select(speed,case,subset='stable_all'):return next(r for r in records if r['speed']==speed and r['case']==case and r['subset']==subset)
    for c in plans['30kmh']['cases'][1:]:
        a,b=select('10.8kmh',c['name']),select('30kmh',c['name'])
        lines.append(f'| {c["heading_deg"]:+d}° | {a["mae"]:.3f}° | {b["mae"]:.3f}° | {b["p95"]:.3f}° | {a["valid"]}/80 → {b["valid"]}/80 |')
    for speed in RUNS:
        s=aggregate[speed]['stable_all'];lines+=['',f'{speed}：全部候选MAE {s["mae"]:.3f}°；正式有效帧MAE {s["formal_mae"]:.3f}°；有效{s["valid"]}/{s["frames"]}；最大误差{s["max_error"]:.3f}°；超过3° {s["over3"]}帧，超过5° {s["over5"]}帧。']
    lines+=['','静止两次均0/100误发布。0°条件恒0°误差近零；±7°和±15°的恒0°参照分别约7°、15°。不能用0°的准确性代替非零方向能力。','',
      '## 共同物理区间复核','',f'按实际Scene位姿筛选距起点{low:.6f}–{high:.6f}m，边界允许0.1mm数值误差。预热保持20帧。以下每个航向同样的帧集合，不按误差选帧。','',
      '| 取位置方式 | 10.8km/h每段帧号 | 30km/h每段帧号 | 低速MAE | 高速MAE |','|---|---|---|---:|---:|']
    for subset,label in [('common_position_at_response','输出帧对应输入位置'),('common_position_at_center_pminus4','V1中心p−4对应位置（敏感性复核）')]:
        a,b=select('10.8kmh','heading_p000',subset),select('30kmh','heading_p000',subset)
        lines.append(f'| {label} | {a["frame_ids"][0]}–{a["frame_ids"][-1]} | {b["frame_ids"][0]}–{b["frame_ids"][-1]} | {aggregate["10.8kmh"][subset]["mae"]:.3f}° | {aggregate["30kmh"][subset]["mae"]:.3f}° |')
    lines+=['','完整路程分别30.888m与85.8m，因此全段变化包含场景内容变化；共同区间样本数、位置采样和滤波历史不同，也不是严格逐帧因果速度实验。两种位置对齐结果同时保留，不选更有利的版本。','',
      '## 结论与下一步','',
      '当前30km/h指定采样条件下，五航向整段候选误差均低于约0.51°，正式有效399/400帧，静止无误发布，支持该路线稳定纯平移航向能力延续到本速度。四项MAE下降，+7°略升；不称所有方向改善，更不是模型升级收益。','排查记录见rejected_frames.json。一次拒绝不能直接认定MT方向错或MSTd错。航向整体准确也不能证明每个局部MT向量正确，局部光流真值仍未认证。','本轮不要求重新训练或增加反馈。建议先冻结为本条件的回归基线，下一轮只扩展一条独立道路/地图的30km/h同协议；之后独立引入已知旋转率检验平移航向抗旋转干扰，不能把固定视角±7/15°当成已通过左/右转。既有困难地面失败仍保留，根因结论不被本成功覆盖。','', '![速度航向误差曲线](speed_heading_error_curves.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import shutil;shutil.copy2(__file__,out/'analysis_snapshot.py')
    # Register copied server run if absent, then register comparison.
    index=ROOT/'experiments/registry.csv'
    with index.open(encoding='utf-8-sig',newline='') as f:known={r['id'] for r in csv.DictReader(f)}
    newrun=ROOT/RUNS['30kmh']
    if newrun.name not in known:register_run(newrun,load(newrun/'artifact.json'))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[Path(v).name for v in RUNS.values()],stimulus_ids=[],input_paths=list(RUNS.values()),input_sha256=file_sha256(newrun/'plan.json'),notes='Frozen speed comparison; full candidates and formal coverage; actual-pose common segment with p-4 alignment sensitivity, not exact paired speed causality.'))
    print('OUTPUT',out,flush=True);print(json.dumps(aggregate,indent=2));print('REJECTS',json.dumps(rejects))

if __name__=='__main__':main()
