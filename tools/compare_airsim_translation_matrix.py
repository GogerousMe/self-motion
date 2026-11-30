"""Four frozen runs: two same-map roads x two nominal speeds; offline audit only."""
import sys,csv,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_airsim_baseline import load,read_rows,score
from compare_airsim_speeds import stats
from run_mt_spatial_controls import register_run
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
RUNS={
 '180_10p8':'experiments/validation/20261126_150631_862__airsim_road180_baseline_320x96_f000600__py_rate_cuda__r01',
 '090_10p8':'experiments/validation/20261126_191253_671__airsim_road090_baseline_320x96_f000600__py_rate_cuda__r01',
 '090_30':'experiments/validation/20261127_105210_479__airsim_road090_s30kmh_baseline_320x96_f000600__py_rate_cuda__r01',
 '180_30':'experiments/validation/20261127_162523_863__airsim_road180_s30kmh_baseline_320x96_f000600__py_rate_cuda__r01'}
HEADS=['heading_m015','heading_m007','heading_p000','heading_p007','heading_p015']

def main():
    plans={k:load(ROOT/v/'plan.json') for k,v in RUNS.items()};ref=plans['090_30']
    norm=lambda d:{k.replace('\\','/'):v for k,v in d.items()}
    rows=[];common=[];static=[];rejects=[];trace={}
    config_keys=['frame_ms','intrinsics','backend','device','mt_backend','mt_direction_readout','heading_weighting','mstd_dynamics','mstd_validity','mstd_readout','layers','monitors']
    for name,rel in RUNS.items():
        run=ROOT/rel;p=plans[name];assert load(run/'completion.json')['complete'] and not load(run/'completion.json')['smoke_only']
        assert norm(p['source_hashes'])==norm(ref['source_hashes']) and norm(p['frozen_weights'])==norm(ref['frozen_weights'])
        assert p['intrinsics']==ref['intrinsics'] and p['frame_ms']==104
        bundle=ROOT/p['bundle'];assert file_sha256(bundle/'manifest.json')==p['manifest_sha256']
        source=ROOT/load(bundle/'manifest.json')['source_capture'];trace[name]={}
        for c in p['cases']:
            case=c['name'];folder=run/case;rr=read_rows(folder/'estimates.jsonl');tt=read_rows(bundle/c['truth']);cfg=load(folder/'model_config.json');baseline=load(ROOT/RUNS['090_30']/case/'model_config.json')
            for key in config_keys:assert cfg[key]==baseline[key],(name,case,key)
            report=load(folder/'model_report.json');assert report['complete'] and report['frames']==100
            assert file_sha256(bundle/c['dat'])==c['sha256']==report['input']['stimulus_sha256']
            m=score(rr,tt,c['phase']=='static');saved=next(x['metrics'] for x in load(run/'summary.json') if x['case']==case);assert m==saved
            if c['phase']=='static':
                static.append(dict(run=name,false_all=m['static_false_publications_all'],frames=100,passed=m['static_false_publications_all']==0));continue
            s=stats(rr,tt,list(range(20,100)));pred=np.array([r['candidate_alpha_x_deg'] for r in rr]);gt=np.array([t['expected_heading_deg'] for t in tt]);sign=None if c['heading_deg']==0 else float(np.mean(pred[20:]*gt[20:]>0))
            checks=dict(mae=s['mae']<=2,p95=s['p95']<=5,valid=s['valid']>=76,nonzero_direction=True if sign is None else sign>=.95 and s['mae']<m['constant_zero_mae_deg'])
            rows.append(dict(run=name,case=case,heading=c['heading_deg'],**s,sign_correct=sign,zero_mae=m['constant_zero_mae_deg'],boundary_candidates=int((abs(pred[20:])>=19.999).sum()),checks=checks,passed=all(checks.values())))
            for i in range(20,100):
                if not rr[i]['bearing_valid']:rejects.append(dict(run=name,case=case,frame=i,error=abs(pred[i]-gt[i]),validity=rr[i]['validity']))
            raw=read_rows(source/case/'frames.jsonl');xyz=np.array([r['scene_pose']['position_ned_m'] for r in raw]);distance=np.linalg.norm(xyz-xyz[0],axis=1)
            lo=20*.104*(30/3.6);hi=99*.104*3
            for delay in [0,4]:
                ids=[i for i in range(20,100) if lo-1e-4<=distance[max(0,i-delay)]<=hi+1e-4]
                common.append(dict(run=name,case=case,center_delay=delay,frame_ids=ids,**stats(rr,tt,ids)))
            trace[name][case]=dict(pred=pred.tolist(),GT=gt.tolist(),valid=[r['bearing_valid'] for r in rr])
    out=ROOT/'outputs/comparisons/airsim'/(datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'__two_roads_two_speeds_translation_acceptance__v01');out.mkdir(parents=True,exist_ok=False)
    aggregate={}
    for name in RUNS:
        subset=[r for r in rows if r['run']==name];aggregate[name]=dict(mae=float(np.mean([r['mae'] for r in subset])),formal_mae=float(sum(r['formal_mae']*r['valid'] for r in subset)/sum(r['valid'] for r in subset)),valid=sum(r['valid'] for r in subset),frames=400,max_error=max(r['maximum'] for r in subset),over3=sum(r['over3'] for r in subset),over5=sum(r['over5'] for r in subset),mean_bias=float(np.mean([r['bias'] for r in subset])))
    acceptance=dict(scope='road18030kmh prospective per-heading engineering checks only; other runs comparison, no retrospective final application acceptance',criteria=dict(mae_max_deg=2,p95_max_deg=5,minimum_valid_per80=76,nonzero_sign_fraction=.95,static_false_all_max=0),moving_passed=all(r['passed'] for r in rows if r['run']=='180_30'),static_passed=next(r['passed'] for r in static if r['run']=='180_30'))
    acceptance['passed']=acceptance['moving_passed'] and acceptance['static_passed']
    dump_json(out/'per_condition.json',rows);dump_json(out/'common_physical_segment.json',common);dump_json(out/'aggregate.json',aggregate);dump_json(out/'acceptance.json',acceptance);dump_json(out/'rejected_frames.json',rejects);dump_json(out/'traces.json',trace)
    dump_json(out/'verification.json',dict(source_hashes_equal=True,weights_equal=True,model_parameters_equal=True,input_report_manifest_hashes_verified=True,static=static,common_distance_m=[lo,hi],source_time='assigned104ms cadence, raw image times retained separately',local_flow_GT_certified=False))
    with (out/'per_condition.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=list(rows[0]);w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    select=lambda name,case:next(r for r in rows if r['run']==name and r['case']==case)
    lines=['# 两条道路×两种速度：冻结平移航向基线','',f'本次运行：{Path(RUNS["180_30"]).name}。四次运行模型源码、配置、三项权重、内参、门控和可靠性一致；未训练或调参。六段600帧，运动段固定0–19帧预热、20–99帧评分，静止统计全部100帧。','',
      '| 航向 | road18010.8km/h MAE | road18030km/h MAE | road09030km/h MAE | 本轮P95 | 本轮有效 | 本轮验收 |','|---|---:|---:|---:|---:|---:|---|']
    for case in HEADS:
        a,b,c=[select(k,case) for k in ['180_10p8','180_30','090_30']]
        lines.append(f'| {b["heading"]:+d}° | {a["mae"]:.3f}° | {b["mae"]:.3f}° | {c["mae"]:.3f}° | {b["p95"]:.3f}° | {b["valid"]}/80 | {"通过" if b["passed"] else "未通过"} |')
    lines+=['','## 汇总与验收','']
    for name,s in aggregate.items():lines.append(f'- {name}：全部候选MAE{s["mae"]:.3f}°，正式有效帧MAE{s["formal_mae"]:.3f}°；有效{s["valid"]}/400；最大误差{s["max_error"]:.3f}°；>3° {s["over3"]}帧，>5° {s["over5"]}帧；平均带符号偏差{s["mean_bias"]:+.3f}°。')
    lines+=['',f'本轮预先固定的工程检查线：每方向MAE≤2°、P95≤5°、有效至少76/80；非零候选符号正确率≥95%且MAE优于恒0°；静止0/100误发布。结果：{"全部通过" if acceptance["passed"] else "存在未通过项"}。四个非零方向逐项符号正确率见per_condition.json，拒绝原因见rejected_frames.json。',
      '四运行静止均0/100误发布。0°恒0°误差近零，模型不能宣称优于这个基线；非零±7/±15°恒0°误差分别约7°/15°，用来排除恒输出零的解释。','',
      '## 共同物理区间（不是精确逐帧配对）','',f'按实际相机位置距起点{lo:.6f}–{hi:.6f}m筛选，不按误差或有效性选点；输出位置和p−4中心位置同时报告。','',
      '| 路线 | 位置对齐 | 低速帧号 | 高速帧号 | 低速MAE | 高速MAE |','|---|---|---|---|---:|---:|']
    for road in ['180','090']:
        for delay in [0,4]:
            ar=[r for r in common if r['run']==road+'_10p8' and r['center_delay']==delay];br=[r for r in common if r['run']==road+'_30' and r['center_delay']==delay];a,b=ar[0],br[0]
            lines.append(f'| {road} | {"输出位置" if delay==0 else "p−4中心位置"} | {a["frame_ids"][0]}–{a["frame_ids"][-1]} | {b["frame_ids"][0]}–{b["frame_ids"][-1]} | {np.mean([r["mae"] for r in ar]):.3f}° | {np.mean([r["mae"] for r in br]):.3f}° |')
    lines+=['','100帧低速覆盖30.888m，高速85.8m。全段改善包含所见场景和速度变化；共同区间的采样位置、帧数及滤波历史仍不同，不能全部归因为速度，不能把同帧号当同物理位置。','',
      '## 当前能力与下一步出口','',
      '本轮若全部过线，可把已登记两道路条件冻结为稳定纯平移水平航向回归基线。说明当前连续MT/MSTd模型在这张AirSim地图、当前相机/高度/帧率、所测速度和五个离散航向上有可复现能力；不是跨地图/真实世界普遍通过，不代表±20°边界或连续航向全范围已测全。不同路线的误差差异是泛化表现，不是修改收益。',
      '不再为本条件继续堆叠方向训练、WTA或反馈。下一开发测试范围转为旋转干扰：先设计固定相机坐标平移航向、叠加已知相机旋转率的单因素刺激，并保留纯平移及纯旋转对照；冻结现模型先测，确认失败形态后再决定旋转补偿或多模式模板。±7/15°固定视角不等于已测左转/右转，不在此报告宣称抗旋转通过。',
      '局部光流真值尚未认证，不能从航向误差反推每个MT向量正确。原困难地面失败仍保留，V1信息/读出泛化的根因分岔没有因本成功被排除。当前仍是连续MT，不是全脉冲闭环、速度估计、完整六自由度自运动或SLAM位姿前端。','']
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),constrained_layout=True);x=np.arange(5)
    for j,(name,col) in enumerate([('180_10p8','#8da4bd'),('180_30','#d85f50'),('090_30','#55a48b')]):
        axes[0].bar(x+(j-1)*.25,[select(name,c)['mae'] for c in HEADS],.25,label=name,color=col)
    axes[0].set_xticks(x,[-15,-7,0,7,15]);axes[0].set_xlabel('GT heading / deg');axes[0].set_ylabel('All-candidate MAE / deg');axes[0].legend()
    for name,col in [('180_30','#d85f50'),('090_30','#55a48b')]:axes[1].plot([-15,-7,0,7,15],[select(name,c)['bias'] for c in HEADS],'o-',label=name,color=col)
    axes[1].axhline(0,color='gray',lw=1);axes[1].set_xlabel('GT heading / deg');axes[1].set_ylabel('Mean signed error / deg');axes[1].legend()
    for ax in axes:ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    fig.suptitle('Same frozen model / two roads, two speeds / stable frames20..99');fig.savefig(out/'translation_matrix.png',dpi=170);plt.close(fig)
    lines+=['![两道路速度与偏差比较](translation_matrix.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(__file__,out/'analysis_snapshot.py')
    newrun=ROOT/RUNS['180_30'];index=ROOT/'experiments/registry.csv'
    with index.open(encoding='utf-8-sig',newline='') as f:known={r['id'] for r in csv.DictReader(f)}
    if newrun.name not in known:register_run(newrun,load(newrun/'artifact.json'))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[Path(v).name for v in RUNS.values()],stimulus_ids=[],input_paths=list(RUNS.values()),input_sha256=file_sha256(newrun/'plan.json'),notes='Two same-map roads x two nominal speeds, frozen model; prospective road18030kmh per-heading acceptance and actual-pose common-segment sensitivity. No model changes.'))
    print('OUTPUT',out,flush=True);print(json.dumps(dict(aggregate=aggregate,acceptance=acceptance,rejects=rejects),indent=2))

if __name__=='__main__':main()
