"""Frozen cross-route comparison, no fitting or recalibration."""
import sys,csv,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_airsim_baseline import load,read_rows,score
from run_mt_spatial_controls import register_run
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
RUNS={'road180':'experiments/validation/20261126_150631_862__airsim_road180_baseline_320x96_f000600__py_rate_cuda__r01','road090':'experiments/validation/20261126_191253_671__airsim_road090_baseline_320x96_f000600__py_rate_cuda__r01'}
def main():
    plans={k:load(ROOT/v/'plan.json') for k,v in RUNS.items()};assert plans['road180']['frozen_weights']==plans['road090']['frozen_weights'];assert plans['road180']['source_hashes']==plans['road090']['source_hashes'];assert plans['road180']['intrinsics']==plans['road090']['intrinsics'];items={};allrows=[]
    for road,relative in RUNS.items():
        run=ROOT/relative;assert load(run/'completion.json')['complete'];plan=plans[road];bundle=ROOT/plan['bundle'];result=[]
        for c in plan['cases']:
            folder=run/c['name'];cfg=load(folder/'model_config.json');other=load(ROOT/RUNS['road180']/c['name']/'model_config.json')
            for key in ['frame_ms','intrinsics','backend','device','mt_backend','mt_direction_readout','heading_weighting','mstd_dynamics','mstd_validity','mstd_readout','layers','monitors']:assert cfg[key]==other[key],key
            rr=read_rows(folder/'estimates.jsonl');tt=read_rows(bundle/c['truth']);m=score(rr,tt,c['phase']=='static');pred=np.array([r['candidate_alpha_x_deg'] for r in rr]);gt=np.array([t['expected_heading_deg'] if t['expected_heading_deg'] is not None else np.nan for t in tt]);error=(pred-gt)[20:];moving=c['phase']!='static'
            row=dict(road=road,case=c['name'],heading=c['heading_deg'],static=not moving,**m,bias=float(error.mean()) if moving else None,max_error=float(np.abs(error).max()) if moving else None,over3=int((np.abs(error)>3).sum()) if moving else None,over5=int((np.abs(error)>5).sum()) if moving else None,boundary_candidates=int((np.abs(pred[20:])>=19.999).sum()),sign_correct=float((pred[20:]*gt[20:]>0).mean()) if moving and abs(c['heading_deg'])>1 else None);result.append(row);allrows.append(row)
        items[road]=result
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/f'{stamp}__road180_road090_frozen_comparison__v01';out.mkdir(parents=True,exist_ok=False);dump_json(out/'per_condition.json',allrows)
    with (out/'per_condition.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=sorted(set().union(*(r.keys() for r in allrows)));w=csv.DictWriter(f,fields);w.writeheader();w.writerows(allrows)
    aggregate={}
    for road,rows in items.items():
        moving=[r for r in rows if not r['static']];static=[r for r in rows if r['static']];aggregate[road]=dict(MAE=float(np.mean([r['candidate_mae_deg'] for r in moving])),bias=float(np.mean([r['bias'] for r in moving])),valid=sum(r['valid_frames'] for r in moving),frames=400,static_false=sum(r['static_false_publications_all'] for r in static),static_frames=100,frames_over3=sum(r['over3'] for r in moving),frames_over5=sum(r['over5'] for r in moving),max_error=max(r['max_error'] for r in moving))
    dump_json(out/'aggregate.json',aggregate);dump_json(out/'verification.json',dict(source_hashes_equal=True,frozen_weight_hashes_equal=True,model_parameters_equal=True,intrinsics_equal=True,cadence_ms=104,scored_frames=[20,99],local_GT_certified=False,not_independent_maps=True))
    lines=['# road180与road090：同一冻结模型的跨路线对照','',
      '两个运行源码哈希、冻结权重、模型层、MT后端、门控/可靠性/MSTd设置、320×96内参、104ms间隔完全一致。每段100帧，固定前20帧预热，后80评分。没有训练、调阈值或做偏差校正。','',
      '| 航向 | road180 MAE | road090 MAE | road180 P95 | road090 P95 | 正式有效帧：两路线 |','|---|---:|---:|---:|---:|---|']
    old={r['case']:r for r in items['road180']};new={r['case']:r for r in items['road090']}
    for name in ['heading_m015','heading_m007','heading_p000','heading_p007','heading_p015']:
        a,b=old[name],new[name];lines.append(f'| {a["heading"]:+d}° | {a["candidate_mae_deg"]:.3f}° | {b["candidate_mae_deg"]:.3f}° | {a["candidate_p95_deg"]:.3f}° | {b["candidate_p95_deg"]:.3f}° | {a["valid_frames"]}/80；{b["valid_frames"]}/80 |')
    lines+=['','候选和正式MAE相同，因为两路线所有运动评分帧均有效；没有通过多拒绝困难帧改善平均数。','']
    for road,a in aggregate.items():lines.append(f'- {road}：五条件等权MAE {a["MAE"]:.3f}°；平均带符号偏差{a["bias"]:+.3f}°；有效{a["valid"]}/400；静止误发布{a["static_false"]}/100；>3° {a["frames_over3"]}帧、>5° {a["frames_over5"]}帧，最大误差{a["max_error"]:.3f}°。')
    lines+=['','## 当前结论','',
      '第二路线六条件复现了第一路线的低误差、完整发布和静止拒绝，支持现有冻结模型在这两条同地图道路、当前高度/速度/相机条件下的稳定纯平移水平航向能力。不能归因于恒输出0°：±7/±15°均应对照恒0°的7/15°误差；0°条件恒0°仍是更强参照。',
      'road090更低的误差是场景差异下的表现，不是模型更新收益；两个路线不能当独立地图/真实世界泛化，连续帧也不是独立统计样本。未预登记通用最终应用标准，不写成完整自运动/SLAM验收。',
      '已有程序地面失败和V1/读出根因未定结论保留。本轮成功不证明每个局部MT向量正确、不证明旧输入有错，也不证明V1或读出普遍没有问题。局部GT未认证，光流参考不等于真值。',
      '下一步优先冻结模型、单独扩展速度至约8.33m/s（30km/h），保留静止与五航向。104ms和100帧保持时路径变为约85.8米，必须先探查新长度，不能沿用仅验证30.888米的安全/几何结论。若要同时改高度、帧率或视场应另设条件，不混入速度对照。随后再开展旋转干扰测试；当前±7/15°是相机固定朝向下平移，非左转/右转。','']
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True);heads=[-15,-7,0,7,15];names=['heading_m015','heading_m007','heading_p000','heading_p007','heading_p015'];x=np.arange(5)
    for off,road,col in [(-.18,'road180','#637ea4'),(.18,'road090','#df8c40')]:
        d={r['case']:r for r in items[road]};axes[0].bar(x+off,[d[n]['candidate_mae_deg'] for n in names],.36,label=road,color=col);axes[1].plot(heads,[d[n]['bias'] for n in names],'o-',label=road,color=col)
    axes[0].set_xticks(x,heads);axes[0].set_ylabel('All-frame heading MAE / deg');axes[1].axhline(0,color='gray',lw=1);axes[1].set_ylabel('Mean signed heading error / deg')
    for ax in axes:ax.set_xlabel('GT heading / deg');ax.legend();ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    fig.suptitle('Same frozen model: two routes / same map, speed3m/s, height1.6m, 320x96 /104ms');fig.savefig(out/'cross_route.png',dpi=170);plt.close(fig);lines+=['![跨路线误差与偏差](cross_route.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(__file__,out/'analysis_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[Path(v).name for v in RUNS.values()],stimulus_ids=[],input_paths=list(RUNS.values()),input_sha256=file_sha256(ROOT/RUNS['road090']/'plan.json'),notes='Two-route frozen-source/weights/parameters comparison; no recalibration, local flow GT uncertified, not cross-map acceptance.'));print('OUTPUT',out,aggregate,flush=True)
if __name__=='__main__':main()
