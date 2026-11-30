"""A single predeclared ablation: disable old hard mask, change nothing else."""
import sys,json,argparse,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.simulation import simulate
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
from run_motion_rescue_controls import resolved_cfg,audit
from run_residual_entry_controls import load,read_rows
from run_steady_translation_scope import recorded
from run_mt_spatial_controls import register_run

def renamed(value):
    if isinstance(value,dict):return {('no_gate' if k=='rescue' else k):renamed(v) for k,v in value.items()}
    if isinstance(value,list):return [renamed(v) for v in value]
    return value

def report(out,items):
    lines=['# 完全关闭旧运动门控：同V1对照','',
      '同一份80×80/50ms V1记录，seed13001、3m/s、零旋转，平面/地面/点场景各−7°/0°/+7°及静态，共12组40帧。预热20帧，主评分20–39；局部固定补偿V1延迟4帧。该种子曾被观察，非全新盲测。',
      '仅移除硬掩码：不使用补回分类器、不加额外模长阈值。原模长配方、新版方向读出、可靠性概率、MSTd及有效性阈值保持不变。旧门控JSON仍保存着模长配方及可靠性特征，关闭其硬筛选不等于删除整个文件或停用其作为冻结可靠性特征的概率。完整V1与图像哈希配对核实。',
      '监视器沿用mt_legacy_vectors及mt_rescue_*名称以复用配对审计，但本实验rescue分类器关闭：added仅标识旧掩码拒绝区，probability为旧门控概率，不能解释为补回分类器结果。全部GT仅用于推理完成后的评分。','',
      '| 场景 | 航向 | 全20帧候选MAE：旧→关闭 | 正式MAE：旧→关闭 | 正式有效：旧→关闭 | 局部覆盖：旧→关闭 | 局部MAE：旧→关闭 |',
      '|---|---:|---|---|---|---|---|']
    f=lambda x:'—' if x is None else f'{x:.2f}'
    moving=[s for s in items if not s['case']['static']];statics=[s for s in items if s['case']['static']]
    for s in moving:
        c=s['case'];a,b=s['heading']['old'],s['heading']['no_gate'];x,y=s['local']['old'],s['local']['no_gate']
        lines.append(f'| {c["scene"]} | {c["heading_deg"]}° | {f(a["candidate_mae_deg"])}→{f(b["candidate_mae_deg"])}° | {f(a["formal_mae_deg"])}→{f(b["formal_mae_deg"])}° | {a["valid_frames"]}→{b["valid_frames"]}/20 | {100*x["coverage"]:.1f}→{100*y["coverage"]:.1f}% | {f(x["direction_mae_deg"])}→{f(y["direction_mae_deg"])}° |')
    agg=dict(old_candidate_mae=float(np.mean([s['heading']['old']['candidate_mae_deg'] for s in moving])),no_gate_candidate_mae=float(np.mean([s['heading']['no_gate']['candidate_mae_deg'] for s in moving])),old_valid=sum(s['heading']['old']['valid_frames'] for s in moving),no_gate_valid=sum(s['heading']['no_gate']['valid_frames'] for s in moving),moving_frames=20*len(moving),old_static_false=sum(s['all_frame_static_false_publications']['old'] for s in statics),no_gate_static_false=sum(s['all_frame_static_false_publications']['no_gate'] for s in statics),static_frames=sum(s['case']['frames'] for s in statics),old_accepted_removed=sum(s['preservation']['old_accepted_removed_pixels'] for s in items),frozen_reliability_max_delta=max(s['preservation']['frozen_reliability_max_delta'] for s in items),promoted=False)
    dump_json(out/'aggregate.json',agg)
    lines+=['','## 静止全40帧（包含预热）','']
    for s in statics:lines.append(f'- {s["case"]["scene"]}：正式误发布 {s["all_frame_static_false_publications"]["old"]}→{s["all_frame_static_false_publications"]["no_gate"]}/40；MT证据见summary的static_evidence。')
    lines+=['','## 汇总','',f'九组等条件候选平均误差 {agg["old_candidate_mae"]:.3f}→{agg["no_gate_candidate_mae"]:.3f}°；正式有效 {agg["old_valid"]}→{agg["no_gate_valid"]}/{agg["moving_frames"]}；静态误发布 {agg["old_static_false"]}→{agg["no_gate_static_false"]}/{agg["static_frames"]}。',
       '候选包含全部评分帧，正式MAE只在各自有效帧计算；共同有效帧配对结果、位移分组、方向水平展开斜率、新增正确/错误样本保留在summary.json。局部覆盖分母不随门控变化，不用GT选实际输出。',
       '本轮决定硬门控是否可以去掉，不重新训练，不调整MSTd门槛。即使无门控失败，也不等于旧门控最佳；应根据动态与静止的具体变化判断其作用。结果限于受控合成图像，不外推为KITTI或完整自运动估计通过。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--reuse-scope',default='experiments/validation/20261124_125104_875__steady_scope_pilot_80x80_f000480__py_rate_cpu__r01');p.add_argument('--plan-only',action='store_true');args=p.parse_args()
    source=ROOT/args.reuse_scope;prior=load(source/'plan.json');cases=prior['cases'];assert len(cases)==12
    frozen={f:file_sha256(ROOT/f) for f in ['configs/model_constraint_residual_reliable_v01.json','configs/readouts/constraint_residual_v01.json','configs/readouts/motion_gate_v01.json','configs/readouts/legacy_reliability_v01.json','src/mstd/v1.py','src/mstd/tensor_pipeline.py','src/mstd/heading_weighting.py']}
    for c in cases:
        assert file_sha256(ROOT/c['stimulus'])==c['stimulus_sha256']
        r=load(source/c['name']/'model_report.json');assert r['complete'] and r['frames']==40 and r['input']['stimulus_sha256']==c['stimulus_sha256']
    plan=dict(source=args.reuse_scope,cases=cases,frozen=frozen,backend=prior['backend'],device=prior['device'],motion_gate_enabled=False,rescue_enabled=False,new_training=False,GT_runtime=False)
    if args.plan_only:print(json.dumps(plan,indent=2));return
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')[:19];token='cuda' if prior['device'].startswith('cuda') else 'cpu'
    out=ROOT/'experiments/validation'/f'{stamp}__no_gate_controls_80x80_f000480__py_rate_{token}__r01';out.mkdir(parents=True,exist_ok=False);dump_json(out/'plan.json',plan);shutil.copy2(__file__,out/'runner_snapshot.py')
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='validation',status='running',parent_run_ids=[source.name],stimulus_ids=[Path(cases[0]['stimulus']).parent.name],input_paths=[args.reuse_scope],input_sha256=file_sha256(out/'plan.json'),notes='Only old hard MT mask disabled; same V1/direction/amplitude recipe/reliability/MSTd; rescue off; default unchanged.')
    result=[]
    try:
        for j,c in enumerate(cases):
            print('[case]',j+1,len(cases),c['name'],flush=True);baseline=source/c['name'];folder=out/c['name']/'no_gate'
            cfg=resolved_cfg('configs/model_constraint_residual_reliable_v01.json',c,prior['backend'],prior['device']);cfg['mt_direction_readout'].update(motion_gate_enabled=False,rescue_enabled=False);cfg['monitors'].update(v1=False,mt_motion_rescue=True);cfg['layers']['v1']=False;cfg['heading_weighting']['stimulus_path']=str(ROOT/c['stimulus']);cfg.update(input=dict(kind='v1_recording',path=str(baseline/'monitors/v1')),output=str(folder))
            simulate(cfg);s=renamed(audit(baseline,folder,c));s['branch_label']='no_gate; inherited audit filenames contain rescue but no rescue classifier runs'
            if c['static']:s['static_evidence']={k:dict(mean_all=float(np.mean([r['mt_evidence'] for r in read_rows(path/'estimates.jsonl')])),mean_stable=float(np.mean([r['mt_evidence'] for r in read_rows(path/'estimates.jsonl')][20:]))) for k,path in [('old',baseline),('no_gate',folder)]}
            dump_json(folder/'no_gate_metrics.json',s);result.append(s);dump_json(out/'summary.json',result);print('[result]',c['name'],json.dumps(s['heading']),flush=True)
        assert all(file_sha256(ROOT/f)==h for f,h in frozen.items());report(out,result);dump_json(out/'completion.json',dict(complete=True,cases=len(cases),promoted=False));artifact['status']='completed'
    except BaseException:artifact['status']='failed';raise
    finally:register_run(out,artifact)
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
