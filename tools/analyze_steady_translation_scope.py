"""Tables and applicability limits of a frozen scope run, never parameter tuning."""
import argparse,sys,json,shutil,csv
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
from run_residual_entry_controls import load,read_rows
from run_mt_spatial_controls import register_run

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--view-version',default='v01');args=ap.parse_args();run=Path(args.run);run=run if run.is_absolute() else ROOT/run
    assert load(run/'completion.json')['complete'];plan=load(run/'plan.json');summary=load(run/'summary.json')
    assert all(file_sha256(ROOT/p)==s for p,s in plan['frozen_files'].items())
    for c in plan['cases']:assert file_sha256(ROOT/c['stimulus'])==c['stimulus_sha256']
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__steady_scope_{plan["suite"]}__{args.view_version}';out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for s in summary:
        c=s['case'];m=s['stable']['integrated'];n=s['stable']['native_vote'];ideal=s['stable']['ideal_radial_diagnostic'];loc=s['local_full'];screen=s['screen']
        folder=run/c['name'];actual=read_rows(folder/'estimates.jsonl');assert len(actual)==40 and [v['frame'] for v in actual]==list(range(40))
        assert all(v['alpha_x_deg'] is None for v in actual if not v['bearing_valid'])
        data=np.load(folder/'local_samples.npz')['values'];valid=np.isfinite(data).all();assert valid
        norm=data[:,4];extra=dict(zero_direction_fraction=float((norm<=1e-12).mean()) if len(norm) else None,weak_nonzero_fraction=float(((norm>1e-12)&(norm<.02)).mean()) if len(norm) else None)
        row=dict(case=c['name'],scene=c['scene'],seed=c['seed'],speed_mps=c['speed_mps'],heading_deg=c['heading_deg'],static=c['static'],candidate_mae=m['candidate_mae_deg'],formal_mae=m['formal_mae_deg'],valid_frames=m['valid_frames'],evaluation_frames=m['frames'],native_candidate_mae=n['candidate_mae_deg'],radial_candidate_mae=ideal['candidate_mae_deg'],radial_valid_frames=ideal['valid_frames'],local_mae=loc['direction_mae_deg'],local_coverage=loc['coverage'],horizontal_slope=loc['horizontal_slope'],horizontal_bias=loc['horizontal_bias'],left_sign=loc['left_sign_accuracy'],right_sign=loc['right_sign_accuracy'],dense_undefined_vote_mass=s['mean_vote_mass_outside_dense_truth'],reliability_auc=(s['reliability_vs_new_direction'] or {}).get('auc_predict_error_le22p5'),**extra,**screen)
        rows.append(row)
    dump_json(out/'per_condition.json',rows);dump_json(out/'full_metrics.json',summary)
    with (out/'per_condition.csv').open('x',newline='',encoding='utf-8-sig') as f:
        fields=sorted(set().union(*(v.keys() for v in rows)));w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    fmt=lambda x:'—' if x is None else f'{x:.2f}'
    lines=['# 冻结模型的低旋转平移基础范围筛查','',f'运行：{run.name}。输入为已有80×80/50ms真实渲染图像DAT，零旋转、持续纯平移。所有实际正常模型运行完成后才计算局部真值和诊断分支，不用真值选择实际输出。参数/权重与数据哈希检查通过。','',
    '**适用范围说明：** pilot仅seed13001、3m/s、平面/地面/点场景×−7°/0°/+7°及三静态；speed再扩至1.5/3/6m/s。单种子不证明跨纹理普遍泛化。此输入曾在早期模型中观察过，虽不参与当前权重训练，也不能称项目层面全新盲测。','',
    '前20帧为固定预热；主评分20–39帧。MT中心延迟按4帧对齐解析局部运动。局部覆盖分母为全部几何可评分位置，包含边界；点场景只以几何排除重叠点，双线性采样模型。位移分组、边界/内部区域、门控缺失均单列，不通过删掉困难位置改善结果。','',
    '## 逐条件结果','', '| 场景 | 航向/° | 速度m/s | 原模长→集成候选MAE/° | 正式MAE/° | 有效帧 | 理想径向MAE/° | 局部方向MAE/° | 局部覆盖 | 水平展开斜率 |','|---|---:|---:|---:|---:|---|---:|---:|---:|---:|']
    for v in rows:
        if v['static']:continue
        lines.append(f'| {v["scene"]} | {v["heading_deg"]} | {v["speed_mps"]} | {fmt(v["native_candidate_mae"])}→{fmt(v["candidate_mae"])} | {fmt(v["formal_mae"])} | {v["valid_frames"]}/20 | {fmt(v["radial_candidate_mae"])} | {fmt(v["local_mae"])} | {100*v["local_coverage"]:.1f}% | {fmt(v["horizontal_slope"])} |')
    moving=[s for s in rows if not s['static']];statics=[s for s in summary if s['case']['static']]
    lines+=['', '## 怎样判读','',
    f'本轮预登记筛查：局部22.5°/95%覆盖，航向95%覆盖及同幅度全支持理想径向对照+1°；它们分别记录，不能用“联合未通过”否定已经呈现的航向收益。本轮航向筛查通过{sum(v["heading_screen"] for v in moving)}/{len(moving)}，局部筛查通过{sum(v["local_screen"] for v in moving)}/{len(moving)}。这些是开发筛查参考，不是完整应用验收，也不追溯改写旧实验结论。',
    '理想径向分支保留实际权重、模长、支持和时间，只在诊断时把方向改为理想径向；前5帧保持实际场。它也修正了没有局部真值的背景，因此属于结构上界，不能等同之前只替换GT定义区的对照，更不能证明那些背景位置的图像包含可用信息。',
    '局部误差仅对有≥0.02实际方向证据的位置定义，缺失位置用覆盖率和正确且有输出比例反映，不当0°误差。水平展开斜率约1表示水平分量整体保留、接近0表示压缩，但不能单看一个斜率或一致性就宣布航向正确。',
    '旧可靠性概率对新版局部误差的AUC用于检查迁移排序能力，不用它调参或选择评分区域；无局部真值区域的投票占比也不能直接解释为错误比例。', '',
    '## 静态与真实验证缺口','']
    for s in statics:lines.append(f'- {s["case"]["scene"]}静态：全40帧误发布{s["all_frames"]["integrated"]["static_false_publications"]}次。')
    lines+=['','本轮是受控合成实验。已有KITTI01/04/08仍主要为近零平移航向，真实非零水平航向、垂直方向、旋转干扰、速度/尺度和位姿不在本轮通过范围。仍需单独登记缺口，不把合成通过外推为真实通过。','',
    '当前不训练、不改反馈/竞争/门槛。先据本表定位覆盖、方向结构、投票或模板诊断差异，后续一次只修改有证据的模块，保留成功/失败回归，再在训练独立场景冻结验收。']
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    scenes=['plane','ground','cloud'];heads=[-7,0,7]
    for ax,key,title in zip(axes,['candidate_mae','local_mae','local_coverage'],['Heading candidate MAE / deg','Local direction MAE / deg','Local output coverage / %']):
        values=np.full((3,3),np.nan)
        for row in rows:
            if not row['static'] and row['speed_mps']==3:values[scenes.index(row['scene']),heads.index(row['heading_deg'])]=row[key]*(100 if key=='local_coverage' else 1)
        im=ax.imshow(values,cmap='viridis' if key=='local_coverage' else 'magma',aspect='auto');fig.colorbar(im,ax=ax,shrink=.65);ax.set_xticks(range(3),heads);ax.set_yticks(range(3),scenes);ax.set_xlabel('GT translation heading / deg');ax.set_title(title,fontsize=10)
        for y in range(3):
            for x in range(3):
                rgb=im.cmap(im.norm(values[y,x]))[:3];bright=np.dot(rgb,[.299,.587,.114])>.6
                ax.text(x,y,f'{values[y,x]:.1f}',ha='center',va='center',color='black' if bright else 'white')
    fig.suptitle('Frozen integrated model, seed13001, speed3 m/s: separate heading and local support')
    fig.savefig(out/'scope_matrix_speed3.png',dpi=170);plt.close(fig)
    lines+=['','![固定速度跨场景矩阵](scope_matrix_speed3.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    shutil.copy2(__file__,out/'analysis_source.py')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[run.name],stimulus_ids=[Path(plan['cases'][0]['stimulus']).parent.name],input_paths=[run.relative_to(ROOT).as_posix()],input_sha256=file_sha256(run/'summary.json'),notes='Frozen pure-translation scope matrix: full local coverage/geometry, actual heading and native-vote/radial diagnostics, all regions and displacement bins; limited seed/scope, no training or real-world certification.'))
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
