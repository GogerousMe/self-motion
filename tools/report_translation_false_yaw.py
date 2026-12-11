"""Report post-failure diagnosis without converting it into an acceptance result."""
import json,sys,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from relative_yaw_acceptance import load,verify_freeze
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def main():
    p=Path(sys.argv[1]).resolve();synthetic=Path(sys.argv[2]).resolve();p.relative_to(ROOT);synthetic.relative_to(ROOT);assert load(p/'completion.json')['complete'] and load(synthetic/'completion.json')['complete'];rows=load(p/'geometry_stages.json');acc=load(p/'accumulation.json');controls=load(synthetic/'results.json');parent=ROOT/load(p/'plan.json')['parent'];stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__translation_false_yaw_diagnosis__v01');out.mkdir(exist_ok=False)
    lines=['# 纯平移伪旋转：局部估计、累计与几何求解诊断','','本批已进入开发诊断；首次独立验收失败结论及所有原始结果保持不变。本轮没有开发候选，没有按纯平移标签将推理结果置零，也没有修改阈值。先对两组纯平移全部96个完整窗口追踪，再检查混合条件的共同端点和3个最大误差有效窗口（属于事后探索性选择，不能当作整段统计）。','','## 先排除累计记账问题','','两组纯平移的4种起点均有24个有效、不重叠区间，无缺块。逐块真实偏航之和与直接起止真实偏航之差小于2e−14°；没有重复累加滑动窗口、没有跨缺口补零。实际累计的偏差来自估计增量，不是这类记账错误。','','| 条件 | 起点 | 初解累计误差 | 精化后累计误差 | 同号比例 | 去掉最大1项后的数值（仅诊断） | 去掉最大3项后的数值（仅诊断） |','|---|---|---|---|---|---|---|']
    for a in acc:
        if not a['case'].startswith('translation_'):continue
        by={r['endpoint']:r for r in rows if r['case']==a['case']};initial=sum(by[i]['signed_error_initial_deg'] for i in range(a['anchor']+4,100,4))
        lines.append(f"| {a['case']} | {a['anchor']} | {initial:.5f}° | {a['end_error_deg']:.5f}° | {a['same_sign_fraction']:.1%} | {a['sum_without_largest_one_DIAGNOSTIC_deg']:.5f}° | {a['sum_without_largest_three_DIAGNOSTIC_deg']:.5f}° |")
    lines+=['','删项仅用于分辨误差来源，绝不是允许删除坏帧的新性能指标。协议要求完整链，删项仍不能算通过。+11°纯平移起点1的末端误差−0.58605°，去掉最大3项仍约−0.23517°，说明不能仅归因于一两个尖峰；但不同起点的误差正负不同，不能直接减去一个统一常数偏置。','','## 伪旋转出现在哪个阶段','','两组纯平移全部192个完整窗口均选择essential模型，没有误选rotation_only或near_static。初解已经含有非零偏航，后续非线性精化总体改善，但个别窗口恶化。诊断逐帧复现了保存的最终角度和有效性，角度差小于1e−9°。','','| 条件 | 完整窗口 | 初解角MAE | 精化后角MAE | 精化后绝对误差更大的窗口 |','|---|---|---|---|---|']
    for name in ['translation_hm011','translation_hp011']:
        rr=[r for r in rows if r['case']==name];ma=lambda key:np.mean([abs(r[key]) for r in rr]);lines.append(f"| {name} | {len(rr)} | {ma('signed_error_initial_deg'):.5f}° | {ma('signed_error_final_deg'):.5f}° | {sum(abs(r['signed_error_final_deg'])>abs(r['signed_error_initial_deg']) for r in rr)} |")
    lines+=['','下表聚焦+11°纯平移的3次伪旋转端点。真实角增量均约0°，0.3°/s对应0.1248°角增量。','','| 端点 | 跟踪点/网格 | 初解角度 | 精化角度 | 初解→最终极线残差中位数 | 真值位姿极线残差中位数 |','|---|---|---|---|---|---|']
    for r in rows:
        if r['case']=='translation_hp011' and r['endpoint'] in [6,21,23]:lines.append(f"| {r['endpoint']} | {r['tracks']}/{r['grid_cells']} | {r['yaw_initial_deg']:.5f}° | {r['yaw_final_deg']:.5f}° | {r['initial_sampson_median_px']:.3f}→{r['final_sampson_median_px']:.3f}px | {r['pose_gt_sampson_median_inliers_px']:.3f}px |")
    lines+=['','第21帧初解约−0.09165°，精化后−0.16620°，越过伪旋转线，但几何残差中位数从0.313px降至0.254px。说明更低几何代价不必然意味着偏航更准确。另两次在初解中就已越线。不能因此简单禁用精化：它改善了大部分窗口。','', '真值极线残差并非处处为零，说明对应点、标定和理想刚体成像模型之间仍有不一致；仅凭本诊断不能唯一归因于跟踪错误。GT只在初解/精化输出形成后用于残差比较。','','## 已知对应点的几何受控实验','','不使用图像跟踪，直接用已知针孔投影生成真实偏航0°的对应点；原几何求解、模型选择和验收条件不变。4种深度结构、2种平移方向、3种噪声、2种异常点比例、4种子，共192组。下表为无异常点的结果，每格8组；真值未送入求解器。','','| 深度结构 | 端点噪声标准差 | 有效/8 | 角误差MAE | 最大角误差 |','|---|---|---|---|---|']
    for shape in ['frontoparallel_plane','slanted_plane','nonplanar','two_depth_layers']:
        for noise in [0,.15,.3]:
            rr=[r for r in controls if r['shape']==shape and r['noise_std_px']==noise and r['outlier_fraction']==0];valid=[r for r in rr if r['valid']];errors=[abs(r['yaw_delta_deg']) for r in valid];lines.append(f"| {shape} | {noise}px | {len(valid)}/8 | {np.mean(errors):.5f}° | {max(errors):.5f}° |")
    lines+=['','无噪声单平面仍出现被接受的错误旋转，证明几何求解/可接受性检查存在独立于跟踪误差的失败机制。非共面和双深度层无噪声结果接近数值零。但这并不能证明真实AirSim点集全部共面，也不是所有视觉方法都无法区分平移和旋转的证明。','','## 混合运动与区间缺失','','混合条件的抽查中，也存在初解误差和精化后误差；不同窗口精化作用不同。抽样是故障定位，不能用它评价候选整体收益。混合条件的全部已知缺失如下：','','| 条件 | 端点 | 原拒绝原因 | 跟踪点 | 网格 |','|---|---|---|---|---|']
    for name in dict.fromkeys(r['case'] for r in rows if not r['pure_translation']):
        for r in load(parent/(name+'__observations.json'))[4:]:
            if not r['valid']:lines.append(f"| {name} | {r['frame']} | {r.get('reason')} | {r.get('tracks')} | {r.get('grid_cells')} |")
    lines+=['','## 已确认结论与下一步','','1. 局部估计错误和小偏差累计同时存在，累计实现不是本轮纯平移漂移的主要记账原因。','2. 伪旋转已在几何初解中出现；精化总体有益，但低残差不能单独保证旋转正确。','3. 已确认的单平面几何控制失败机制，需要先验证是否与真实窗口的几何结构有关。下一步应做真实对应点的平面支持/模型歧义诊断，并用合成平面与非平面对照核对；不能按纯平移标签输出0，也不能仅因拟合单应模型就输出0。','4. 跟踪误差、标定/成像不一致、场景结构各自的真实贡献尚未完全分清，暂不开发或推广新的候选。若后续有针对性修改，须全条件回归并保护已通过的静止/纯旋转，再留新数据独立验收。','', '原独立验收结论未改，原平移补偿开发基线也未改。','','![纯平移初解与精化](pure_translation_stages.png)']
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for col,name in enumerate(['translation_hm011','translation_hp011']):
        rr=[r for r in rows if r['case']==name];x=[r['endpoint'] for r in rr];axes[0,col].plot(x,[r['signed_error_initial_deg'] for r in rr],label='essential initial');axes[0,col].plot(x,[r['signed_error_final_deg'] for r in rr],label='after refine');axes[0,col].axhline(.1248,color='gray',ls='--');axes[0,col].axhline(-.1248,color='gray',ls='--');axes[0,col].set_title(name);axes[0,col].set_ylabel('signed angle error deg')
        by={r['endpoint']:r for r in rr}
        for anchor in range(4):
            ids=list(range(anchor+4,100,4));axes[1,col].plot(ids,np.cumsum([by[i]['signed_error_final_deg'] for i in ids]),label=f'anchor {anchor}')
        axes[1,col].axhline(.15564481865,color='gray',ls='--');axes[1,col].axhline(-.15564481865,color='gray',ls='--');axes[1,col].set_ylabel('nonoverlap sum error deg')
        for ax in axes[:,col]:ax.set_xlabel('endpoint frame');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(out/'pure_translation_stages.png',dpi=150);plt.close(fig);(out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    for f in ['geometry_stages.json','accumulation.json','observer_source_hashes.json','plan.json']:shutil.copy2(p/f,out/f)
    shutil.copy2(synthetic/'results.json',out/'synthetic_controls.json');shutil.copy2(synthetic/'protocol.json',out/'synthetic_protocol.json');shutil.copy2(__file__,out/'report_snapshot.py');verify_freeze(runtime=True)
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[p.name,synthetic.name],stimulus_ids=[],input_paths=[p.relative_to(ROOT).as_posix(),synthetic.relative_to(ROOT).as_posix()],input_sha256=file_sha256(p/'geometry_stages.json'),notes='Post-acceptance DEVELOPMENT diagnosis: pure-translation local errors, bias accumulation, geometric initial/refine stages and known-correspondence controls. No candidate or changed inference.'))
    for folder in [p,synthetic,out]:(folder/'verification.json').write_text(json.dumps(dict(files_sha256={f.name:file_sha256(f) for f in folder.iterdir() if f.is_file() and f.name!='verification.json'}),indent=2),encoding='utf-8')
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
