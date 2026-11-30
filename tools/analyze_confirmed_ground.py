import sys,argparse,csv,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from run_residual_entry_controls import load
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256
from mstd.v1_recording import dump_json
def main():
    p=argparse.ArgumentParser();p.add_argument('--local',required=True);p.add_argument('--partition',required=True);args=p.parse_args();local=ROOT/args.local;part=ROOT/args.partition
    assert load(local/'completion.json')['complete'] and load(part/'completion.json')['complete'];s=load(local/'summary.json');t=load(part/'summary.json');a=np.load(local/'matched_positions.npz')['values'];controls=load(local/'independent_decoder_controls.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__confirmed_ground_localization__v01';out.mkdir(parents=True,exist_ok=False);extra=[]
    for ci,row in enumerate(s):
        v=a[a[:,0]==ci];wrong=v[:,14]>22.5;recover=wrong&(v[:,20]<=22.5);img=(v[:,23]<=10)&(v[:,26]<=10);e=dict(heading=row['heading'],samples=len(v),MT_wrong=int(wrong.sum()),constraint_patch_correct_on_MT_wrong=int(recover.sum()),fraction_of_MT_wrong_recovered=float(recover.sum()/max(wrong.sum(),1)),both_image_good=int(img.sum()),MT_wrong_on_image_good=int((img&wrong).sum()),image_good_MT_wrong_and_patch_correct=int((img&wrong&(v[:,20]<=22.5)).sum()),displacement={f'{lo}_to_{hi}':dict(n=int(((v[:,6]>=lo)&(v[:,6]<hi)).sum()),mean_image_y=float(v[(v[:,6]>=lo)&(v[:,6]<hi),3].mean())) for lo,hi in [(0,1),(1,2),(2,4)]});extra.append(e)
    dump_json(out/'matched_local_summary.json',s);dump_json(out/'partition_summary.json',t);dump_json(out/'information_subsets.json',extra);shutil.copy2(local/'independent_decoder_controls.json',out/'independent_decoder_controls.json')
    lines=['# 已确认失败的三个地面场景：限定定位结果','',
      '范围：seed13001、80×80/50ms、3m/s、−7°/0°/+7°；只复用同源V1/图像/无门控MT记录。未训练新权重，未改变生产模型，未重跑KITTI。先前全地面GT替换已建立方向纠正→航向恢复的因果关系，本轮只细化空间位置和可解码信息。','',
      '## 同位置与同时间窗','',
      '三个条件各49600个像素×时间样本，共同评分位置包括有效地面内部、图像边界和场景边界。V1为处理帧p的保存响应，中心p−4，输入窗口p−8..p。图像参照在同一9帧窗口取8组相邻估计的逐像素中位数，Farneback取当前锚定的负反向流；此特定固定姿态匀速地面Eulerian流场稳态，不能将此对齐方式直接用于旋转或一般视频。','',
      '完整几何分母、MT证据≥0.02的输出子集、左右GT方向、边界、位移和图像参照较准子集分别保存。图像好/坏与解码正确/错误仅用于离线诊断，不用这些掩码决定实际输出。完整分母的误差与此前只统计有足够输出证据的误差不可混为一项。','',
      '## 独立V1解码是否能直接替换当前方向读出','',
      f'固定数学约束解码无训练：独立随机纹理seed51001、8方向×1/2像素/帧共16项，中心解码最差条件MAE{max(c["center_mae"] for c in controls):.2f}°，9×9约束解码最差{max(c["patch9_mae"] for c in controls):.2f}°。纹理控制使用共同内部12px、观测角点比≥0.02/对比度≥5位置，独立于地面GT及错误筛选。它通过平移自检不等于适用于透视非均匀流。','',
      '| 航向 | 当前MT MAE（全几何点） | V1中心约束 | V1邻域约束 | 图像LK9 | 图像FB9 |',
      '|---|---:|---:|---:|---:|---:|']
    for row in s:
        m=row['groups']['all']['methods'];lines.append('| '+str(row['heading'])+'° | '+' | '.join(f'{m[k]["mae"]:.2f}°' for k in ['current_MT','V1_constraint_center','V1_constraint_patch9','image_LK9','image_FB9'])+' |')
    lines+=['','不能由诊断解码整体失败证明V1已丢失信息；图像方法也不稳定，不能作为图像无信息的证据，更不能拿它们的箭头直接替代真值。','']
    for e in extra:lines.append(f'- {e["heading"]}°：当前MT错误{e["MT_wrong"]}个样本，其中V1邻域约束正确{e["constraint_patch_correct_on_MT_wrong"]}个（{100*e["fraction_of_MT_wrong_recovered"]:.1f}%）。这部分位置存在可解码信息；其余位置原因尚未确定，不能将全部地面归为同一种原因。')
    lines+=['','## 哪些区域方向纠正真正影响航向','',
      '同一无门控+旧权重MSTd，背景/幅度/支持/证据不变，仅在预定义子区离线替换方向。每行候选MAE覆盖全部20个评分帧；括号为正式有效帧/20。单区干预会破坏/改变区域之间原有抵消，不能把各区收益相加或从全局均值推因果。','',
      '| 替换区域 | −7° | 0° | +7° |','|---|---|---|---|']
    names={'actual':'不替换','all_ground':'全部GT定义地面','left_image':'图像左半幅地面','right_image':'图像右半幅地面','image_border':'图像边界6px地面','internal_boundary':'场景内部边界4px地面','ground_interior':'其余有效地面内部','disp_lt1':'位移<1像素/帧地面','disp_1to2':'位移1–2像素/帧地面','disp_ge2':'位移≥2像素/帧地面'}
    for key,label in names.items():lines.append('| '+label+' | '+' | '.join(f'{r["branches"][key]["candidate_mae_deg"]:.3f}° ({r["branches"][key]["valid_frames"]})' for r in t)+' |')
    lines+=['','## 本轮决定','',
      '1. 图像边界替换收益很小，主要失败不能仅归咎边界。纠正地面内部使−7°/0°误差6.17/5.17→0.67/1.07°，有效18/20；把内部作为下一次读出修正的首要目标有直接依据，仍须同时验收边界和完整支持。',
      '2. 只纠正左半幅反而增大三组误差，不能把“修正一侧”或“增加水平斜率”当作充分目标。必须联合保持完整场左右关系；这不证明左侧正确方向有害，而是说明局部修正与未纠正区域存在非线性交互/误差抵消。',
      '3. 现有输入中位移<1像素/帧的地面仍参与投票；只纠正这一区域，−7°/0°误差降至1.55/1.43°。这是既有失败场景内部的空间区间归因，不是新增低车速测试。不能在后续评分中直接删掉这部分位置来提高指标。',
      '4. 固定V1约束在部分当前MT错误点读对，支持“读出仍有改进空间”在这些位置成立；但它整体更差，V1编码不足/透视局部恒定流近似不成立/读出泛化不足仍未完全分开。下一轮不得据此先改V1或直接替换为物理约束解码。',
      '下一次若开发：只改V1→MT读出，重点在独立训练的透视地面内部完整方向与左右关系；其余模块冻结。不使用实际推理GT掩码。联合交付地面三航向误差/有效率及原纹理、随机点、静止回归；若完整航向未改善，不以局部均值降低宣称通过。本轮尚未产生可部署精度改进。','']
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    selected=['actual','all_ground','ground_interior','left_image','right_image','disp_lt1'];fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for ax,metric in zip(axes,['candidate_mae_deg','valid_frames']):
        for off,row,col in zip([-.25,0,.25],t,['#637ea4','#df8c40','#559b81']):ax.bar(np.arange(len(selected))+off,[row['branches'][k][metric] for k in selected],.24,label=f'{row["heading"]:+d} deg',color=col)
        ax.set_xticks(np.arange(len(selected)),['actual','all GT','interior GT','left GT','right GT','disp<1 GT'],rotation=25);ax.set_ylabel('All-frame candidate MAE / deg' if metric=='candidate_mae_deg' else 'Formal valid frames /20');ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    axes[0].legend();fig.suptitle('OFFLINE region interventions: same MT amplitudes, weights, background and MSTd');fig.savefig(out/'region_interventions.png',dpi=150);plt.close(fig);lines+=['![限定分区因果对照](region_interventions.png)'];(out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');shutil.copy2(__file__,out/'analysis_snapshot.py');register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[local.name,part.name],stimulus_ids=[],input_paths=[args.local,args.partition],input_sha256=file_sha256(local/'matched_positions.npz'),notes='Matched fixed-ground V1 decoding and spatial causal interventions; partial retained-information evidence, no V1-loss proof, no production changes.'));print('OUTPUT',out,extra,flush=True)
if __name__=='__main__':main()
