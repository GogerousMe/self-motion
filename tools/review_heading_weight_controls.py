import sys,os,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run

RUN='experiments/validation/20261119_164704_389__heading_weight_controls__py_rate_cpu__r01'

def main():
    run=ROOT/RUN;s=load(run/'summary.json');protocol=load(run/'protocol.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'outputs/comparisons/localization'/f'{stamp}__heading_weight_controls__v01';out.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    branches=['new_native_gated','new_equal_gated','new_reference_gated'];labels=['Current norm weights','Equal voting weights','Old strength, diagnostic']
    names=['r1_cloud_zero','r1_cloud_right7','r1_cloud_left7','kitti04'];colors=['#37669c','#009688','#d69535']
    fig,ax=plt.subplots(figsize=(11,4.7),layout='constrained');x=np.arange(4)
    for j,(branch,label,color) in enumerate(zip(branches,labels,colors)):
        bars=ax.bar(x+(j-1)*.24,[s[n]['branches'][branch]['candidate_mae_deg'] for n in names],width=.23,label=label,color=color)
        ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
    ax.set_xticks(x,['Cloud 0 deg','Cloud +7 deg','Cloud -7 deg','KITTI04']);ax.set_ylabel('Candidate MAE (deg), same 60 frames')
    ax.set_ylim(0,3.8);ax.grid(axis='y',alpha=.2);ax.legend(loc='upper left',fontsize=9)
    ax.set_title('Only scoring weights changed | frozen direction + gate | evidence/support identical')
    fig.savefig(out/'weighting_tradeoff.png',dpi=180);plt.close(fig)
    rows=[json.loads(x) for x in (run/'kitti04/estimates.jsonl').read_text().splitlines()][20:]
    fig,axes=plt.subplots(2,1,figsize=(12,6.4),layout='constrained',sharex=True)
    xx=[r['frame'] for r in rows];gt=[r['gt_heading_deg'] for r in rows]
    axes[0].plot(xx,gt,color='#ab8700',label='GT',lw=2)
    for b,label,color in zip(branches,labels,colors):
        predicted=[r['branches'][b]['candidate_deg'] for r in rows]
        axes[0].plot(xx,predicted,label=label,color=color)
        axes[1].plot(xx,np.abs(np.array(predicted)-gt),label=label,color=color)
    axes[0].set_ylabel('Candidate heading (deg)');axes[1].set_ylabel('Absolute error (deg)');axes[1].set_xlabel('Original input frame')
    axes[0].legend(fontsize=9);axes[0].set_title('KITTI04 full candidates; rejected frames retained')
    for a in axes:a.grid(alpha=.2)
    fig.savefig(out/'kitti04_weighting_curves.png',dpi=170);plt.close(fig)
    a=np.load(run/'kitti04/sample_fields.npz');fig,axes=plt.subplots(1,4,figsize=(15,3),layout='constrained')
    fields=['new_native_gated','new_equal_gated','new_reference_gated','support'];titles=['Current scoring weights','Equal scoring weights','Old-strength scoring weights','Original evidence/support']
    for ax,b,title in zip(axes,fields,titles):
        field=a['f049_'+b];image=np.linalg.norm(field,axis=0)
        im=ax.imshow(image,vmin=0,vmax=1,cmap='viridis');ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
        fig.colorbar(im,ax=ax,shrink=.65)
    fig.suptitle('KITTI04 frame49 | same gate and directions | normalized scoring weight is not physical evidence')
    fig.savefig(out/'weighting_maps_f049.png',dpi=170);plt.close(fig)
    lines=['# 方向与运动门控冻结：MSTd空间投票权重对照','',
'本轮完成五组固定输入、每组80帧的本机CPU重放。没有重新训练、修改方向权重、修改门控或搜索参数。原始V1/MT数据未改动，默认模型仍走原流程。','',
'## 结果与决定','',
'**等权能够改善本段KITTI04，但会损伤±7°受控点场景，不作为默认替换。**本轮支持把方向、运动证据、模板空间投票权重分开；不支持“所有位置一律等权就能解决航向估计”。','',
'| 条件 | 当前模长加权：正式MAE | 等权：正式MAE | 旧强度参照：正式MAE | 有效帧（当前／等权／参照） |',
'|---|---:|---:|---:|---:|']
    labels_case={'r1_cloud_zero':'0°点场景','r1_cloud_right7':'+7°点场景','r1_cloud_left7':'−7°点场景','kitti04':'KITTI04'}
    for name in names:
        m=s[name]['branches'];lines.append(f'| {labels_case[name]} | {m[branches[0]]["formal_mae_deg"]:.3f}° | {m[branches[1]]["formal_mae_deg"]:.3f}° | {m[branches[2]]["formal_mae_deg"]:.3f}° | '+ '/'.join(str(m[b]['valid_frames']) for b in branches)+'，各60帧 |')
    lines+=['',
'静止点场景：三种权重均0/60帧误发布。这里只覆盖这个静止点场景，不等价于静态纹理、真实停车、纯旋转已经通过。',
'KITTI04原旧连续路线正式误差2.397°。等权2.297°只比它低约0.10°，而恒0°基线约0.140°；因此当前仍未实现可靠的真实航向估计，也不能把这0.10°差异作为泛化结论。','',
'## 避免被拒绝帧影响比较','',
'KITTI04当前模长权重正式输出59帧，等权和参照60帧。全部60帧候选误差为：当前3.151°、等权2.297°、旧强度参照2.371°。共同发布帧的配对结果也保存在原summary.json中，不以少发布困难帧换取较低误差。','',
'## 实际修改','',
'1. 新增src/mstd/mstd_weighting.py。native、equal、reference三个可选模式分别使用原模长、门控通过位置等权、旧模长参照；方向和同一冻结门控不变。',
'2. TensorMSTd新增可选support_vectors，独立计算原始响应中的有效像素比例。未传入时完全保留旧计算方式。证据阈值仍使用原响应平均模长，不用单位化后的投票场计算。',
'3. 模板分数及“均匀流替代解释”均使用同一套评分权重，避免两者量纲或权重不一致。原证据、有效支持比例在三种门控模式之间逐帧完全相同，已在运行中断言。',
'4. 尚未给run_model.py的脉冲链路切换默认权重模式；该接口目前用于显式的连续重放对照。没有把本轮结果称作脉冲MT/MSTd改善。','',
'## 结论能定位到哪里','',
'新路线的回归向量模长不适合在所有场景下直接当作MSTd空间可靠性权重；但它也不是完全无用，±7°点场景中保留原模长比等权更好。等权去掉了有害的幅值偏置，也可能去掉有效的局部置信信息。这是由对照支持的解释，尚未证明各区域置信度的具体成因。',
'因此不能从“空间权重有问题”跳到“删掉所有模长权重”。应明确方向、是否运动、可靠性这三个量的用途。','',
'## 下一步固定范围','',
'保留当前默认版本和等权实验开关，不在KITTI04上继续调权重系数。下一步应在有逐像素运动真值的独立图像条件中检查可靠性：哪些位置被给予较大权重、它们是否确实方向更准；覆盖80×80/50ms和160×48/104ms的速度、纹理与静止条件。先建立空间可靠性与局部方向误差的对应关系，再决定是否校准权重。',
'当前0°、±7°、静止和KITTI04均已用于开发，后续参数选择和最终验收应分开场景／种子。真实KITTI01/08或320×96只能作为冻结方案的额外检查，不能用来填补“相机非零航向”真值覆盖缺口。','',
'## 复现与文件','',
'本轮已在本机运行完成，无需服务器重跑视频或V1。如果需要在服务器复现，将新增mstd_weighting.py、修改后的tensor_pipeline.py、tools/run_heading_weight_controls.py及现有连续读出源码同步到对应路径，并保留protocol.json中列出的父运行与gate.json。','',
'```bash','python tools/run_heading_weight_controls.py --plan-only','python tools/run_heading_weight_controls.py','```','',
'脚本使用NumPy/CPU重放已有响应，自动创建新validation目录。当前结果父目录：',f'`{RUN}`','',
'逐帧结果在各case/estimates.jsonl；summary.json包含候选、正式、有效率、拒绝原因和共同帧配对；sample_fields.npz保存选定帧的评分场与原始支持场。','',
'图：weighting_tradeoff.png、kitti04_weighting_curves.png、weighting_maps_f049.png。它们都是无量纲评分／响应，不是Hz或速度。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    shutil.copy2(__file__,out/'review_snapshot.py')
    dump_json(out/'comparison_config.json',dict(parent_run=RUN,summary_sha256=file_sha256(run/'summary.json'),
        review_sha256=file_sha256(Path(__file__)),chart='Candidate error uses identical frames20-79; formal metrics explicitly separate rejected frames'))
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',
        parent_run_ids=[run.name],stimulus_ids=list(s),input_paths=[RUN],input_sha256=file_sha256(run/'summary.json'),
        notes='Equal heading voting helps KITTI04 but hurts +/-7 cloud; keep experimental, default unchanged.'))
    print(out)

if __name__=='__main__':main()
