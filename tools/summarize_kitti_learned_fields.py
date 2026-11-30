"""Render the saved KITTI field audit and explain matched diagnostic contrasts."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load,model
from mstd.v1 import ArrayOps
from mstd.learned_readout import UNITS
from mstd.readout import heading_readout
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--analysis',type=Path,required=True);args=parser.parse_args()
    out=args.analysis if args.analysis.is_absolute() else ROOT/args.analysis
    cfg=load(out/'analysis_config.json');metrics=load(out/'metrics.json');run=ROOT/cfg['source_run']
    meta=load(run/'activity_metadata.json');shape=tuple(meta['shape']);t,d,h,w=shape
    arrays={b:np.memmap(run/f,mode='r',dtype='<f4',shape=shape) for b,f in meta['files'].items()}
    vectors={b:np.einsum('tdyx,dc->tyxc',a,UNITS,optimize=True) for b,a in arrays.items()}
    mag={b:np.linalg.norm(v,axis=-1) for b,v in vectors.items()}
    active={b:(mag[b]>=.02)&(mag[b]/np.maximum(a.sum(axis=1),1e-12)>=.2) for b,a in arrays.items()}
    common=active['legacy_continuous']&active['learned']
    cos=np.sum(vectors['legacy_continuous']*vectors['learned'],axis=-1)/np.maximum(mag['legacy_continuous']*mag['learned'],1e-12)
    change=np.degrees(np.arccos(np.clip(cos,-1,1)))
    count=common[20:].sum(axis=0)
    meanchange=np.divide(np.where(common[20:],change[20:],0).sum(axis=0),count,out=np.full((h,w),np.nan),where=count>0)
    gate=arrays['learned_gated'].sum(axis=1)>1e-12
    protocol=load(run/'protocol.json');pixels=np.memmap(ROOT/protocol['stimulus'],mode='r',dtype='u1',offset=25,shape=(t,h,w))
    rows=[json.loads(s) for s in (out/'attribution_estimates.jsonl').read_text().splitlines()]
    net=model(ArrayOps(),load(run/'source_config.json'),w,h)
    instantaneous={}
    for b in rows[0]['branches']:
        headings=[]
        for r in rows[20:]:
            scores=r['branches'][b]['template_scores'];winner=int(np.argmax(scores))
            headings.append(heading_readout(scores,net.centers,net.spec,winner,True,net.readout_config)['alpha_x_deg'])
        instantaneous[b]=dict(mae_deg=float(np.mean(np.abs(np.array(headings)-np.array([r['gt_heading_deg'] for r in rows[20:]])))))
    # Normalized template scores are invariant to a global positive gain.
    field=vectors['learned'][49].transpose(2,0,1)
    def scores(v):return np.maximum(np.sum(net.templates*v,axis=(1,2,3))/np.linalg.norm(v,axis=0).sum(),0)
    np.testing.assert_allclose(scores(field),scores(field*3),atol=1e-12)
    diagnostics=dict(instantaneous=instantaneous,global_gain_score_invariance=True,
        analysis_hash=file_sha256(Path(__file__)),source_analysis_config_sha256=file_sha256(out/'analysis_config.json'),
        figure_correction='Angular maps use common active pixels only; weak/undefined directions excluded.',
        report_language='zh-CN')
    dump_json(out/'report_diagnostics.json',diagnostics)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Regenerate the map with the same valid-direction mask as the statistics.
    fig,axes=plt.subplots(2,4,figsize=(16,5.4),layout='constrained')
    maps=[('Old/new angular difference (joint-active)',meanchange,'magma',0,180),
          ('Old mean vector strength',mag['legacy_continuous'][20:].mean(axis=0),'viridis',0,.8),
          ('New mean vector strength',mag['learned'][20:].mean(axis=0),'viridis',0,.8),
          ('Gate rejection frequency',(~gate[20:]).mean(axis=0),'magma',0,1),
          ('New / old mean strength',mag['learned'][20:].mean(axis=0)/np.maximum(mag['legacy_continuous'][20:].mean(axis=0),.02),'coolwarm',0,3),
          ('Gated mean vector strength',mag['learned_gated'][20:].mean(axis=0),'viridis',0,.8),
          ('Joint-active sample fraction',common[20:].mean(axis=0),'viridis',0,1)]
    axes[0,0].imshow(pixels[45],cmap='gray',vmin=0,vmax=255)
    for name,(x0,y0,x1,y1) in cfg['region_rectangles_xyxy_exclusive'].items():
        if name=='whole':continue
        axes[0,0].add_patch(plt.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='#00dddd',lw=1))
        axes[0,0].text(x0+1,y0+3,name,fontsize=6,color='yellow')
    axes[0,0].set_title('Fixed image rectangles; frame45')
    for ax,(title,value,cmap,lo,hi) in zip(axes.flat[1:],maps):
        im=ax.imshow(value,cmap=cmap,vmin=lo,vmax=hi);ax.set_title(title,fontsize=9);fig.colorbar(im,ax=ax,shrink=.65)
    for ax in axes.flat:ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('KITTI04 saved MT field audit | frames20-79 | dimensionless evidence, not Hz')
    fig.savefig(out/'spatial_summary.png',dpi=160);plt.close(fig)
    labels=['Old','New direction\nold strength','Old direction\nnew strength','New','New + gate','Old + new gate']
    branches=['old','new_direction_old_strength','old_direction_new_strength','new','new_gated','old_with_new_gate']
    fig,axes=plt.subplots(1,2,figsize=(13,4.7),layout='constrained')
    colors=['#888888','#008f98','#d98a28','#4572aa','#d44242','#a27ab0']
    values=[metrics['attribution'][b]['candidate_mae_deg'] for b in branches]
    bars=axes[0].bar(np.arange(len(branches)),values,color=colors)
    axes[0].bar_label(bars,fmt='%.2f',padding=3)
    axes[0].set_xticks(np.arange(len(branches)),labels,fontsize=8);axes[0].set_ylim(0,4)
    axes[0].set_ylabel('Candidate heading MAE (deg), identical 60 frames')
    axes[0].set_title('Direction / spatial-strength diagnostic swaps')
    x=np.arange(60)
    for b,color,label in [('old','#888888','Old'),('new','#4572aa','New'),('new_gated','#d44242','New + gate'),('new_direction_old_strength','#008f98','New direction, old strength')]:
        axes[1].plot(x+20,[r['branches'][b]['candidate_deg'] for r in rows[20:]],color=color,label=label,lw=1.3)
    axes[1].plot(x+20,[r['gt_heading_deg'] for r in rows[20:]],color='#b38b00',label='GT camera translation heading',lw=2)
    axes[1].set_title('Unconditional candidates: rejected frames retained')
    axes[1].set_xlabel('Input frame, no fitted time shift');axes[1].set_ylabel('Heading (deg)');axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'heading_attribution.png',dpi=170);plt.close(fig)
    lines=['# KITTI04三套MT方向响应：区域、强度和门控分析','',
'## 本轮回答了什么','',
'本轮明确定位到一项导致新路线航向退化的因素：**新方向读出的模长被直接当作MSTd的空间投票权重，这个权重分布在本段KITTI上不如旧分布。**新方向与独立图像运动参考反而更接近，不能把航向变差等同于所有局部方向都变差。','',
'输入为已存KITTI04 153–232号图像的V1响应，160×48、104ms；评价第20–79帧。三套活动均与原重放结果逐帧一致；未训练、未修改模型。以下旧路线始终指旧连续投影，不指原生脉冲E/I输出。','',
'## 1. 新旧方向差在哪里','',
'使用已有冻结Farneback参考，保留前后向一致、纹理及光度检查通过的像素。主表按已知V1中心延迟4帧比较，未寻找最优延迟：响应i对应参考图像对i−5→i−4。V1有9帧时间支持，单个相邻图像对仍只是近似参考，不是逐像素真值。','',
'下面旧／新在完全相同的有效像素上比较；加门控一栏只评价门控保留的位置，因此不可把其更小的均值直接当作同样覆盖率下的改善。','',
'| 固定区域 | 旧方向与参考差异 | 新方向与参考差异 | 保留位置的新方向差异 |',
'|---|---:|---:|---:|']
    names={'whole':'全图','left_background':'左侧背景','right_background':'右侧背景','road_center':'道路中部','upper_center':'上方中部'}
    for name,label in names.items():
        r=metrics['reference']['lag4'][name]
        lines.append(f'| {label} | {r["old"]["mean"]:.2f}° | {r["new"]["mean"]:.2f}° | {r["new_on_kept"]["mean"]:.2f}° |')
    r=metrics['reference']['lag4']['whole']
    lines+=['',f'全图旧／新共同评价{r["common_pixels"]}个像素×帧样本，占图像参考合格位置{r["common_coverage"]*100:.1f}%。这不是全部画面的方向准确率，也不是独立样本的置信区间。',
'左右背景与道路均有改善，右侧背景仍最差。固定矩形不是树木／道路的语义分割，也没有跟踪同一棵树。图像参考的运动量不是当前MT的速度估计。',
'延迟敏感性：不补4帧时，旧／新差异为59.18°／44.49°；固定4帧时为55.84°／40.40°。两种约定下结论一致。参考窗口9和15都合格、彼此差异≤15°的共同位置上，旧／新为53.84°／37.02°，结论仍一致。',
'即便新方向更接近参考，约40°平均差异仍然较大；不能称为局部方向已经验收通过。','',
'## 2. 响应强度如何变化','',
'这里的强度是八通道合成向量的模长，无量纲，不是Hz、像素速度或神经元发放次数。','',
'| 固定区域 | 旧平均强度 | 新平均强度 | 门控后平均强度 | 门控保留像素 |',
'|---|---:|---:|---:|---:|']
    for name,label in names.items():
        r=metrics['regions'][name];b=r['branches']
        lines.append(f'| {label} | {b["legacy_continuous"]["mean_vector_strength"]:.3f} | {b["learned"]["mean_vector_strength"]:.3f} | {b["learned_gated"]["mean_vector_strength"]:.3f} | {r["gate_retained_fraction"]*100:.1f}% |')
    lines+=['','新读出让强度整体下降，且空间分配不均。旧路线左／右背景分别占总向量模长之和的25.0%／20.1%；新路线变为29.9%／17.8%；门控后进一步变为34.8%／12.7%。这是图像中各区域对模板计算的相对权重变化，不是神经活动能量或物理能量。',
'重要区别：MSTd模板分数除以全图向量模长总和，因此统一把全图强度乘3不会改变模板分数（本轮已数值核对）。问题不只是“整体变弱”，而是不同位置之间的相对权重发生变化；统一放大增益不能修复这项差异。','',
'## 3. 门控删除了什么','',
'全图删除52.7%的像素×帧位置，删除了新路线31.9%的向量模长总和。左侧背景保留73.5%，右侧背景保留30.6%；右侧删除了51.3%的新响应模长总和，左侧删除20.9%。右侧背景在图像中较暗，但本轮不能仅凭相关性断定亮度是原因。',
'在具有合格图像运动参考的共同位置中，左侧删除19.5%，右侧删除42.1%。所以被删的并非全部静止或无纹理位置。另一方面，被删位置的新方向与参考差异平均47.98°，保留位置为37.57°，说明它倾向删去更差的局部预测，但同时改变了两侧空间支持。不能把所有删除都称为误删。',
'本轮验证门控只把原有八通道活动置零，保留位置的方向和强度不变。箭头变少不代表保留方向经过了修正。','',
'## 4. 为什么局部方向改善，航向却变差','',
'对同一批60帧，分别替换方向和强度，重新经过同一个MSTd。以下统一使用**未经过有效性拒绝的候选航向误差**，避免比较不同数量的发布帧。替换只用于诊断，不是新的正式模型。','',
'| 送入MSTd的场 | 候选航向MAE | 正式有效帧 |',
'|---|---:|---:|']
    labels={'old':'旧方向＋旧强度','new_direction_old_strength':'新方向＋旧强度','old_direction_new_strength':'旧方向＋新强度','new':'新方向＋新强度','new_gated':'新方向＋新强度＋门控','old_with_new_gate':'旧方向＋旧强度＋新门控'}
    for b,label in labels.items():
        r=metrics['attribution'][b];lines.append(f'| {label} | {r["candidate_mae_deg"]:.3f}° | {r["valid_frames"]}/60 |')
    lines+=['',
'保留旧强度仅替换方向，误差2.397°→2.291°；仅替换成新强度，误差2.397°→3.456°。这是新空间强度分布拖累航向的直接配对证据。新门控在新场上把候选误差3.232°略降到3.151°，因此它不是本轮退化的主要单独来源；但左右支持的不均衡值得约束。',
'进一步检查时间竞争前的瞬时模板峰：旧／新误差2.416°／3.230°；竞争后的候选为2.397°／3.232°。退化在瞬时模板评分中已经出现，这一段没有证据支持“主要是MSTd时间竞争保留了旧峰”。',
'正式发布结果仍是旧路线2.397°、60/60帧；新门控3.040°、59/60帧。恒输出0°在本片段仅约0.140°；本轮没有完成真实航向精度验收。','',
'## 5. 下一步只改哪一项','',
'优先检查并开发可关闭的**方向读出到MSTd的权重接口**：分开处理方向、运动有效性和空间投票权重。当前回归向量的模长没有被校准为运动可靠性或MT发放强度，不宜默认它就是理想的MSTd空间权重。',
'下一组固定对照：保留新方向权重和冻结门控，仅比较当前模长加权、门控通过位置等权，以及保留旧强度的诊断参照；用同一组0°、±7°、静止和KITTI04检查航向候选误差、正式误差、有效率及静止误报。等权路线需明确其幅值约定，不能用改变有效性量纲人为提高通过率。不要先加反馈、时间竞争或新训练轮次。',
'旧强度对照只是定位工具，未证明它适合所有速度、静态纹理或不同航向，不能直接替换成正式改进。KITTI本片段也不能验证±10°到±20°的泛化。','',
'## 看图与视频','',
'- `mt_field_comparison.mp4`：第一行依次为旧、新、门控后的局部方向和红色删除区；第二行为三套向量强度及黄色图像参考。统一色标；箭头只显示方向，长度不代表速度。图像背景使用固定V1中心帧i−4，顶部保留原响应帧号。',
'- `spatial_summary.png`：全60帧的区域、方向差异、强度及删除频率；方向差异只在双方有效位置统计。',
'- `direction_overlay_f049.png`：第49帧局部方向与参考；背景为第45帧。',
'- `eight_directions_f025/f049/f070.png`：三行对应旧、新、门控；每行按右、右上、上、左上、左、左下、下、右下排列；统一0–0.4色标。超过上限的值显示饱和色，不能从颜色反推更高值。',
'- `heading_attribution.png`：方向／强度交换后的候选误差及逐帧候选航向；拒绝帧没有被填成0或删除。','',
'本轮图像参考通过固定八方向平移与相同图像无运动检查，三套原始MSTd活动重放至2e−6以内；输入哈希、各套活动哈希及分析参数在analysis_config.json中。模型默认入口未更改，原始响应未更改。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import shutil
    shutil.copy2(__file__,out/'report_snapshot.py')
    print('Saved Chinese report, matched-mask maps, attribution figure and instantaneous score diagnostics:',out)

if __name__=='__main__':main()
