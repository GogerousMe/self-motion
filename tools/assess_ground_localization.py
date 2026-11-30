"""Audit the matched localization run; no fitting, no acceptance changes."""
import sys,json,csv,hashlib,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from localize_ground_error import image_window,angular
from check_learned_heading import model as make_mstd,GATE
from mstd.v1 import ArrayOps
from mstd.selfmotion import Camera,Motion,project
from mstd.reliability_scenes import samples,plane_geometry
from mstd.reliability_replay import reduce_fields,replay
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256,inspect_stimulus
from run_mt_spatial_controls import register_run
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11})

RUN='20261123_175838__matched_ground_localization__py_rate_cpu__r01'
BAD='20261123_175444__matched_ground_localization__py_rate_cpu__r01'
source=ROOT/'experiments/validation'/RUN
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
out=ROOT/'outputs/comparisons/localization'/f'{stamp}__matched_ground_localization__v01'
out.mkdir(parents=True,exist_ok=False)
shutil.copy2(__file__,out/'analysis_source.py')
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
a=np.load(source/'all_samples.npz')['values'];columns=load(source/'sample_columns.json')
methods=columns[11:];labels=['图像 LK','图像 Farneback','原方向读出','V1 诊断解码']
texture=a[:,6]>0;kept=a[:,5]>0

def stats(mask):
    b=a[mask]
    return dict(n=len(b),gate_fraction=float(b[:,5].mean()) if len(b) else None,
                fb_consistent_pair_fraction=float(b[:,9].mean()) if len(b) else None,
                methods={k:dict(mae_deg=float(b[:,11+i].mean()),within_22p5_fraction=float((b[:,11+i]<=22.5).mean())) for i,k in enumerate(methods)} if len(b) else {})

groups={k:stats(m) for k,m in [('geometry_all',np.ones(len(a),bool)),('texture_eligible',texture),('eligible_kept',texture&kept),('eligible_deleted',texture&~kept),('texture_failed',~texture)]}
bins=[]
edges=[0,.125,.25,.5,.75,1,2,4]
for low,high in zip(edges[:-1],edges[1:]):
    m=texture&(a[:,4]>=low)&(a[:,4]<high)
    bins.append(dict(low=low,high=high,**stats(m)))
both=texture&(a[:,11]<=22.5)&(a[:,12]<=22.5)
oldbad=both&(a[:,13]>22.5);rescue=oldbad&(a[:,14]<=22.5)
matched=dict(eligible=int(texture.sum()),both_image_good=int(both.sum()),both_image_good_old_bad=int(oldbad.sum()),
             both_image_good_old_bad_diagnostic_good=int(rescue.sum()),both_image_good_old_bad_diagnostic_bad=int((oldbad&~rescue).sum()),
             warning='GT-selected strata localize errors; not headline model performance or independent sample counts.')
validated_domain=texture&(a[:,4]>=.125)&(a[:,4]<=1)
vgood=validated_domain&(a[:,11]<=22.5)&(a[:,12]<=22.5)
vbad=vgood&(a[:,13]>22.5);vrescue=vbad&(a[:,14]<=22.5)
matched['validated_displacement_domain']=dict(eligible=int(validated_domain.sum()),both_image_good=int(vgood.sum()),
    old_bad=int(vbad.sum()),diagnostic_rescued=int(vrescue.sum()),diagnostic_still_bad=int((vbad&~vrescue).sum()))
validation=load(source/'self_validation.json');self_summary=[]
for speed in sorted({r['speed'] for r in validation}):
    sub=[r for r in validation if r['speed']==speed]
    self_summary.append(dict(speed=speed,cases=len(sub),methods={k:dict(mean_mae_deg=float(np.mean([r['errors'][k] for r in sub])),
        worst_case_mae_deg=max(r['errors'][k] for r in sub),cases_with_mae_le_22p5=sum(r['errors'][k]<=22.5 for r in sub)) for k in sub[0]['errors']}))
mstd=load(source/'mstd_summary.json')
aggregate={k:dict(candidate_mae_deg=float(np.mean([r[k]['candidate_mae_deg'] for r in mstd.values()])),
    valid_frames=sum(r[k]['valid_frames'] for r in mstd.values()),frames=sum(r[k]['frames'] for r in mstd.values()),
    formal_mae_deg=(sum(r[k]['formal_mae_deg']*r[k]['valid_frames'] for r in mstd.values() if r[k]['valid_frames'])/sum(r[k]['valid_frames'] for r in mstd.values())) if sum(r[k]['valid_frames'] for r in mstd.values()) else None) for k in next(iter(mstd.values()))}

# Independent pinhole calculation uses world points and project(), rather than
# samples()' vectorized inverse geometry; also verify reconstructed world plane.
camera=Camera();motion=Motion(speed_mps=3,heading_deg=0)
truth_error=0.;world_error=0.
for center in [16,26,35]:
    xy,flow,depth=samples(camera,'ground',motion,center,50);pose=motion.pose(center*.05);previous=motion.pose((center-1)*.05)
    first,second,_,_=plane_geometry(camera,'ground',pose)
    for index in np.linspace(0,len(xy)-1,100).astype(int):
        u,v=xy[index];z=depth[index]
        # Direct ray / ground intersection and direct 3-D projection.
        world=(pose['x_m']+(u-camera.cx)*z/camera.fx,0.,pose['z_m']+z)
        now=project(camera,world,pose);before=project(camera,world,previous)
        reference=np.array(now[:2])-np.array(before[:2])
        truth_error=max(truth_error,float(np.max(abs(reference-flow[index]))))
        world_error=max(world_error,abs(world[0]-first[int(v),int(u)]),abs(world[2]-second[int(v),int(u)]))
assert truth_error<1e-10 and world_error<1e-10
assert np.ptp(a[:,4])>1 and np.isfinite(a).all()

# Verify the strict direction-only pair and batched/native MSTd dynamics on
# retained real fields. This supplements the every-frame amplitude assertions.
cfg=dict(intrinsics=camera.intrinsics,mstd_template_count=9,mstd_dynamics=vars(DynamicsConfig()),mstd_validity=vars(ValidityConfig(mode='geometry_support')),mstd_readout=vars(ReadoutConfig(mode='local_quadratic')))
max_norm=0.;max_activity=0.;max_scores=0.;all_evidence=True;all_active=True
for seed in [14001,24001,29003]:
    # Source snapshot saved actual as XCY (the moveaxis of a CYX array).
    # Invert exactly; metrics and replays already use CYX, not this snapshot.
    f=np.load(source/f's{seed}/frame30.npz');actual=np.moveaxis(f['actual'],0,-1);gt=np.moveaxis(f['gt'],-1,0).copy()
    gt/=np.maximum(np.linalg.norm(gt,axis=0)[None],1e-12)
    oracle=np.where(f['surface'][None],gt*np.linalg.norm(actual,axis=0)[None],actual)
    max_norm=max(max_norm,float(abs(np.linalg.norm(oracle,axis=0)-np.linalg.norm(actual,axis=0)).max()))
    native=make_mstd(ArrayOps(),cfg,80,80);batched=make_mstd(ArrayOps(),cfg,80,80)
    part=reduce_fields(batched,[actual],[actual]);batch=replay(batched,[part]*5,.05)
    for i in range(5):
        state=native.step(dict(vectors=actual,evidence=float(np.linalg.norm(actual,axis=0).mean())),.05)
        max_activity=max(max_activity,float(abs(np.asarray(state['activity'])-batch[i][0]['activity']).max()))
        max_scores=max(max_scores,float(abs(np.asarray(state['template_scores'])-batch[i][0]['template_scores']).max()))
        assert state['bearing_valid']==batch[i][0]['valid']
    rows=[json.loads(line) for line in (source/f's{seed}/estimates.jsonl').read_text().splitlines()]
    for row in rows:
        b=row['branches'];x=b['actual_full'];y=b['oracle_replace_surface']
        all_evidence &= x['mt_evidence']==y['mt_evidence']
        all_active &= x['validity']['active_fraction']==y['validity']['active_fraction']
assert max_norm<1e-12 and max_activity<2e-6 and max_scores<1e-10 and all_evidence and all_active

# Reproduction DAT bytes are exactly the original failed ground images.
input_manifest=load(ROOT/load(source/'artifact.json')['input_paths'][0]/'manifest.json')
input_folder=ROOT/load(source/'artifact.json')['input_paths'][0]
for case in input_manifest['cases']:
    info=inspect_stimulus(input_folder/case['stimulus'])
    assert info==dict(width=80,height=80,frames=40,channels=1,type=4)
    assert file_sha256(input_folder/case['stimulus'])==case['sha256']
old_inp=ROOT/'input/stimuli/selfmotion/ground_texture_localization__80x80__f000040__dt50ms__v01__t20261120_204922'
dat_checks={}
for seed in [14001,24001]:
    case=next(r for r in input_manifest['cases'] if r['seed']==seed)
    dat_checks[str(seed)]=case['sha256']==file_sha256(old_inp/f's{seed}_original.dat')
assert all(dat_checks.values())
verify=dict(analytic_vs_direct_projection_max_px=truth_error,world_ground_reconstruction_max_error=world_error,
    direction_only_max_amplitude_delta=max_norm,native_vs_replay_max_activity_delta=max_activity,native_vs_replay_max_score_delta=max_scores,
    full_pair_evidence_identical=bool(all_evidence),full_pair_active_fraction_identical=bool(all_active),original_dat_hash_equal=dat_checks,
    frozen_gate_sha256=file_sha256(ROOT/GATE),source_sha256=file_sha256(source/'source_snapshot.py'),
    minimum_flow_px=float(a[:,4].min()),maximum_flow_px=float(a[:,4].max()),
    no_fitting=True,native_stimulus_headers_and_hashes_checked=True,frame30_actual_storage_axes='XCY; inverse moveaxis(0,-1) restores CYX',frame_delay=4,window_frames=9,scored_processed_frames=[20,39],scored_center_frames=[16,35])
metrics=dict(groups=groups,displacement_bins=bins,matched_evidence=matched,self_validation=self_summary,mstd=mstd,mstd_aggregate=aggregate,verification=verify)
dump_json(out/'metrics.json',metrics);dump_json(out/'verification.json',verify)
with (out/'local_metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
    writer=csv.writer(stream);writer.writerow(['group','n','gate_fraction']+methods)
    for name,g in groups.items():writer.writerow([name,g['n'],g['gate_fraction']]+[g['methods'][k]['mae_deg'] for k in methods])

# Paired local scores on predeclared identical positions, including deleted ones.
fig,axes=plt.subplots(1,2,figsize=(13,4.9),layout='constrained')
names=['纹理合格：全部','门控保留','门控删除'];keys=['texture_eligible','eligible_kept','eligible_deleted'];colors=['#527ead','#85b6a0','#ba5a50','#7a64a5'];x=np.arange(3)
for i,k in enumerate(methods):
    axes[0].bar(x+(i-1.5)*.2,[groups[g]['methods'][k]['mae_deg'] for g in keys],.2,label=labels[i],color=colors[i])
axes[0].set_xticks(x,[f'{n}\nn={groups[k]["n"]:,}' for n,k in zip(names,keys)]);axes[0].set_ylabel('局部方向平均绝对误差 / °');axes[0].axhline(22.5,color='grey',ls='--');axes[0].legend(fontsize=9,ncol=2);axes[0].set_ylim(0,55)
centers=np.arange(len(bins))
for i,k in enumerate(methods):axes[1].plot(centers,[b['methods'][k]['mae_deg'] for b in bins],'-o',color=colors[i],label=labels[i])
axes[1].set_xticks(centers,[f'{b["low"]:g}–{b["high"]:g}' for b in bins],rotation=25);axes[1].set_xlabel('解析位移 / 像素每帧（同组位置）');axes[1].set_ylabel('方向误差 / °');axes[1].axhline(22.5,color='grey',ls='--');axes[1].set_ylim(0,65)
fig.suptitle('原地面场景：同位置、同9帧窗口；门控删除位置单独保留评分')
fig.savefig(out/'local_direction_comparison.png',dpi=160);plt.close(fig)

fig,axes=plt.subplots(3,1,figsize=(12,8.6),layout='constrained',sharex=True)
for ax,seed in zip(axes,[14001,24001,29003]):
    rows=[json.loads(line) for line in (source/f's{seed}/estimates.jsonl').read_text().splitlines()][20:]
    for name,label,color in [('actual_full','原读出：候选','#ba5a50'),('diagnostic_full','诊断解码：候选','#7a64a5'),('oracle_replace_surface','只替换方向：候选','#26845b')]:
        values=[r['branches'][name]['candidate_deg'] for r in rows];ax.plot(range(20,40),values,label=label,color=color)
        valid=[r['frame'] for r in rows if r['branches'][name]['valid']]
        yy=[r['branches'][name]['alpha_x_deg'] for r in rows if r['branches'][name]['valid']]
        ax.scatter(valid,yy,s=15,color=color,zorder=4)
    ax.axhline(0,color='#bf940a',label='真值 0°');ax.set_ylabel('水平航向 / °');ax.set_title(f'纹理种子 {seed}：实线为候选，圆点仅表示正式有效输出',fontsize=11);ax.grid(alpha=.2)
axes[0].legend(ncol=4,fontsize=9);axes[-1].set_xlabel('处理帧 p（对应V1中心帧 p−4）；每帧50 ms')
fig.suptitle('MSTd严格配对：强度、门控、支持区域和时间积分保持一致')
fig.savefig(out/'mstd_direction_swap.png',dpi=160);plt.close(fig)

# Same plotted arrow positions for all four methods; explicit picture only,
# complete metrics above never subsample the spatial mask.
f=np.load(source/'s14001/frame30.npz');manifest=next(c for c in input_manifest['cases'] if c['seed']==14001)
inputdir=ROOT/load(source/'artifact.json')['input_paths'][0]
data=np.fromfile(inputdir/manifest['stimulus'],dtype='u1');imstack=data[25:].reshape(40,80,80)
np.testing.assert_array_equal(imstack[26],f['input'])
lk,fb,_=image_window(imstack[22:31]);fields=[f['gt'],lk,f['actual'].transpose(2,0,1),f['diagnostic']]
fig,axes=plt.subplots(1,4,figsize=(13,4.1),layout='constrained')
yy,xx=np.indices((80,80));plotmask=f['eligible']&(xx%5==1)&(yy%4==0)
for ax,field,title in zip(axes,fields,['解析真值方向','图像 LK 参照','原读出（门控后）','V1 诊断解码']):
    ax.imshow(f['input'],cmap='gray',vmin=0,vmax=255);v=field/np.maximum(np.linalg.norm(field,axis=2,keepdims=True),1e-12)
    ax.quiver(xx[plotmask],yy[plotmask],v[:,:,0][plotmask],v[:,:,1][plotmask],angles='xy',scale_units='xy',scale=.22,width=.009,color='#23c3b5')
    ax.set_title(title);ax.set_xlim(0,79);ax.set_ylim(79,0);ax.set_xticks([]);ax.set_yticks([])
fig.suptitle('同一地面图像：处理帧30／中心帧26；箭头等长，只表示方向')
fig.savefig(out/'matched_vectors.png',dpi=180);plt.close(fig)

def row(g):return ' | '.join(f'{g["methods"][k]["mae_deg"]:.2f}°' for k in methods)
local_table='\n'.join(f'| {name} | {groups[key]["n"]:,} | {row(groups[key])} |' for name,key in zip(names,keys))
bin_table='\n'.join(f'| {b["low"]:g}–{b["high"]:g} | {b["n"]:,} | {row(b)} |' for b in bins)
mstd_table='\n'.join(f'| {seed} | {r["actual_full"]["candidate_mae_deg"]:.2f}°；0/20 | {r["diagnostic_full"]["candidate_mae_deg"]:.2f}°；{r["diagnostic_full"]["valid_frames"]}/20 | {r["oracle_replace_surface"]["candidate_mae_deg"]:.2f}°；20/20 |' for seed,r in mstd.items())
self_table='\n'.join(f'| {s["speed"]:g} | {s["methods"]["image_lk9"]["worst_case_mae_deg"]:.2f}° | {s["methods"]["image_fb9"]["worst_case_mae_deg"]:.2f}° | {s["methods"]["diagnostic84"]["worst_case_mae_deg"]:.2f}° | {s["methods"]["diagnostic84"]["cases_with_mae_le_22p5"]}/16 |' for s in self_summary)
report=f'''# 原地面场景误差定位：固定方向读出与方向替换对照

本轮结论：**最早明确观察到的错误位于 V1→MT 方向读出的输出。原读出在部分位置存在可确认的解码错误；尚不能把整个地面场景的误差全部归因于读出，也不能宣布 V1 完全无问题。** 在相同强度、门控和时间设置下，仅修正地面方向，就足以让 MSTd 从0/60帧有效变为60/60帧有效。因此，这组地面场景的主要失败可以由 MSTd 之前的方向误差解释。

这次只定位，不训练、不换权重、不调整门控或MSTd阈值，也没有把诊断分支改成默认模型。所有原始结果见 `{source.relative_to(ROOT).as_posix()}`。

## 1. 条件、真值和统一评分

- 原地面纹理种子14001、24001，以及新增未参与拟合的29003；0°相机平移，3 m/s；80×80灰度，40帧，50 ms/帧。前两组DAT与此前失败输入逐字节SHA256一致。
- 冻结原V1、原线性方向权重、旧运动门控和此前已冻结的非线性84维诊断解码器。诊断解码器不是新的本轮训练结果，也不是脉冲E/I网络的修复。
- 处理帧20–39，V1中心帧16–35，所有方法统一使用p−8至p的9帧窗口。V1延迟为4帧。图像参照取8个相邻帧运动的中位数；先验证纯平移地面在固定像素处的解析运动跨窗口不变，才允许这种比较。没有用GT选择一个最有利的时间延迟。
- 真值来自固定世界地面和相机投影，不来自光流算法。另用独立的逐点3D投影核对300个点，最大偏差{truth_error:.2g} px。约定图像x向右、y向下。
- 没有物体遮挡（单一无限地面）；排除近/远裁剪、前帧出界、图像边缘6像素和地面有效区域边缘4像素。几何位置合计{len(a):,}个像素×帧观测。再按中心图5×5结构张量λmin/trace≥0.02、对比度≥5定义纹理合格位置，共{int(texture.sum()):,}。分母不由方法误差或门控选择。
- 原读出方向在门控前评分；门控保留／删除均保留记录，门控后空方向不当作正确0°。纹理合格位置门控保留率{kept[texture].mean():.2%}。样本来自三段视频、60个评分帧，像素和时间高度相关，不能把6万次观测称作6万独立实验。

## 2. 原图有可利用的水平运动信息吗？

| 相同位置集合 | 像素×帧数 | 图像LK | 图像Farneback | 原方向读出 | V1诊断解码 |
| --- | ---: | ---: | ---: | ---: | ---: |
{local_table}

这是同一批位置的方向角误差，不是相机航向误差。全几何位置（包括纹理不足）四项分别为 {row(groups['geometry_all'])}；纹理不足位置为 {row(groups['texture_failed'])}。图像LK与Farneback仅为独立参照，解析投影才是真值。Farneback的前后向一致性只登记，不用来额外删除模型困难位置。

原图不能整体归为“没有水平信息”：纹理合格位置里，有{int(both.sum()):,}/{int(texture.sum()):,}处两种图像参照均≤22.5°。其中原方向读出错误（>22.5°）的有{int(oldbad.sum()):,}处。诊断解码器在其中{int(rescue.sum()):,}处恢复到≤22.5°，证明**这些相同位置的V1响应仍有可解码方向信息，原方向读出没有充分利用它**。

剩余{int((oldbad&~rescue).sum()):,}处虽然两种图像参照正确，当前诊断解码仍差；在这些位置，V1编码不足和诊断解码器跨纹理泛化不足尚未分开。不能凭一个诊断解码器失败就断言V1丢失全部信息。上述按误差划分的子集只用于归因，不能替代全体位置性能。

进一步严格限制到诊断器已通过自身验证的0.125–1px/帧范围：共有{int(validated_domain.sum()):,}个纹理合格观测，{int(vgood.sum()):,}处两图像参照正确，其中原读出错误{int(vbad.sum()):,}处，诊断解码恢复{int(vrescue.sum()):,}处，仍错误{int((vbad&~vrescue).sum()):,}处。这一限制下，“部分原读出错误、部分V1/诊断器尚不能分开”的结论仍成立。

图像方法也失败的位置仍列在主表。脚本保留了结构张量、对比度、局部重复相关和前后向一致性，供核查局部歧义；它们不足以证明“图像没有信息”。

![同位置局部方向对照](local_direction_comparison.png)

## 3. 按真实像素位移报告，避免把慢速和大位移混在一起

| 位移px/帧 | 像素×帧数 | 图像LK | 图像Farneback | 原方向读出 | V1诊断解码 |
| --- | ---: | ---: | ---: | ---: | ---: |
{bin_table}

每行始终比较相同位置。位移从解析场计算，范围{a[:,4].min():.3f}–{a[:,4].max():.3f}px/帧，只用于评分和分组，不作为方向解码器输入。

## 4. V1诊断解码器的自身验证范围

先用两套独立种子29001/29002的平移随机纹理，在8个方向×6档速度下检查，共96个条件。每个速度16个条件；下表的“最差”指单个条件的平均方向误差，不是逐像素最大误差。

| 速度px/帧 | LK最差 | Farneback最差 | 诊断解码最差 | 诊断平均误差≤22.5° |
| --- | ---: | ---: | ---: | ---: |
{self_table}

诊断解码在0.125–1px/帧的80/80个条件通过，但2px/帧只有{self_summary[-1]['methods']['diagnostic84']['cases_with_mae_le_22p5']}/16通过。原地面还包含<0.125及>2px/帧位置。因此诊断器的可靠验证范围有限，不能把范围外的失败当作V1信息丢失证据。平移纹理验证通过也不等于透视地面已经通过。

## 5. 只替换方向，MSTd能否恢复？

严格全场配对：原始分支与真值替换分支在全部像素保留相同响应模长、旧门控、支持区域、初始状态、9个水平模板（−20°至+20°）、时间竞争和有效性判据。仅在上述有效地面区域替换单位方向；区域外实际响应完全保留。逐帧断言模长不变，保存的证据强度和活跃比例逐帧完全相等。不是把解析强度、深度、航向或掩码偷偷输入实际模型。

| 原纹理种子 | 原读出：候选误差；有效帧 | 诊断解码：候选误差；有效帧 | 真值方向替换：候选误差；有效帧 |
| --- | ---: | ---: | ---: |
{mstd_table}

全体原读出候选航向MAE {aggregate['actual_full']['candidate_mae_deg']:.2f}°，正式输出0/60；诊断解码候选MAE {aggregate['diagnostic_full']['candidate_mae_deg']:.2f}°，正式输出3/60；真值替换MAE {aggregate['oracle_replace_surface']['candidate_mae_deg']:.2f}°，正式输出60/60。无效帧候选误差不是正式输出精度；只有真值替换的60帧全部有效，其正式MAE同为{aggregate['oracle_replace_surface']['formal_mae_deg']:.2f}°。

原分支全部由geometry_excess（径向模板支持相对一致平移场的优势）拒绝；证据强度和活跃比例本来足够。换成正确方向就全部通过，说明这次主要不是“强度太低”或“门控阈值太高”；方向场过于同向，缺少应有的左右展开，可以解释模板偏峰和无效输出。诊断解码降低局部误差但仍不足以恢复正式输出，不能称为问题已经修复。

另有只保留地面区域的配对：原方向候选MAE {aggregate['actual_surface']['candidate_mae_deg']:.2f}°，真值方向{aggregate['oracle_surface']['candidate_mae_deg']:.3f}°；但两者都因裁剪后占全图的活跃比例不足而无效。只保留纹理合格地面的真值候选也约{aggregate['oracle_eligible']['candidate_mae_deg']:.3f}°，同样因活跃比例不足无效。**这些裁剪分支只能说明区域内的模板几何可以工作，不能当作完整有效性验收失败或擅自降低正式门槛。** 全场真值替换剩余1–2°偏差与未替换区域仍存在有关，本轮没有证明所有剩余误差只由该区域造成。

本轮只有0°地面条件；恒输出0°的航向误差就是0°。这里是在检查方向干预能否恢复几何支持，不能据此宣布左右航向估计已通过，更不能拿1.81°当成比恒0°更好的结果。

![只替换方向的MSTd配对](mstd_direction_swap.png)

![同一帧方向场](matched_vectors.png)

## 6. 四个明确回答与唯一下一步

1. **最早明确错误：V1→MT方向读出的输出。** 相同位置，原读出局部MAE42.61°，图像参照10.29°/14.51°；已证明一部分位置V1有信息而原读出错误。尚未把剩余区域精确归因到V1或诊断器。
2. **它能解释什么：** 地面左右水平分量缺失、向下响应过度一致、MSTd模板偏峰和几何支持拒绝。真值方向替换在原强度和门控下恢复60/60有效输出，是这一结论的直接证据。
3. **已排除与未定：** 排除这两组原输入被更换、评分位置不一致、忽略4帧V1中心延迟，以及“只因强度/活跃度不足导致原全场失败”。排除“MSTd在这个支持条件下必然无法读出0°”。未排除局部纹理歧义、V1尺度/速度覆盖、诊断解码跨纹理泛化、大位移，以及非零航向下的MSTd独立问题。不能排除整个V1、不能宣称MSTd已普遍正确。
4. **下一次只改V1→MT方向读出模块。** 保留分尺度V1通道，候选读出可以使用局部邻域V1结构，而不是只把5×5内平均后的84个数逐点映射成方向；这是待验证的改进假设。本轮不改V1滤波器、旧运动门控、脉冲E/I、MSTd竞争或反馈。先固定模型范围、开发集和训练目标，训练只用开发种子，禁止向推理输入提供GT方向/航向/速度/深度。原两失败种子仅作开发回归；冻结后再使用未查看的新种子，另含−7°/0°/+7°和静态。

下一次验收需同时满足：

- 同一原地面位置、同一时间窗，0.125–1px/帧每档局部方向MAE≤22.5°；门控保留和删除都报告，全体位置改善，不能只报挑出的准确子集。其他位移档单列，不能悄悄剔除。
- 未门控方向输出覆盖率≥95%；冻结运动门控的保留率另报且不得下降。当前门控本来仅保留87.89%，不能把它和方向输出覆盖率混为一谈，也不能靠删点达到误差目标。
- 相同强度、相同支持的MSTd正式有效率≥95%，候选航向MAE相对真值方向替换参照差距≤1°；同时报告正式输出误差和无效帧。−7°/0°/+7°须分别通过，恒0°基线一起报告。
- 既有8方向随机纹理在已验证速度范围内，每个条件平均误差≤22.5°；静态不得新增有效航向误报。若局部方向已通过而航向仍未通过，才把后续范围缩到MSTd；若读出改进仍不足，再以这轮同位置证据检查V1编码。

本轮没有继续扩大候选，没有更改默认权重。原生数据、逐像素分组和自检明细都在metrics.json与父运行；实验脚本为tools/localize_ground_error.py。

## 7. 审计说明

运行{BAD}仅为初次诊断实现：归一化GT方向时意外改写了用于位移分组的GT数组，角误差和MSTd干预没有改变，但位移字段不可信。该运行保留并标为failed/不用于分析，已在全新目录{RUN}修正重跑。当前所有表和图仅使用修正运行。V1和MSTd原生动态与批量回放在保留真实场上复核，最大活动差{max_activity:.3g}，模板分数差{max_scores:.3g}。
'''
(out/'REPORT.md').write_text(report,encoding='utf-8')
register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[RUN],stimulus_ids=load(source/'artifact.json')['stimulus_ids'],input_paths=[source.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'all_samples.npz'),notes='Matched-pixel/window root-cause report; directions-only MSTd oracle; no fitting; diagnostic self-validation range explicit.'))

# Preserve an erroneous run and mark it unusable, rather than deleting or
# silently overwriting its numerical evidence.
badfolder=ROOT/'experiments/validation'/BAD
audit=dict(status='failed',reason='GT normalization aliased the displacement array. Do not use displacement grouping. Preserved; superseded by '+RUN)
dump_json(badfolder/'diagnostic_issue.json',audit)
artifact=load(badfolder/'artifact.json');artifact['status']='failed';artifact['notes']=audit['reason'];dump_json(badfolder/'artifact.json',artifact)
registry=ROOT/'experiments/registry.csv'
with registry.open(encoding='utf-8-sig',newline='') as stream:reader=csv.DictReader(stream);header=reader.fieldnames;records=list(reader)
for record in records:
    if record.get('id')==BAD:
        record['status']='failed';record['notes']=audit['reason']
with registry.open('w',encoding='utf-8-sig',newline='') as stream:writer=csv.DictWriter(stream,fieldnames=header);writer.writeheader();writer.writerows(records)
partial=ROOT/'outputs/comparisons/localization/20261123_180359__matched_ground_localization__v01'
if partial.is_dir() and not (partial/'artifact.json').exists():
    register_run(partial,dict(schema='mstd-artifact-v1',id=partial.name,kind='comparison',status='failed',parent_run_ids=[RUN],stimulus_ids=[],
        input_paths=[source.relative_to(ROOT).as_posix()],notes='Assessment stopped before any report: frame snapshot axis interpretation corrected in completed assessment '+out.name))
dump_json(source/'snapshot_axes.json',dict(frame30=dict(input='YX',gt='YXC',actual='XCY',diagnostic='YXC',mask='YX',surface='YX',eligible='YX'),
    actual_to_CYX='np.moveaxis(actual,0,-1)',actual_to_YXC='actual.transpose(2,0,1)',notes='Frame30 visualization snapshot only; all scoring/replay used CYX vectors.'))
print(json.dumps(dict(output=str(out),groups=groups,matched=matched,mstd=aggregate,verification=verify),ensure_ascii=False),flush=True)
