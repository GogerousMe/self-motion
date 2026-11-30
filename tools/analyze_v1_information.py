"""Report fixed-position information sufficiency and separate temporal defects."""
import sys,argparse,json,shutil,csv
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'src/mstd').is_dir():ROOT=Path('D:/A_Gorger/program/MSTD/code')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from analyze_full_support_relations import mean_tree
from mstd.v1_recording import dump_json
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run
import matplotlib.pyplot as plt
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args();run=ROOT/'experiments/validation'/args.run
    assert load(run/'completion.json')['complete'];frozen=load(run/'frozen_sources.json');assert all(file_sha256(ROOT/p)==s for p,s in frozen.items())
    assert file_sha256(ROOT/'src/mstd/v1_tensor_probe.py')==file_sha256(run/'probe_source_snapshot.py')
    summary=load(run/'summary.json');plan=load(run/'plan.json');cases=load(run/'cases.json');v=np.load(run/'fixed_samples.npz')['values'];cols=load(run/'sample_columns.json');index={c:i for i,c in enumerate(cols)}
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__v1_information__v01';out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'analysis_source.py')
    kernels=load(run/'temporal_kernels.json');ramps=load(run/'ramp_controls.json');subsets=summary['subsets'];chosen=['historical8','rates_center','rates_patch9'];labels=['原8纹理读出','显式时空读出：单点','显式时空读出：9×9约束'];colors=['#947aab','#5788aa','#279a7b']
    names=['all_defined','both_image_good','historical_wrong_good','historical_correct_good'];group_labels=['全部GT定义\n22320样本','双图像参考正确\n5856样本','原读出错误／参考正确\n2028样本','原读出正确／参考正确\n3828样本']
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained');x=np.arange(4)
    for j,k in enumerate(chosen):
        axes[0].bar(x+(j-1)*.25,[subsets[n]['errors'][k]['mae'] for n in names],.25,color=colors[j],label=labels[j])
        axes[1].bar(x+(j-1)*.25,[100*subsets[n]['errors'][k]['within22p5_fraction'] for n in names],.25,color=colors[j])
    for ax in axes:ax.set_xticks(x,group_labels,fontsize=9)
    axes[0].set_ylabel('局部方向MAE / °');axes[1].set_ylabel('方向误差≤22.5° / %');axes[1].set_ylim(0,105);axes[0].legend(fontsize=9)
    fig.suptitle('固定同位置、同九帧窗口；子集只作离线诊断，全部位置仍单列');fig.savefig(out/'fixed_information.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for ax,order,moment,title in [(axes[0],'2',0,'常量输入→二阶时间响应（应为0）'),(axes[1],'3',1,'线性输入→三阶时间响应（应为0）')]:
        ax.bar([0,1],[kernels['9'][order]['moments'][moment],kernels['13'][order]['moments'][moment]],color=['#c76c58','#6a98a6']);ax.set_xticks([0,1],['当前9帧支持','13帧算子参照']);ax.axhline(0,color='grey');ax.set_title(title,fontsize=10)
    fig.suptitle('时间算子响应核对：13帧仅为数学参照，没有改模型或增加实际输入帧');fig.savefig(out/'temporal_operator_checks.png',dpi=170);plt.close(fig)
    primary=(v[:,index['image_lk_error']]<10)&(v[:,index['image_fb_error']]<10)&(v[:,index['fb_consistent_fraction']]>=.75)&(v[:,index['fb_magnitude']]>.01)&(v[:,index['historical8']]>22.5)
    recovered=primary&(v[:,index['rates_patch9']]<=22.5);center_recovered=primary&(v[:,index['rates_center']]<=22.5)
    good=(v[:,index['image_lk_error']]<10)&(v[:,index['image_fb_error']]<10)&(v[:,index['fb_consistent_fraction']]>=.75)&(v[:,index['fb_magnitude']]>.01)
    regression=good&(v[:,index['historical8']]<=22.5)&(v[:,index['rates_patch9']]>22.5)
    locations=[]
    for c in cases:
        rows=v[primary&(v[:,0]==c['index'])]
        if not len(rows):continue
        rows=rows[np.lexsort((rows[:,2],rows[:,1]))]
        for r in rows[np.unique(np.linspace(0,len(rows)-1,min(2,len(rows))).astype(int))]:
            locations.append(dict(case_index=c['index'],heading=c['heading'],speed_mps=c['speed'],processed_frame=30,center_frame=26,x=int(r[1]),y=int(r[2]),image_lk_error=r[index['image_lk_error']],image_fb_error=r[index['image_fb_error']],original_error=r[index['historical8']],explicit_center_error=r[index['rates_center']],explicit_patch_error=r[index['rates_patch9']],scope='offline diagnostic anchor; forbidden as runtime selector'))
    with (out/'diagnostic_anchors.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(locations[0]));writer.writeheader();writer.writerows(locations)
    target=next(c for c in cases if c['heading']==0 and c['speed']==3);file=run/f'c{target["index"]:04d}_regression_texture__frame30.npz';a=np.load(file)
    parent=ROOT/plan['parent']/f'c{target["index"]:04d}_regression_texture/frame30.npz';old=np.load(parent);fig,axes=plt.subplots(1,4,figsize=(14,4.5),layout='constrained');yy,xx=np.mgrid[2:80:4,2:80:4];mask=a['defined'][yy,xx]
    for j,(key,title,color) in enumerate([('gt','解析GT','#e9bd25'),('historical8','原8纹理读出','#22d5c8'),('rates_center','28通道显式读出：单点','#22d5c8'),('rates_patch9','显式读出：9×9约束','#22d5c8')]):
        ax=axes[j];ax.imshow(a['input'],cmap='gray',vmin=0,vmax=255);flow=old[key] if key=='historical8' else a[key];unit=flow/np.maximum(np.linalg.norm(flow,axis=-1,keepdims=True),1e-12);q=unit[yy,xx]
        ax.quiver(xx[mask],yy[mask],q[mask,0]*4,q[mask,1]*4,angles='xy',scale_units='xy',scale=1,color=color,width=.005);ax.set_title(title,fontsize=10);ax.set_xticks([]);ax.set_yticks([]);ax.set_ylim(79.5,-.5)
    fig.suptitle('35002／0°／3m/s，第30帧：仅诊断同位置展示，未用于实际选点；箭头不表示速度');fig.savefig(out/'fixed_direction_fields.png',dpi=170);plt.close(fig)
    n=int(primary.sum());fixed=int(recovered.sum());single=int(center_recovered.sum());lost=int(regression.sum());orig=subsets['historical_wrong_good']['errors']['historical8']['mae'];probe=subsets['historical_wrong_good']['errors']['rates_patch9']['mae']
    verify=dict(frozen_sources_checked=True,probe_snapshot_matches=True,original_prediction_max_delta=summary['archived_prediction_max_delta'],
        fixed_cases=9,fixed_frame=30,center_frame=26,input_frames=[22,30],training=False,production_changes=False,primary_samples=n,recovered_patch9=fixed,recovered_center=single,old_correct_now_wrong=lost,
        rate_tensor_reconstruction_fraction=subsets['all_defined']['coefficient_reconstruction_fraction'],nonzero_tensor_n=subsets['all_defined']['nonzero_tensor_n'],self_validation_pass=summary['self_validation_pass'])
    dump_json(out/'verification.json',verify);dump_json(out/'metrics.json',dict(summary=summary,counts=verify))
    rows='\n'.join(f'| {group_labels[j].replace(chr(10),"；")} | '+ ' | '.join(f'{subsets[name]["errors"][k]["mae"]:.2f}°' for k in chosen)+' |' for j,name in enumerate(names))
    report=f'''# 固定失败位置：V1信息是否仍在

## 本轮最重要的确定结论

**至少{fixed}/{n}个原读出错误、双图像参考正确的位置样本，方向信息仍可从冻结V1放电率中读出。** 不需要RGB、GT、航向、速度或深度进入诊断器，也没有重训网络。在这些位置，现有V1并非已经不可恢复地丢失方向信息；原V1→方向读出确实没有充分利用它。

同批错误点平均方向误差由{orig:.2f}°降至{probe:.2f}°；{fixed/n*100:.1f}%回到22.5°以内。仅单位置28通道、没有9×9邻域时，也恢复{single}/{n}个。邻域进一步恢复了{fixed-single}个净样本量；不是按GT切换实际输出。

## 做了什么、输入与时间是否一致

复用已知35002的9条件，−7°/0°/+7°×1.5/3/6m/s，各只取第30帧，V1中心26，输入22–30共9帧。28通道由现有时空滤波器产生，不拼接额外历史V1响应。诊断器按照源码滤波方向系数恢复三阶时空导数，再用6个局部运动约束估计方向；分别检验单位置和9×9邻域的约束统计。后者合并的是导数约束，不是把预测箭头平滑成同向场。

放电率是连续V1率模型输出，非新增MT脉冲/Hz记录。相同通道的整流和归一化包含公共比例，通过代数恢复只能确定导数系数的共同正负号与比例；运动约束对这两者不敏感。所有512种符号候选均按观测通道残差选择，没有用真值挑选。

先在独立随机纹理平移自检：8方向×0.125/0.5/1像素每帧，共24条件。四种诊断配置全部通过22.5°检查；9×9版本最差平均误差{summary['self_validation_max']['rates_patch9']:.3f}°。这证明诊断器在均匀平移条件可用，不保证非均匀透视地面处处满足局部常速度假设。

原先由图像LK/FB参考和旧模型误差确定的子集本轮完全固定，GT只用于离线评分。原8纹理预测重放差{summary['archived_prediction_max_delta']:.3g}。没有GT区域选择实际输出，没有改变V1、门控、实际强度、MSTd或反馈。

## 同位置比较：成功和回归一起报告

| 固定评分分组 | 原8纹理方向读出 | 显式28通道：单点 | 显式28通道＋9×9约束 |
| --- | ---: | ---: | ---: |
{rows}

![固定位置指标](fixed_information.png)
![同位置方向场](fixed_direction_fields.png)

**不能直接替换当前方向头。** 在原正确、图像参考正确的3828个样本中，新诊断器损坏{lost}个；全部22320个GT定义样本的平均误差由{subsets['all_defined']['errors']['historical8']['mae']:.2f}°升至{subsets['all_defined']['errors']['rates_patch9']['mae']:.2f}°。只选GT标出的原错误点替换会制造虚假的全图改善，明确禁止这样推理。

## 能排除哪些解释

- 在本批{verify['nonzero_tensor_n']}个非零通道位置，归一化率恢复出的系数与有符号线性阶段系数，去掉共同正负/比例后全部余弦>.9999，中位数{subsets['all_defined']['coefficient_cosine_median']:.15f}，通道幅度重建残差99分位{subsets['all_defined']['phase_error_p99']:.3g}。所以不能把这些位置的失败笼统归为“平方/归一化把全部信息抹掉”。
- 对恢复成功的{fixed}个固定错误样本，可确定瓶颈至少包含现有方向映射/局部整合，不能再说必须先改V1才能读对这些点。
- 未恢复位置不能据此证明没有信息：诊断器有局部常速度近似、三阶导数对纹理的敏感性及边界问题。单点成功与9×9成功也不彻底区分映射和上下文责任。输入无信息、V1编码不足或更强读出能否成功，仍不能一概裁决。

## 独立发现：当前时间算子的可复现异常

时间轴先用9点Gaussian平滑，再用差分求高阶导数；但整个历史也只有9帧。差分所需的额外时间支持被截断。核对实际有效核而不是凭名称判断：

| 检查 | 理想导数应为 | 当前9帧 | 13帧完整支持的算子参照 |
| --- | ---: | ---: | ---: |
| 常量→二阶响应（系数和） | 0 | {kernels['9']['2']['moments'][0]:.7f} | {kernels['13']['2']['moments'][0]:.3g} |
| 线性→三阶响应（第一矩） | 0 | {kernels['9']['3']['moments'][1]:.7f} | {kernels['13']['3']['moments'][1]:.3g} |

当前固定V1的实际控制输入也复现：静止空间线性斜坡的混合时间导数I_xtt均值{ramps['static_spatial_ramp']['tensor_component_means']['(1, 0, 2)']:.7g}，理想为0；线性变亮图的I_ttt均值{ramps['linear_temporal_ramp']['tensor_component_means']['(0, 0, 3)']:.7g}，理想为0。两者与核矩预测一致。

![时间算子检查](temporal_operator_checks.png)

这是**V1时间算子层面已经确认的非理想项**，不是已证明的全部航向误差根因。13帧仅用于数学核/常量响应参照，没有给真实序列多加帧或改滤波器；真要使用13帧会改变窗口和延迟，必须另行登记。当前尚未完成“修时间算子→MT→MSTd”的配对因果验收，不能宣布修复，也不能把现有1600点的读出收益归到时间修正——这些收益来自原冻结率数据。

## 四项定位答案及下一步唯一开发范围

1. **最早明确异常：** 本轮新增确认V1时间算子存在低阶泄漏；同时对{fixed}个具体失败样本，确定现有V1率仍有可用方向信息，方向读出是可修的瓶颈。两件事分开，不笼统说全部只在一层。
2. **解释的下游问题：** 既有方向场的水平分量/展开错误可以使MSTd拒绝或偏移；之前同支持GT方向替换已显示差距。本轮没有把诊断方向接入MSTd，不报告新的航向精度或正式有效率。
3. **排除与未定：** 不能再将全部失败解释为不可恢复的V1信息丢失；不能把诊断器全图失败当作V1无信息；时间算子异常确实存在，但其航向影响尚未量化。
4. **下一次只改方向读出：** 保留原8纹理版本，用V1显式时空约束、邻域法方程和可观测的条件数/残差作为新读出输入，训练统一的方向残差校正。推理不按GT切换分支，不能直接用本诊断子集替换。V1、强度、门控、MSTd继续冻结；时间支持问题单独登记待修，不混进下一次读出对照。

离线训练只能用独立训练集；本批35002及固定锚点继续是已知诊断/回归，不能训练后又称独立验收。先同时报告旧错点恢复及旧正确点损失，再看完整方向场与正式航向。完整验收沿用既定规则：每航向≥95%有效；候选/正式误差≤同支持GT方向替换+1°；局部0.125–1像素/帧各档≤22.5°、方向覆盖≥95%、八方向全部通过、静态误发布0，并逐个通过原失败回归。

{len(locations)}个代表位置已保存diagnostic_anchors.csv，明确仅用于离线定位。全部像素记录在父运行fixed_samples.npz，列名和时间均保留。诊断代码不进入默认模型，没有重新训练或推送Git。

父运行：`experiments/validation/{args.run}`；本报告未制作新输入刺激。复现：`python tools/probe_v1_information.py`（另存新运行），`python tools/analyze_v1_information.py --run <运行ID>`。
'''
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    status=f'''# 固定V1信息诊断：2026-11-23

原错误且双图像参考正确{n}样本中，同一冻结V1率经显式读出恢复{fixed}个（{fixed/n*100:.1f}%）；单点恢复{single}个。误差{orig:.2f}°→{probe:.2f}°，证明这些点有可利用的现有V1信息，方向映射未充分使用。

它不是全图修复：原正确样本损失{lost}个，全GT定义样本MAE25.68°→31.20°，不推广、不GT选点替换、未接入MSTd。V1率可恢复原线性阶段系数（共同符号/比例除外），不支持笼统声称平方归一化抹掉全部方向信息。

另确认当前9帧时间导数支持截断：二阶核DC=-.0014、三阶核第一矩=-.0747，实际静止斜坡与线性变亮控制输入复现。此为独立算子异常，尚未证明是全部航向误差根因，也未修改V1。

下一开发仅方向读出：显式时空约束＋可观测条件数/残差用于统一残差校正；独立训练、全场验收，保留旧正确点、V1/强度/门控/MSTd冻结。时间算子问题另列，不混入读出对照。

[完整报告与四项定位](../{out.relative_to(ROOT).as_posix()}/REPORT.md)；父诊断`{args.run}`。没有新刺激，没有默认模型切换，未产生新的航向精度结论。
'''
    (ROOT/'docs/V1_INFORMATION_PROBE_V01.md').write_text(status,encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[args.run],stimulus_ids=load(run/'artifact.json')['stimulus_ids'],input_paths=[run.relative_to(ROOT).as_posix()],input_sha256=file_sha256(run/'summary.json'),notes='Fixed information sufficiency:1600/2028old-wrong restored from frozen rates, but full-field regression precludes promotion. Independent temporal support anomaly, no production change or GT runtime switching.'))
    print(json.dumps(dict(output=str(out),counts=verify),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
