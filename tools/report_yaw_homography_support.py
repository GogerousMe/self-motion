"""Describe planar-support evidence and limitations; no new rejection criterion."""
import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from relative_yaw_acceptance import load,verify_freeze
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def main():
    p=Path(sys.argv[1]).resolve();p.relative_to(ROOT);assert load(p/'completion.json')['complete'];rows=load(p/'per_window.json');stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__yaw_homography_support_diagnosis__v01');out.mkdir(exist_ok=False)
    lines=['# 真实窗口的单应支持与旋转歧义诊断','','结论：本次真实窗口检查不支持“错误窗口主要由整体单平面支配”的简单解释。局部单应共识点中存在不同旋转解释，但它只覆盖部分点，不能据此推断全局本质矩阵误差的唯一原因。没有修改推理、模型选择或拒绝阈值；首次独立验收失败结果不变。','','## 方法与范围','','两组纯平移检查全部192个完整窗口；其他9条件固定检查端点20,24,…,96，每条件20个，共372个窗口。没有根据GT选择错误窗口来拟合模型。原图像角点和LK筛选不变；对所有筛后点拟合单应H，再对原本质矩阵E选中的内点重新拟合H。所有E内点数与冻结记录逐窗一致。H的2D传递阈值0.75px与原E使用相同像素尺度，但其残差维数和模型自由度不同，H/E计数不能直接当作统计等价的模型选择依据。','','H分解中的平移/旋转候选仅做正深度描述性筛查（30点、50%）；没有形成新发布门槛，没有取“最接近零”的候选，也没有将H拟合好变成零旋转。','','## 各条件支持度','','| 条件 | 窗口数 | 全点H支持率中位数 | H支持率范围 | E内点中H支持率中位数 | 多个正深度候选窗口数 |','|---|---|---|---|---|---|']
    for name in dict.fromkeys(r['case'] for r in rows):
        rr=[r for r in rows if r['case']==name and r['homography']['available']];support=[r['homography']['inlier_fraction'] for r in rr];subset=[r['homography']['essential_subset_homography']['inlier_fraction'] for r in rr if r['homography'].get('essential_subset_homography',{}).get('available')];sub='不适用' if not subset else f'{np.median(subset):.1%}';multiple=sum(r['homography']['positive_candidate_count']>=2 for r in rr)
        lines.append(f"| {name} | {len(rr)} | {np.median(support):.1%} | {min(support):.1%}–{max(support):.1%} | {sub} | {multiple} |")
    lines+=['','纯平移的全点支持率中位数约29%，在E内点中约35%；最大也仅约59%。不能将整组点视为已确认共面。支持率偏低本身也不是“完全不存在局部平面”的证明。','','## 高误差和低误差是否有明显区别','','下面按每组96窗口的最终角误差分为最低/最高各24窗口，仅为事后探索性描述。重叠观测并非独立样本，未进行显著性或因果推断。','','| 纯平移条件 | 低误差四分位H支持率 | 高误差四分位H支持率 | 全点支持率与角误差相关 | E内点支持率与角误差相关 |','|---|---|---|---|---|']
    for name in ['translation_hm011','translation_hp011']:
        rr=[r for r in rows if r['case']==name];rank=sorted(rr,key=lambda r:r['angle_error_deg']);x=[r['homography']['inlier_fraction'] for r in rr];z=[r['homography']['essential_subset_homography']['inlier_fraction'] for r in rr];y=[r['angle_error_deg'] for r in rr];low=np.median([r['homography']['inlier_fraction'] for r in rank[:24]]);high=np.median([r['homography']['inlier_fraction'] for r in rank[-24:]])
        lines.append(f"| {name} | {low:.1%} | {high:.1%} | {np.corrcoef(x,y)[0,1]:.3f} | {np.corrcoef(z,y)[0,1]:.3f} |")
    lines+=['','这些结果没有呈现“支持率越高，错误越大”的简单正向关系，不支持以该支持率直接定义拒绝规则。','','## 第21帧的局部多解例子','']
    r=next(r for r in rows if r['case']=='translation_hp011' and r['endpoint']==21);h=r['homography'];ys=[c['yaw_delta_deg'] for c in h['candidates'] if c['passes_depth_diagnostic']]
    lines += [f"+11°纯平移第21帧：H支持{h['inliers']}/{h['tracks']}点（{h['inlier_fraction']:.1%}）；该局部共识集产生的正深度候选偏航为{ys}°。H内点传递误差中位数{h['median_transfer_inliers_px']:.3f}px，但全部点为{h['median_transfer_all_px']:.3f}px。",'', '候选来自同一单应矩阵的分解，描述的是局部H共识集的解释歧义，不等于多个旋转同样解释了整个场景。类似多解在两组纯平移全部窗口出现，包括低误差窗口，缺乏直接区分坏帧的能力。','','## 已通过的旋转控制保护','','静止与纯旋转的H支持率反而很高：两组纯旋转中位数约96%。纯旋转本身可由单应关系描述，不能仅凭高H支持率就拒绝旋转或强制输出零。两个专项测试通过：已知平面高支持；已知非零纯旋转也高支持且分解保留非零偏航。','','## 本轮出口','','- 暂不开发“检测平面后输出零”或“按H支持率拒绝”的候选，避免损害原已通过的纯旋转和覆盖率。','- 合成单平面求解失败仍是已确认的能力边界；真实AirSim伪旋转与它之间的主要因果关联尚未建立。','- 更直接的下一项检查：固定真实对应点，改变RANSAC初始化与空间重采样，观察本质矩阵初解/精化的旋转解是否稳定、是否存在几何残差相近却偏航不同的解。仍只用于诊断，不挑GT最近的解作为推理结果。','- 跟踪误差、几何估计敏感性与成像/标定不一致仍需区分；不据本轮负面关联跳到更换整个模型。','','![支持率与误差](support_error_scatter.png)']
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for name in ['translation_hm011','translation_hp011']:
        rr=[r for r in rows if r['case']==name];y=[r['angle_error_deg'] for r in rr];axes[0].scatter([r['homography']['inlier_fraction'] for r in rr],y,s=14,label=name,alpha=.65);axes[1].scatter([r['homography']['essential_subset_homography']['inlier_fraction'] for r in rr],y,s=14,label=name,alpha=.65)
    for ax,title in zip(axes,['All tracked points','Original essential inliers']):ax.set_title(title);ax.set_xlabel('Homography support fraction');ax.set_ylabel('absolute yaw increment error / deg');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(out/'support_error_scatter.png',dpi=150);plt.close(fig);(out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    for f in ['per_window.json','plan.json']:shutil.copy2(p/f,out/f)
    shutil.copy2(__file__,out/'report_snapshot.py');verify_freeze(runtime=True);register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[p.name],stimulus_ids=[],input_paths=[p.relative_to(ROOT).as_posix()],input_sha256=file_sha256(p/'per_window.json'),notes='Real homography support and essential-inlier subset diagnostics. No evidence for a simple planar-support bad-window rule; pure rotation protected; no candidate or changed acceptance.'))
    for folder in [p,out]:(folder/'verification.json').write_text(json.dumps(dict(files_sha256={f.name:file_sha256(f) for f in folder.iterdir() if f.is_file() and f.name!='verification.json'}),indent=2),encoding='utf-8')
    print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
