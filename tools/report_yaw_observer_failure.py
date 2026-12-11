"""Report coverage loss and diagnostic error controls; never relax observer gates."""
import sys,json,shutil,csv
from pathlib import Path
from datetime import datetime,timezone,timedelta
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from time_interface_acceptance import load,verify_freeze
from prototypes.image_relative_yaw_v03 import balanced_features
from run_airsim_rotation_baseline import read_rows
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256

def main():
    cv2.setNumThreads(1);source=Path(sys.argv[1]).resolve();source.relative_to(ROOT);artifact=load(source/'artifact.json');parent=ROOT/'experiments/validation'/artifact['parent_run_ids'][0];capture=ROOT/load(parent/'plan.json')['source_capture'];cfg=load(ROOT/'configs/prototypes/image_relative_yaw_v03.json')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__yaw_observer_failure_trace__v01');out.mkdir(exist_ok=False);coverage=[]
    for name in ['mixed_smooth_hp003_left','mixed_smooth_hm003_right']:
        raw=read_rows(capture/name/'frames.jsonl')
        for i in [38,39]:
            aimg=cv2.imread(str(capture/name/raw[i-4]['scene_path']),0);bimg=cv2.imread(str(capture/name/raw[i]['scene_path']),0);a=balanced_features(aimg,cfg);b,s,_=cv2.calcOpticalFlowPyrLK(aimg,bimg,a,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01));back,sb,_=cv2.calcOpticalFlowPyrLK(bimg,aimg,b,None,winSize=(21,21),maxLevel=3);aa=a.reshape(-1,2);bb=b.reshape(-1,2);fb=np.linalg.norm(back.reshape(-1,2)-aa,axis=1);valid=(s.ravel()!=0)&(sb.ravel()!=0)&(fb<=cfg['forward_backward_px'])&(bb[:,0]>=2)&(bb[:,0]<638)&(bb[:,1]>=2)&(bb[:,1]<190);cells=np.minimum((aa[:,0]/640*4).astype(int),3)+4*np.minimum((aa[:,1]/192*3).astype(int),2);det=np.bincount(cells,minlength=12).reshape(3,4);kept=np.bincount(cells[valid],minlength=12).reshape(3,4)
            coverage.append(dict(case=name,frame=i,detected_by_cell=det.tolist(),kept_by_cell=kept.tolist(),covered_cells=int((kept>0).sum())))
            im=cv2.cvtColor(aimg,cv2.COLOR_GRAY2BGR)
            for pt,ok in zip(aa,valid):cv2.circle(im,tuple(np.rint(pt).astype(int)),1,(60,220,60) if ok else (60,60,180),1)
            im=cv2.resize(im,(1280,384))
            for row in range(3):
                for col in range(4):
                    x,y=col*320,row*128;cv2.rectangle(im,(x,y),(x+319,y+127),(220,220,220),1);cv2.putText(im,f'{kept[row,col]}/{det[row,col]} kept',(x+8,y+24),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,0),2,cv2.LINE_AA)
            cv2.imwrite(str(out/(name+f'__f{i:06d}_coverage.png')),im)
    (out/'coverage_breakdown.json').write_text(json.dumps(coverage,indent=2),encoding='utf-8')
    stats=load(source/'summary.json');traces=load(source/'geometry_trace.json');lines=['# V02旋转观测失效：空间覆盖与时间误差诊断','','结论：第38、39帧在空间覆盖检查处被拒绝，不是跟踪总数不足，也没有进入正式本质矩阵求解。信息缺失随后与历史中位数的时间偏差共同影响补偿。现有结果仍不能把全部航向残差归因于这两帧。冻结阈值和模型均未修改。','','## 直接失效原因','','| 条件 | 端点帧/图像区间 | 检测角点 | 筛选后跟踪 | 覆盖网格/12 | 正式结果 |','|---|---|---|---|---|---|']
    for t in traces:
        if t['frame'] not in [38,39]:continue
        r=t['saved'];i=t['frame'];lines.append(f"| {t['case']} | {i}/[{i-4},{i}] | {r['detected']} | {r['tracks']} | {r['grid_cells']} | {r.get('reason','valid')} |")
    lines+=['','最少跟踪60条、最少覆盖6格。失败条件检测点分布在12格，筛选后只剩5格；通过的镜像条件点数更少，但分布更广。覆盖按上一张图像中的点位置统计，不是按新图像重新划格。','','失败帧附加执行的本质矩阵/正深度检查仅是越过覆盖拒绝后的诊断对照，不是原推理路径。虽然该对照计数达到阈值，也不能据此宣布旋转可信或降低覆盖门槛。图像区域分布不足仍可能导致几何估计敏感。','','## 各网格筛选前后点数','','矩阵按画面上→下、左→右排列。每格写检测数→保留数。']
    for c in coverage:lines+=['',f"### {c['case']} frame {c['frame']}",'','```text']+['  '.join(f"{a:3d}->{b:3d}" for a,b in zip(dr,kr)) for dr,kr in zip(c['detected_by_cell'],c['kept_by_cell'])]+['```',f"![覆盖分布]({c['case']}__f{c['frame']:06d}_coverage.png)"]
    lines+=['','## 旋转率误差：第37–51帧','','| 条件 | 原始窗口观测MAE | 处理后目标区间MAE | 精确窗口观测+原缺失MAE | 精确窗口观测+无缺失MAE |','|---|---|---|---|---|']
    for s in stats:lines.append(f"| {s['case']} | {s['raw_window_error_mae']:.5f} | {s['processed_error_mae']:.5f} | {s['gt_windows_masked_error_mae']:.5f} | {s['gt_windows_complete_error_mae']:.5f} |")
    lines+=['','单位°/s。原始窗口MAE只含有效原始观测（失败条件13/15、镜像15/15），其余三列在相同15个输出帧比较。原始观测对应endpoint−4到endpoint；处理后对应中心c−1到c+1，不可把前两列直接相减当作滤波贡献。后两列是GT诊断：保留/去除缺失，但仍经过原v02时间处理、保留原敏感度代理与方法。绝对误差非线性，不能把各列差值当作可加的误差分摊比例。','','精确观测仍保留缺失时，失败条件误差0.03016°/s；无缺失时0.01424°/s。说明缺失和时间处理本身确实产生残差；使用实际估计后误差0.06228°/s，说明仅处理缺失还不足以消除估计偏差。','','## 航向与后续动力学','','已有冻结回放对照在同一第37–51帧中，失败条件当前航向MAE：原v02为1.584°，精确目标区间旋转对照1.321°，图像方向对照1.565°，两者同时替换1.306°。精确旋转使首次连续3帧恢复从12帧变为0帧，但第47/48帧仍有3.077/3.133°误差。瞬时模板分数与最终MSTd输出接近，已有峰值在当前模板分数中存在。不能把剩余误差全归于MSTd延迟。','','## 下一步范围','','优先检查跟踪点为什么集中存活在少数区域，以及能否在既有跟踪质量与空间覆盖要求下维持更均匀的对应点；先用合成几何和开发图像验证，不通过增加低质量点、降低覆盖门槛或使用GT解决。本轮没有开发新观察器。随后才决定是否值得调整特征分配/跟踪方式，或需要进一步定位补偿后的方向场残差。保留v02开发基线，不改正常入口，不宣称独立验收通过。']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    for name in ['summary.json','per_frame.csv','geometry_trace.json']:shutil.copy2(source/name,out/name)
    shutil.copy2(__file__,out/'report_snapshot.py');prior=ROOT/'experiments/validation/20261130_183018__time_interface_recovery_diagnosis__numpy_cpu__r01';shutil.copy2(prior/'summary.json',out/'heading_controls_summary.json')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[source.name,prior.name],stimulus_ids=[],input_paths=[source.relative_to(ROOT).as_posix(),prior.relative_to(ROOT).as_posix()],input_sha256=file_sha256(source/'summary.json'),notes='Coverage gate failure trace and non-additive GT-window timing diagnostic controls; no threshold or inference changes.'))
    for folder in [source,out]:(folder/'verification.json').write_text(json.dumps(dict(files_sha256={p.name:file_sha256(p) for p in folder.iterdir() if p.is_file() and p.name!='verification.json'}),indent=2),encoding='utf-8')
    print('FROZEN',len(verify_freeze()['files_sha256']));print('OUTPUT',out)

if __name__=='__main__':main()
