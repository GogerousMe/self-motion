import sys,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path('D:/A_Gorger/program/MSTD/code');sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from check_learned_heading import load
from mstd.v1_recording import dump_json
from mstd.readout_pooling import SpatialReadoutPool
from mstd.v1 import ArrayOps
from mstd.calibration import file_sha256
from run_mt_spatial_controls import register_run

def error(v,y):return np.degrees(np.arccos(np.clip((v*y).sum(1)/np.maximum(np.linalg.norm(v,axis=1)*np.linalg.norm(y,axis=1),1e-12),-1,1)))

def main():
    run=ROOT/'experiments/validation/20261123_162208__ground_readout_nonlinear__py_rate_cpu__r01';data=load(run/'summary.json');freeze=load(run/'freeze.json');models=load(run/'candidates.json');chosen=freeze['selected']
    assert file_sha256(run/'candidates.json')==freeze['candidates_sha256']
    old=ROOT/'experiments/validation/20261120_204922__ground_texture_localization__py_rate_cpu__r01'
    pool=SpatialReadoutPool(ArrayOps(),80,80,2);reproducer={};matched={}
    for folder in old.iterdir():
        if not folder.is_dir():continue
        a=np.load(folder/'samples.npz');raw=np.load(folder/'v1_f030.npy');xy=a['xy'];x=pool(raw)[:,:,xy[:,1],xy[:,0]].transpose(2,0,1).reshape(len(xy),84)
        m=models[chosen];features=x;v=np.tanh(np.clip((features-m['mean'])/m['scale'],-6,6)@np.array(m['w1'])+m['b1'])@np.array(m['w2'])+m['b2'] if m.get('kind')=='tanh84' else features@np.array(m['weights'])+m['bias'];y=a['gt']
        h=abs(y[:,0])/np.maximum(np.linalg.norm(y,axis=1),1e-12)>.5
        matched[folder.name]=dict(old_mae_deg=float(error(a['prediction'],y).mean()),candidate_mae_deg=float(error(v,y).mean()),
            old_horizontal_sign_accuracy=float((np.sign(a['prediction'][h,0])==np.sign(y[h,0])).mean()),candidate_horizontal_sign_accuracy=float((np.sign(v[h,0])==np.sign(y[h,0])).mean()))
    metrics=dict(selected=chosen,matched_original_frame=matched,by_split={})
    for split,rows in data.items():
        result={}
        for kind in ['original','balanced','ground_dots','texture']:
            subset=[r for r in rows if r['case']['kind']==kind and not r['case']['static']]
            if not subset:continue
            result[kind]={b:dict(local_mae_deg=float(np.mean([r['metrics'][b]['mae_deg'] for r in subset])),
                coverage=float(np.mean([r['metrics'][b]['gate_coverage'] for r in subset])),
                heading_candidate_mae_deg=float(np.mean([r['metrics'][b]['heading_candidate_mae_deg'] for r in subset])) if kind!='texture' else None,
                valid_frames=sum(r['metrics'][b]['valid_frames'] for r in subset) if kind!='texture' else None,
                total_frames=20*len(subset) if kind!='texture' else None) for b in ['old','linear84','nonlinear84']}
        metrics['by_split'][split]=result
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/localization'/f'{stamp}__ground_readout_nonlinear__v01';out.mkdir(parents=True,exist_ok=False)
    dump_json(out/'metrics.json',metrics);shutil.copy2(__file__,out/'review_snapshot.py')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained');kinds=['original','balanced','ground_dots','texture'];xx=np.arange(4)
    for offset,b,label,color in [(-.24,'old','Old frozen','#888888'),(0,'linear84','Linear84','#009c9c'),(.24,'nonlinear84','Nonlinear84','#dd922c')]:
        vals=[metrics['by_split']['test'][k][b]['local_mae_deg'] for k in kinds];bars=axes[0].bar(xx+offset,vals,.23,label=label,color=color);axes[0].bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
    axes[0].axhline(22.5,color='gray',ls='--');axes[0].set_xticks(xx,kinds);axes[0].set_ylabel('Local direction MAE (deg)');axes[0].set_title('Unseen seeds27001/27002, headings0 and +/-7');axes[0].legend(fontsize=8)
    for offset,b,label,color in [(-.18,'old','Old frozen','#888888'),(.18,chosen,'Calibration-selected candidate','#dd922c')]:
        vals=[metrics['by_split']['test'][k][b]['heading_candidate_mae_deg'] for k in kinds[:3]];bars=axes[1].bar(np.arange(3)+offset,vals,.35,label=label,color=color);axes[1].bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
    axes[1].set_xticks(np.arange(3),kinds[:3]);axes[1].set_ylabel('All-frame heading candidate MAE (deg)');axes[1].set_title('Same old amplitude, gate and MSTd');axes[1].legend(fontsize=8)
    fig.savefig(out/'candidate_summary.png',dpi=170);plt.close(fig)
    lines=['# 地面水平分量定位与读出候选','',
'本轮没有修改V1、旧运动门控或MSTd参数。比较同一84维V1特征的线性与非线性读出。非线性候选为32隐藏单元tanh，使用归档的相同训练样本，每条件最多512条，固定种子1284、L2=.0001、LBFGS上限150步。没有按测试结果选超参数。拟合使用局部方向真值作为监督标签，不输入真值航向、深度、速度或像素坐标。','',
'训练种子25001/25002、校准25003、测试27001/27002；训练航向0°/±10°，测试0°/±7°。同时包含八方向均匀平移纹理及静止回归。原14001/24001只是复现，不称为盲测。候选按校准宏平均方向误差选为 '+chosen+'，在测试前冻结；原模型默认配置未替换。','',
'## 原探针能说明什么','',
'旧模板探针在原地面纹理的匀速平移控制中也有约36–50°误差，因此其失败不能证明V1没有水平信息。点状控制中，探针约2–4°而冻结读出约24–25°，只能证明该点状条件下读出存在可利用信息损失。输入LK参考在原纹理角点位置约10–14°，说明不能把原输入简单判为完全无运动信息。LK是图像参考，不是新MT模型。','',
'横向梯度增强纹理没有自动改善原读出。点状输入同时改变稀疏性和视网膜点尺度，不能将其收益全归为二维纹理。水平权重贡献大量抵消也不能独立证明投影错误。','',
'## 未见场景的完整对照','',
'| 输入 | 读出 | 局部方向MAE | 旧门控保留率 | 航向候选MAE | 正式有效帧 |',
'|---|---|---:|---:|---:|---:|']
    for kind,r in metrics['by_split']['test'].items():
        for b,m in r.items():lines.append(f'| {kind} | {b} | {m["local_mae_deg"]:.3f}° | {m["coverage"]:.1%} | '+('--' if m['heading_candidate_mae_deg'] is None else f'{m["heading_candidate_mae_deg"]:.3f}°')+' | '+('--' if m['valid_frames'] is None else f'{m["valid_frames"]}/{m["total_frames"]}')+' |')
    lines+=['','航向对照只替换方向，保留旧向量模长、旧门控、支持量和MSTd阈值。候选误差含拒绝帧；有效率不足不能用较小候选误差抵消。上述保留率是原门控的局部运动支持，不是新读出新增覆盖。','',
'## 原失败帧：相同612个位置','',
'| 场景 | 旧方向误差 | 所选候选误差 | 水平符号正确率：旧→候选 |',
'|---|---:|---:|---:|']
    for name,m in matched.items():lines.append(f'| {name} | {m["old_mae_deg"]:.3f}° | {m["candidate_mae_deg"]:.3f}° | {m["old_horizontal_sign_accuracy"]:.1%} → {m["candidate_horizontal_sign_accuracy"]:.1%} |')
    lines+=['','该表仅为原失败帧的修复复现。不能用它替代未见种子、非零航向和均匀平移回归。','',
'## 是否可以称为修复','',
'应同时检查原纹理局部误差≤22.5°、覆盖≥95%、航向误差≤2°及正式有效率≥95%，并避免均匀平移退化。若局部方向仍超过门槛或原地面仍无有效航向，只能称为未通过的候选，不能宣布已修复。该对照检验可读出性，不证明V1所有条件均正确，也不等同于脉冲MT部署。','',
'原始响应与逐帧MSTd结果：`'+run.relative_to(ROOT).as_posix()+'`。candidates.json保存候选，freeze.json保存测试前选择。所有旧权重、旧数据与默认入口保持不变。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    register_run(out,dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='completed',parent_run_ids=[run.name],
        stimulus_ids=[],input_paths=[run.relative_to(ROOT).as_posix()],input_sha256=file_sha256(run/'candidates.json'),notes='Original-scene reproduction plus independent readout candidates; no default promotion without targets/regression.'))
    print(out);print(json.dumps(metrics['by_split']['test'],indent=2));print('original frame',matched)

if __name__=='__main__':main()
