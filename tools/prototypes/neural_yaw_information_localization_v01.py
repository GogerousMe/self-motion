"""Paired image / signed V1 / rate V1 information localization, not a new model."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import shutil
import sys
import time
from pathlib import Path
from datetime import datetime,timedelta,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'cache/time_acceptance_python_deps'),str(ROOT/'src'),str(ROOT/'tools/prototypes')]
import numpy as np
import cv2
from neural_relative_yaw_probe_v01 import load,dump,sha,metrics
from neural_yaw_texture_check_v01 import W,H,FX,append_registry
from neural_yaw_local_field_check_v01 import POSITIONS
from neural_yaw_depth_time_check_v01 import world_points
from neural_yaw_reliability_filter_audit_v01 import SAMPLE_XY,weighted_solve
from mstd.v1 import MotionEnergyV1
from mstd.v1_recording import iter_stimulus
from mstd.constraint_direction_readout import RateConstraints
from mstd.v1_tensor_probe import TensorProbe,EXPONENTS

DT=.104
STAGES=['image_lk','image_gradient','v1_linear','v1_rate']


def enough(mask):
    grid=mask.reshape(4,8)
    return bool(mask.sum()>=12 and np.count_nonzero(grid.any(0))>=4 and np.count_nonzero(grid.any(1))>=3)


def tensor_motion(tensor,active):
    t=tensor/np.maximum(np.linalg.norm(tensor,axis=1,keepdims=True),1e-30)
    ids={e:i for i,e in enumerate(EXPONENTS)};order=[(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
    a=np.stack([t[:,ids[(x+1,y,z)]] for x,y,z in order],-1)
    b=np.stack([t[:,ids[(x,y+1,z)]] for x,y,z in order],-1)
    d=-np.stack([t[:,ids[(x,y,z+1)]] for x,y,z in order],-1);w=np.array([1,2,1,2,2,1])
    j=np.stack([(w*a*a).sum(-1),(w*a*b).sum(-1),(w*b*b).sum(-1),(w*a*d).sum(-1),(w*b*d).sum(-1)],-1).reshape(32,9,5).mean(1)
    aa,ab,bb,ac,bc=j.T;trace=aa+bb;ridge=1e-6*np.maximum(trace,1e-12);det=np.maximum((aa+ridge)*(bb+ridge)-ab*ab,1e-30)
    field=np.stack([((bb+ridge)*ac-ab*bc)/det,((aa+ridge)*bc-ab*ac)/det],-1)
    ratio=(trace-np.sqrt(np.maximum((aa-bb)**2+4*ab*ab,0)))/2/np.maximum(trace,1e-30)
    mask=(trace>=1e-6)&(ratio>=.01)&active
    return field,mask


def lk_flow(first,last):
    a=POSITIONS.astype('f4').reshape(-1,1,2)
    kwargs=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01),minEigThreshold=1e-4)
    b,status,_=cv2.calcOpticalFlowPyrLK(first,last,a,None,**kwargs)
    if b is None:return np.zeros((32,2)),np.zeros(32,dtype=bool)
    finite=np.isfinite(b).all(axis=(1,2));safe=b.copy();safe[~finite]=a[~finite]
    back,sback,_=cv2.calcOpticalFlowPyrLK(last,first,safe,None,**kwargs)
    if back is None:return (safe-a).reshape(32,2)/2,np.zeros(32,dtype=bool)
    b2=safe.reshape(32,2);fb=np.linalg.norm(back.reshape(32,2)-a.reshape(32,2),axis=1)
    mask=(status[:,0]>0)&(sback[:,0]>0)&finite&(fb<=.5)&(b2[:,0]>=1)&(b2[:,0]<W-1)&(b2[:,1]>=1)&(b2[:,1]<H-1)
    return (b2-a.reshape(32,2))/2,mask


def image_gradient_flow(first,last):
    # Different image-side diagnostic, no V1 temporal kernels; two-frame mean-rate label.
    a=cv2.GaussianBlur(first.astype('f8')/255,(0,0),1.)
    b=cv2.GaussianBlur(last.astype('f8')/255,(0,0),1.)
    mid=(a+b)/2;gx=cv2.Sobel(mid,cv2.CV_64F,1,0,ksize=3,scale=1/8)
    gy=cv2.Sobel(mid,cv2.CV_64F,0,1,ksize=3,scale=1/8);d=-(b-a)/2
    box=lambda v:cv2.boxFilter(v,-1,(9,9),normalize=True,borderType=cv2.BORDER_REFLECT_101)
    xx,xy,yy,xt,yt=[box(v) for v in [gx*gx,gx*gy,gy*gy,gx*d,gy*d]]
    px,py=POSITIONS.T;aa,ab,bb,ac,bc=[v[py,px] for v in [xx,xy,yy,xt,yt]];trace=aa+bb
    ridge=1e-6*np.maximum(trace,1e-12);det=np.maximum((aa+ridge)*(bb+ridge)-ab*ab,1e-30)
    field=np.stack([((bb+ridge)*ac-ab*bc)/det,((aa+ridge)*bc-ab*ac)/det],-1)
    ratio=(trace-np.sqrt(np.maximum((aa-bb)**2+4*ab*ab,0)))/2/np.maximum(trace,1e-30)
    return field,(trace>=1e-8)&(ratio>=.01)


def oracle_field(info,poses,p):
    center=poses[p-4];world=world_points(info['layout'],center['angle_deg'],center['position_x_m'],POSITIONS)
    def project(pose):
        a=np.deg2rad(pose['angle_deg']);x=world[:,0]-pose['position_x_m'];z=world[:,2]
        xc=np.cos(a)*x-np.sin(a)*z;zc=np.sin(a)*x+np.cos(a)*z
        return np.stack([FX*xc/zc,FX*world[:,1]/zc],-1)
    return (project(poses[p-3])-project(poses[p-5]))/2


def summarize(rows,key,valid_key):
    selected=[r for r in rows if r[valid_key]]
    return dict(frames=len(rows),valid=len(selected),coverage=len(selected)/len(rows),
        metrics=None if not selected else metrics(np.array([r[key] for r in selected]),np.array([r['gt'] for r in selected])))


def main():
    started=time.perf_counter();cv2.setNumThreads(1)
    parent=ROOT/'experiments/validation/20261201_173226__neural_yaw_transition_fresh__numpy_cpu__r01'
    art=load(parent/'artifact.json');bundle=ROOT/art['input_paths'][0];manifest=load(bundle/'manifest.json')
    info={r['sequence']:r for r in load(parent/'per_sequence_results.json')}
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');rid=f'{stamp}__neural_yaw_information_localization__numpy_cpu__r01'
    out=ROOT/'experiments/validation'/rid;out.mkdir(exist_ok=False)
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'];assert all(sha(ROOT/p)==h for p,h in freeze.items())
    plan=dict(id=rid,parent_run=parent.name,source_sha256=sha(Path(__file__)),backend='numpy_cpu',numpy=np.__version__,opencv=cv2.__version__,
        inputs='same16 sequences, fixed frames20..95,32 positions',target='actual interval p-5..p-3, .208sec, mean yaw rate',
        image_lk='win15,pyramid2,30iter,.01eps,minEig1e-4,FB<=.5px',image_gradient='sigma1,Sobel3,9x9 normal eq,spatial trace>=1e-8,eigenratio>=.01',
        V1='frozen original only; signed steering inverse vs nonnegative rates magnitude recovery, same local normal equations',
        support='image methods only endpoints p-5,p-3; V1 causal9 images p-8..p; same label but different temporal input supports, disclosed',
        spatial_readout='all methods same horizontal-translation/yaw Huber.02 geometry, binary support masks; no label-conditioned fit or clipping',
        comparison='report own coverage, common frame/position subset, exact-field oracle and unsigned steering retention; no GT parameter tuning',
        V1_support='trace>=1e-6,eigenratio>=.01; signed absolute activity>=1e-9,rate activity>=1e-6; >=12points,3rows,4cols',
        limits=['fixed probes cannot prove mathematical sufficiency/absence','local motion under occlusion may be undefined/unobservable from images','common subset uses probe masks for score-only comparison','no learned or deployed rotation branch'],freeze=freeze)
    dump(out/'plan.json',plan);shutil.copy2(__file__,out/'source_snapshot.py');print('OUTPUT',out.relative_to(ROOT).as_posix(),flush=True)
    probe=TensorProbe();solver=RateConstraints();records=[];all_fields={s:[] for s in STAGES};all_masks={s:[] for s in STAGES};true_fields=[];index=[]
    max_baseline_delta=0.;linears=[];recovered=[]
    for c in manifest['conditions']:
        print('LOCALIZE',c['name'],flush=True);meta=info[c['name']]
        dat=bundle/c['dat'];assert sha(dat)==c['sha256'];images=[im.copy() for _,im in iter_stimulus(dat)]
        poses=load(bundle/c['poses']);saved=np.load(ROOT/c['response_path']/'local_v1_rates.npz')['rates']
        model=MotionEnergyV1(W,H,DT)
        for p,image in enumerate(images):
            state=model.step(image,p*DT,return_stages=p>=20)
            if p<20:continue
            linear=np.stack([state['linear'][0,:,y,x] for x,y in SAMPLE_XY]);rates=np.stack([state['rates'][0,:,y,x] for x,y in SAMPLE_XY])
            delta=float(np.max(abs(rates.reshape(32,9,28)-saved[p-20])));max_baseline_delta=max(max_baseline_delta,delta);assert delta<1e-6
            lt=probe.linear(linear);rt,phase=solver.recover(rates)
            sf,sm=tensor_motion(lt,np.mean(abs(linear).sum(1).reshape(32,9),1)>=1e-9)
            rf,rm=tensor_motion(rt,np.mean(rates.sum(1).reshape(32,9),1)>=1e-6)
            lf,lm=lk_flow(images[p-5],images[p-3]);gf,gm=image_gradient_flow(images[p-5],images[p-3])
            fields=dict(image_lk=lf,image_gradient=gf,v1_linear=sf,v1_rate=rf);masks=dict(image_lk=lm,image_gradient=gm,v1_linear=sm,v1_rate=rm)
            common=np.logical_and.reduce(list(masks.values()));truth=oracle_field(meta,poses,p)
            gt=(poses[p-3]['angle_deg']-poses[p-5]['angle_deg'])/(2*DT)
            image_pair_rich=poses[p-5]['texture_available'] and poses[p-3]['texture_available']
            full_rich=all(poses[q]['texture_available'] for q in range(p-8,p+1));full_blank=all(not poses[q]['texture_available'] for q in range(p-8,p+1))
            stratum='rich_9frames' if full_rich else ('blank_9frames' if full_blank else ('history_mixed_image_pair_rich' if image_pair_rich else 'image_pair_texture_loss'))
            row=dict(sequence=c['name'],frame=p,gt=float(gt),family=meta['family'],layout=meta['layout'],loss=meta['loss'],speed=meta['speed'],stratum=stratum,
                     common_valid=enough(common),common_points=int(common.sum()))
            for s in STAGES:
                valid=enough(masks[s]);row[s+'__valid']=valid
                row[s+'__yaw']=weighted_solve(fields[s],masks[s].astype(float)) if valid else None
                row[s+'__points']=int(masks[s].sum());row[s+'__epe']=float(np.linalg.norm(fields[s][masks[s]]-truth[masks[s]],axis=1).mean()) if masks[s].any() else None
                row[s+'__common_yaw']=weighted_solve(fields[s],common.astype(float)) if enough(common) else None
                row[s+'__common_epe']=float(np.linalg.norm(fields[s][common]-truth[common],axis=1).mean()) if common.any() else None
                all_fields[s].append(fields[s]);all_masks[s].append(masks[s])
            row['oracle__common_yaw']=weighted_solve(truth,common.astype(float)) if enough(common) else None
            # Exact coding audit: sqrt rates should retain unsigned steering measurements.
            lin_norm=linear/np.maximum(np.linalg.norm(linear,axis=1,keepdims=True),1e-30)
            sqrt=np.sqrt(rates);rate_norm=sqrt/np.maximum(np.linalg.norm(sqrt,axis=1,keepdims=True),1e-30)
            active=(np.linalg.norm(linear,axis=1)>1e-9)&(rates.sum(1)>1e-6)
            row['unsigned_measurement_error']=None if not active.any() else float(np.linalg.norm(abs(lin_norm[active])-rate_norm[active],axis=1).mean())
            a=lt/np.maximum(np.linalg.norm(lt,axis=1,keepdims=True),1e-30);b=rt/np.maximum(np.linalg.norm(rt,axis=1,keepdims=True),1e-30)
            row['tensor_sign_invariant_error']=None if not active.any() else float(np.minimum(np.linalg.norm(a-b,axis=1),np.linalg.norm(a+b,axis=1))[active].mean())
            row['rate_linear_field_difference']=float(np.linalg.norm(sf-rf,axis=1).mean())
            records.append(row);true_fields.append(truth);index.append(dict(sequence=c['name'],frame=p));linears.append(lt);recovered.append(rt)
    np.savez_compressed(out/'paired_fields_and_tensors.npz',**{s:np.asarray(v) for s,v in all_fields.items()},**{s+'_mask':np.asarray(v) for s,v in all_masks.items()},scoring_true=np.asarray(true_fields),signed_tensor=np.asarray(linears),rate_tensor=np.asarray(recovered),positions=POSITIONS)
    dump(out/'per_frame.json',records);dump(out/'array_frame_index.json',index)
    summary={}
    for stratum in ['all','rich_9frames','blank_9frames','history_mixed_image_pair_rich','image_pair_texture_loss']:
        rr=records if stratum=='all' else [r for r in records if r['stratum']==stratum]
        summary[stratum]={}
        for s in STAGES:
            own=summarize(rr,s+'__yaw',s+'__valid');common=summarize(rr,s+'__common_yaw','common_valid')
            valid=[r for r in rr if r[s+'__valid']];cv=[r for r in rr if r['common_valid']]
            summary[stratum][s]=dict(own_support=own,common_support=common,
                mean_local_epe=None if not valid else float(np.mean([r[s+'__epe'] for r in valid])),
                common_local_epe=None if not cv else float(np.mean([r[s+'__common_epe'] for r in cv])))
        summary[stratum]['oracle_common']=summarize(rr,'oracle__common_yaw','common_valid')
    dump(out/'results.json',summary)
    dump(out/'encoding_retention.json',dict(active_measurement_error_mean=float(np.mean([r['unsigned_measurement_error'] for r in records if r['unsigned_measurement_error'] is not None])),
        tensor_sign_invariant_error_mean=float(np.mean([r['tensor_sign_invariant_error'] for r in records if r['tensor_sign_invariant_error'] is not None])),
        baseline_raw_patch_max_abs_difference=max_baseline_delta))
    assert all(sha(ROOT/p)==h for p,h in freeze.items())
    lines=['# 同数据图像—V1线性—V1率响应信息定位','',
        '固定16段新种子开发数据、1216端点、同一0.208秒GT区间和32个位置。图像侧分别使用LK及一阶亮度约束，V1侧使用signed与率恢复。',
        '图像诊断输入中心区间两端，V1输入九帧历史；标签相同不等于时间支持相同。图像算法失败不能直接证明图像无信息，V1探针失败也不能直接证明V1无信息。',
        '空间读出为同一水平平移/偏航解析Huber拟合，不输入位姿/深度；仅评分oracle使用实际合成位姿与深度。',
        '先独立报告每阶段覆盖率，再报告所有阶段共同位置/端点；共同子集用于诊断，不是可部署V1有效性规则。','',
        '| 类型 | 阶段 | 自身有效/总数 | 自身MAE°/s | 共同端点 | 共同MAE | 共同局部EPE px/frame |','|---|---|---:|---:|---:|---:|---:|']
    for stratum,ss in summary.items():
        for stage in STAGES:
            a=ss[stage];own=a['own_support'];common=a['common_support'];om=own['metrics'];cm=common['metrics']
            lines.append(f"| {stratum} | {stage} | {own['valid']}/{own['frames']} | {None if om is None else om['mae']} | {common['valid']} | {None if cm is None else cm['mae']} | {a['common_local_epe']} |")
    lines+=['','自身支持不同，不可只比较各自有效样本的均值。共同子集仍有选择限制；空白/失配的缺失单列，未补0。',
        '分层使用合成纹理可见性标签仅用于评分，不进入估计。尤其历史仍混有遮挡但中心图像对已恢复时，差异可能来自时间支持及局部运动假设，并非数学上信息消失。',
        '幅值/符号恢复检查见encoding_retention.json；全局符号不影响常流方程。这里验证特定编码可恢复性，不证明任意下游任务充分。',
        '本轮不调滤波器、不加保护、不追求通过；结论用于决定下一定位任务，不能称旋转分支已实现或独立验收通过。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'completion.json',dict(complete=True,sequences=16,paired_endpoints=len(records),frozen_files_unchanged=True,elapsed_s=time.perf_counter()-started))
    artifact=dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=[parent.name],stimulus_ids=art['stimulus_ids'],input_paths=art['input_paths'],input_sha256=art['input_sha256'],notes='Fixed paired image/LK/gradient/signedV1/rateV1 information localization; no parameter tuning or model edits.')
    dump(out/'artifact.json',artifact)
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',parent_run_ids=parent.name,stimulus_ids=';'.join(art['stimulus_ids']),notes=artifact['notes']))
    print('COMPLETE',out.relative_to(ROOT).as_posix(),flush=True)


if __name__=='__main__':main()
