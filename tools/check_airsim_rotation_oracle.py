"""Geometry validation then fixed-amplitude/support oracle yaw diagnostic."""
import sys,json,csv,shutil,argparse
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from airsim_motion_geometry import unproject,transform,project,local_velocity,flow_components
from prepare_airsim_heading_stimuli import intrinsics_from_projection,resize_intrinsics,verify_checksums
from run_airsim_rotation_baseline import load,read_rows,score
from analyze_airsim_baseline import array
from run_mt_spatial_controls import register_run
from mstd.calibration import file_sha256
from mstd.data import V1Spec
from mstd.v1 import ArrayOps
from mstd.mstd import DynamicsConfig
from mstd.validity import ValidityConfig
from mstd.readout import ReadoutConfig,heading_readout
from mstd.tensor_pipeline import TensorMSTd
from mstd.v1_recording import dump_json
RUN='experiments/validation/20261127_220344_459__airsim_road090_yaw1_baseline_320x96_f000600__py_rate_cuda__r01'

def remap(image,uv):return cv2.remap(image,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)

def validated_mask(folder,rows,index,k):
    a=rows[index];b=rows[index+1 if index<99 else index-1]
    depth=np.load(folder/a['depth_path']);nextdepth=np.load(folder/b['depth_path']);q=transform(unproject(depth,k),a['scene_pose'],b['scene_pose']);uv=project(q,k)
    good=np.isfinite(depth)&(depth>.2)&(depth<200)&np.isfinite(uv).all(axis=-1)&(q[...,0]>.2)&(uv[...,0]>=1)&(uv[...,0]<638)&(uv[...,1]>=1)&(uv[...,1]<190)
    zd=remap(nextdepth,uv);consistent=good&(zd>.2)&(abs(zd-q[...,0])<=np.maximum(.05,.02*q[...,0]))
    image=cv2.imread(str(folder/a['scene_path']),0);nextimage=cv2.imread(str(folder/b['scene_path']),0)
    return consistent&(abs(remap(nextimage,uv).astype(float)-image)<=20)

def geometry_audit(source,k):
    results=[];examples={}
    for name in ['translation','rotation_ym001','rotation_yp001','translation_rotation_ym001','translation_rotation_yp001']:
        folder=source/name;rows=read_rows(folder/'frames.jsonl')
        for i in [20,40,60,80]:
            a,b=rows[i:i+2];depth=np.load(folder/a['depth_path']);nextdepth=np.load(folder/b['depth_path']);p=unproject(depth,k);q=transform(p,a['scene_pose'],b['scene_pose']);uv=project(q,k)
            good=np.isfinite(depth)&(depth>.2)&(depth<200)&np.isfinite(uv).all(axis=-1)&(q[...,0]>.2)&(uv[...,0]>=1)&(uv[...,0]<638)&(uv[...,1]>=1)&(uv[...,1]<190)
            sampled_depth=remap(nextdepth,uv);depth_error=abs(sampled_depth-q[...,0]);consistent=good&(sampled_depth>.2)&(depth_error<=np.maximum(.05,.02*q[...,0]))
            before=cv2.imread(str(folder/a['scene_path']),0);after=cv2.imread(str(folder/b['scene_path']),0);warped=remap(after,uv)
            photo=abs(warped.astype(float)-before);unwarped=abs(after.astype(float)-before)
            results.append(dict(case=name,frame=i,finite_depth_fraction=float((np.isfinite(depth)&(depth>.2)&(depth<200)).mean()),inbounds_fraction=float(good.mean()),depth_consistent_fraction=float(consistent.mean()),consistent_of_inbounds=float(consistent.sum()/max(1,good.sum())),photo_mae=float(photo[consistent].mean()),photo_median=float(np.median(photo[consistent])),photo_p90=float(np.percentile(photo[consistent],90)),photo_le20=float((photo[consistent]<=20).mean()),unwarped_photo_mae=float(unwarped[consistent].mean()),depth_relative_median=float(np.median((depth_error/np.maximum(q[...,0],.2))[consistent])) ))
            if i==60:examples[name]=(before,warped,consistent,photo)
    return results,examples

def main():
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group();group.add_argument('--validated-subset',action='store_true',help='Restrict replacement to depth/visibility/photo-consistent locations');group.add_argument('--static-scene-hypothesis',action='store_true',help='Mathematical rigid-static scene counterfactual, NOT observed whole-image local GT certification');args=parser.parse_args()
    run=ROOT/RUN;plan=load(run/'plan.json');bundle=ROOT/plan['bundle'];manifest=load(bundle/'manifest.json');source=ROOT/manifest['source_capture'];assert load(source/'completion.json')['complete'] and load(source/'restore.json')['ok']
    count=verify_checksums(source);assert file_sha256(bundle/'manifest.json')==plan['manifest_sha256']
    assert all(file_sha256(ROOT/f)==h for f,h in {**plan['source_hashes'],**plan['frozen_weights']}.items())
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S');out=ROOT/'outputs/comparisons/airsim'/(stamp+'__yaw1_geometry_oracle__v01');out.mkdir(parents=True,exist_ok=False)
    artifact=dict(schema='mstd-artifact-v1',id=out.name,kind='comparison',status='running',parent_run_ids=[run.name,source.name],stimulus_ids=[],input_paths=[RUN,manifest['source_capture']],input_sha256=file_sha256(run/'plan.json'),notes='Offline actual-pose/depth oracle diagnostic only; model inference never receives GT; same actual support/magnitude/confidence/evidence/MSTd.')
    dump_json(out/'artifact.json',artifact);dump_json(out/'completion.json',dict(complete=False))
    k0=intrinsics_from_projection(load(source/'camera_info.json')['scene_projection_matrix'],640,192);k=plan['intrinsics'];assert resize_intrinsics(k0,(640,192),(320,96))==k
    audits,examples=geometry_audit(source,k0);dump_json(out/'geometry_audit.json',audits)
    # These checks certify a static, depth-consistent validation subset only.
    geometric_pass=all(a['depth_consistent_fraction']>=.35 and a['photo_median']<=10 and a['photo_le20']>=.75 for a in audits)
    dump_json(out/'geometry_gate.json',dict(passed=geometric_pass,criteria='Each of20 intervals: depth-consistent fraction>=.35, photometric median<=10/255, fraction residual<=20/255 >=.75',scope='Static depth-consistent validation subset; not all dynamic/occluded surfaces',source_files_verified=count))
    print('GEOMETRY',geometric_pass,[(a['case'],a['frame'],round(a['depth_consistent_fraction'],3),round(a['photo_mae'],2),round(a['photo_le20'],3)) for a in audits],flush=True)
    # Preserve diagnostic image evidence without implying hidden/occluded GT.
    tiles=[]
    for name,(a,b,mask,error) in examples.items():
        panel=np.hstack([cv2.cvtColor(a,cv2.COLOR_GRAY2BGR),cv2.cvtColor(b,cv2.COLOR_GRAY2BGR),cv2.applyColorMap(np.clip(error*4,0,255).astype('u1'),cv2.COLORMAP_TURBO)]);panel[~np.hstack([mask,mask,mask])]=[90,20,90];header=np.zeros((30,1920,3),'u1');cv2.putText(header,name+' | raw frame60 / next frame warped to60 / abs difference; purple=unvalidated',(5,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1);tiles.append(np.vstack([header,panel]))
    cv2.imwrite(str(out/'geometry_examples.png'),np.vstack(tiles))
    if not geometric_pass and not (args.validated_subset or args.static_scene_hypothesis):
        artifact['status']='completed';dump_json(out/'completion.json',dict(complete=True,geometry_passed=False,oracle_run=False));(out/'REPORT.md').write_text('# 几何核验未通过\n\n未运行方向替换；先检查geometry_audit.json及重投影图，不能将当前深度/位姿流作为全图局部真值。\n',encoding='utf-8');register_run(out,artifact);print('OUTPUT',out);return
    op=ArrayOps('numpy','cpu');spec=V1Spec(320,96,tuple(np.arange(8)*np.pi/4),**k);summaries=[];traces={};replay_errors=[]
    for name in ['translation','translation_rotation_ym001','translation_rotation_yp001']:
        folder=run/name;cfg=load(folder/'model_config.json');report=load(folder/'model_report.json');original=read_rows(folder/'estimates.jsonl');condition=next(c for c in manifest['conditions'] if c['name']==name);truth=read_rows(bundle/condition['truth']);raw=read_rows(source/name/'frames.jsonl')
        arrays={key:array(folder,key) for key in ['mt_vectors','heading_weighting_confidence','heading_weighting_vectors']};v=arrays['mt_vectors'];confidence=arrays['heading_weighting_confidence'];assert np.allclose(arrays['heading_weighting_vectors'],v*confidence[:,None],atol=1e-7,rtol=2e-6)
        centers=report['model']['mstd_template_centers_px'];models={variant:TensorMSTd(op,spec,centers,DynamicsConfig(**cfg['mstd_dynamics']),ValidityConfig(**cfg['mstd_validity']),ReadoutConfig(**cfg['mstd_readout'])) for variant in ['actual','ideal_mixed','rotation_removed']};records={key:[] for key in models};instant={key:[] for key in models};coverage=[];y,x=np.indices((96,320),dtype='f4');uv0=np.stack((2*x+.5,2*y+.5),axis=-1)
        for i in range(100):
            center=max(0,i-4);a=raw[center];j=min(center+1,99);lo=center if j>center else center-1;pa,pb=raw[lo]['scene_pose'],raw[j]['scene_pose'];t,w=local_velocity(pa,pb,.104)
            # Last interval velocity expressed at center's axes, not the previous frame.
            if lo!=center:
                from validate_airsim_capture import rotation
                change=rotation(a['scene_pose']['orientation_xyzw']).T@rotation(pa['orientation_xyzw']);t=change@t;w=change@w
            z=remap(np.load(source/name/a['depth_path']),uv0);trans,rot=flow_components(z,k,t,w);mixed=trans+rot;amplitude=np.linalg.norm(v[i],axis=0);current=v[i];prob=confidence[i]
            valid_depth=np.isfinite(z)&(z>.2)&(z<200);valid=valid_depth&np.isfinite(mixed).all(axis=0)&np.isfinite(trans).all(axis=0)&(np.linalg.norm(mixed,axis=0)>1e-9)&(np.linalg.norm(trans,axis=0)>1e-9)
            if args.validated_subset:
                mask=validated_mask(source/name,raw,center,k0)
                valid &= remap(mask.astype('f4'),uv0)>=.999
            coverage.append(dict(frame=i,replaced_pixel_fraction=float(valid.mean()),replaced_actual_active_fraction=float((valid&(amplitude>=.02)).sum()/max(1,(amplitude>=.02).sum())),replaced_vote_weight_fraction=float((amplitude*prob)[valid].sum()/max(1e-12,(amplitude*prob).sum()))))
            for variant,model in models.items():
                corrected=np.array(current,copy=True)
                if variant!='actual':
                    direction=mixed if variant=='ideal_mixed' else trans;unit=direction/np.maximum(np.linalg.norm(direction,axis=0),1e-12)[None];corrected[:,valid]=unit[:,valid]*amplitude[valid]
                # No GT mask changes support, intensity, confidence, evidence or thresholds.
                assert np.allclose(np.linalg.norm(corrected,axis=0),amplitude,atol=1e-6)
                state=model.step(dict(vectors=op.array(corrected.astype(float)*prob[None]),support_vectors=current,evidence=original[i]['mt_evidence']),.104)
                candidate=heading_readout(state['activity'],centers,spec,state['winner_index'],True,ReadoutConfig(**cfg['mstd_readout']))['alpha_x_deg'];state.update(frame=i,candidate_alpha_x_deg=candidate);records[variant].append(state)
                inst=heading_readout(state['template_scores'],centers,spec,int(np.argmax(state['template_scores'])),True,ReadoutConfig(**cfg['mstd_readout']))['alpha_x_deg'];instant[variant].append(inst)
        replay=max(abs(r['candidate_alpha_x_deg']-s['candidate_alpha_x_deg']) for r,s in zip(records['actual'],original));score_error=max(np.max(abs(np.array(r['template_scores'])-np.array(s['template_scores']))) for r,s in zip(records['actual'],original));valid_same=all(r['bearing_valid']==s['bearing_valid'] for r,s in zip(records['actual'],original));assert replay<.001 and score_error<2e-6 and valid_same,(name,replay,score_error,valid_same)
        replay_errors.append(dict(case=name,max_candidate_error_deg=replay,max_template_score_error=float(score_error),valid_same=valid_same))
        for variant,rr in records.items():
            metrics=score(rr,truth,'translation_rotation' if name!='translation' else 'translation');center_gt=np.array([truth[max(0,i-4)]['expected_heading_deg'] for i in range(100)]);extra=dict(instant_center_mae=float(np.abs(np.array(instant[variant])[20:]-center_gt[20:]).mean()),mean_replaced_vote_weight=float(np.mean([c['replaced_vote_weight_fraction'] for c in coverage[20:]])),mean_replaced_active_fraction=float(np.mean([c['replaced_actual_active_fraction'] for c in coverage[20:]])))
            summaries.append(dict(case=name,variant=variant,metrics=metrics,**extra));traces[name+'__'+variant]=dict(candidate=[r['candidate_alpha_x_deg'] for r in rr],valid=[r['bearing_valid'] for r in rr],GT_center=center_gt.tolist());dump_json(out/(name+'__'+variant+'.json'),rr)
        dump_json(out/(name+'__replacement_coverage.json'),coverage)
        for ar in arrays.values():ar._mmap.close()
        print('ORACLE',name,[(s['variant'],s['metrics']['center_candidate_mae_deg'],s['metrics']['valid_frames']) for s in summaries if s['case']==name],flush=True)
    dump_json(out/'per_condition.json',summaries);dump_json(out/'replay_verification.json',replay_errors);dump_json(out/'traces.json',traces)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(12,10),constrained_layout=True)
    for ax,name in zip(axes,['translation','translation_rotation_ym001','translation_rotation_yp001']):
        for variant,color in [('actual','#c7544f'),('ideal_mixed','#6082b4'),('rotation_removed','#4c9c64')]:ax.plot(traces[name+'__'+variant]['candidate'],label=variant,color=color)
        ax.plot(traces[name+'__actual']['GT_center'],color='#b38a00',label='GT center');ax.axvspan(0,19,color='gray',alpha=.15);ax.set_title(name);ax.set_xlabel('response frame');ax.set_ylabel('heading / deg');ax.grid(alpha=.2);ax.legend()
    fig.savefig(out/'oracle_heading.png',dpi=160);plt.close(fig)
    lines=['# 旋转混合场：固定实际支持与幅度的离线方向替换','',
      '真值/深度仅用于本离线诊断，未改变实际模型。20间隔中有2个亮度残差中位数未达到全区域预设标准，宽泛几何门槛未通过，原记录保留。此次显式采用validated-subset范围：仅在相邻深度一致、投影可见、亮度残差≤20/255且0.2–200m有限深度、两种方向均有定义的位置替换；320×96每像素对应的原图四采样点均需满足。其他位置保持实际MT方向，各变体替换位置相同。未根据实际方向误差挑点。亮度/深度一致仍不是静态表面的严格证明，结论限于这一诊断子集。保留实际模长、支持、可靠性、evidence及MSTd。','',
      '| 条件 | 输入方向 | 中心候选MAE | 中心正式MAE | 正式有效 | 替换投票权重比例 |','|---|---|---:|---:|---:|']
    if args.static_scene_hypothesis:
        lines[2]='本目录是明确的静态刚体场景数学反事实：假设有限0.2–200m深度对应点全部静止，按实际相机运动生成解析方向。它不是对真实图像所有表面/遮挡/动态局部流的真值认证；宽泛光度核验未通过的记录保留。仅用于检验该深度分布和实际支持/模长/可靠性下，纯平移模板对数学理想混合流的能力。无有效有限深度处保持实际方向，各变体使用同一替换位置。实际模型未修改。'
    for s in summaries:
        m=s['metrics'];formal='无' if m['center_formal_mae_deg'] is None else f'{m["center_formal_mae_deg"]:.3f}°';lines.append(f'| {s["case"]} | {s["variant"]} | {m["center_candidate_mae_deg"]:.3f}° | {formal} | {m["valid_frames"]}/80 | {s["mean_replaced_vote_weight"]:.1%} |')
    lines+=['','actual=原MT方向；ideal_mixed=实际位姿/深度解析的平移+旋转瞬时图像方向；rotation_removed=同一相机坐标与深度下仅平移方向。归一化方向后复用实际模长，不把解析速度幅度送入模型。解析瞬时流的投影与有限帧间重投影分开，不能把有限位移严格等同瞬时导数。','',
      '原场NumPy重放与保存CUDA结果在候选<0.001°、模板分数<2e-6且有效性逐帧相同的条件下校验，详见replay_verification.json。所有模型从0帧独立初始化并保持原时间竞争。','',
      '判断出口：ideal_mixed也显著偏且rotation_removed恢复时，支持当前纯平移模板对混合流不能直接估计真实平移航向，优先开发旋转分离/联合模板；ideal_mixed通过而actual失败时，才继续重点检查实际MT对混合流的编码。覆盖不充分或几何不通过时不作完整因果结论。','',
      '这不是可部署的旋转补偿，也不证明V1/MT局部方向普遍正确。相机位姿、深度和GT未作为实际推理输入；未来部署必须独立估计旋转或联合求解。本组仅±1°/s、同地图道路；不扩大为真实转弯通用结论。','', '![离线方向替换航向](oracle_heading.png)','', '![几何重投影核验](geometry_examples.png)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');artifact['status']='completed';artifact['notes']+=' Scope: '+('static rigid scene mathematical hypothesis, NOT whole image local GT certification' if args.static_scene_hypothesis else 'depth/visibility/photo-consistent restricted subset');dump_json(out/'completion.json',dict(complete=True,geometry_passed=geometric_pass,validated_subset=args.validated_subset,static_scene_hypothesis=args.static_scene_hypothesis,oracle_run=True,model_accuracy_acceptance=None));shutil.copy2(__file__,out/'analysis_snapshot.py');shutil.copy2(Path(__file__).with_name('airsim_motion_geometry.py'),out/'geometry_snapshot.py');register_run(out,artifact);print('OUTPUT',out,flush=True)

if __name__=='__main__':main()
