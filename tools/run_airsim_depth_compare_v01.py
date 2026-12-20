"""Frozen local V1 replay and paired no-depth/reference/model depth yaw scoring."""
import argparse,shutil
from airsim_depth_common_v01 import *
from neural_yaw_analytic_repair_v01 import local_measurement,quality_weights,RateConstraints
from mstd.v1 import MotionEnergyV1
from run_neural_relative_yaw_spatial_v01 import verify_freeze,longest_run

def checked(root,name):
    if sha(root/name)!=load(root/'checksums.json')[name]:
        raise ValueError('prepared checksum mismatch '+name)
    return root/name

def summary(rows,key):
    pred=np.array([np.nan if r[key] is None else r[key] for r in rows])
    y=np.array([r['gt'] for r in rows])
    good=np.isfinite(pred)
    err=abs(pred[good]-y[good])
    zero=abs(y)<.01
    bad=good&zero&(abs(pred)>=.3)
    groups={r['case'] for r in rows}
    return dict(total=len(rows),valid=int(good.sum()),invalid=int((~good).sum()),zero_endpoints=int(zero.sum()),
        false=int(bad.sum()),mae=float(err.mean()) if err.size else None,
        p95=float(np.percentile(err,95)) if err.size else None,
        bias=float((pred[good]-y[good]).mean()) if err.size else None,
        moving_sign_correct=int((good&~zero&(pred*y>0)).sum()),moving_endpoints=int((~zero).sum()),
        longest_false=max(longest_run(bad[[r['case']==c for r in rows]]) for c in groups))

def run(prepared,result=None,responses=None):
    prepared=prepared.resolve()
    frozen=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(frozen)
    plan=load(checked(prepared,'plan.json'))
    manifest=load(checked(prepared,'image_manifest.json'))
    assert manifest['cases']==list(CASES)
    inputs={str(prepared/'plan.json'):sha(prepared/'plan.json')}
    with np.load(checked(prepared,'reference_and_gray.npz'),allow_pickle=False) as f:
        gray,ref,gt,xy=[f[n] for n in ('gray','reference_depth','gt_yaw','positions')]
        np.testing.assert_array_equal(f['source_frames'],np.arange(100))
    assert gray.shape==(6,100,48,160)
    out=ROOT/'experiments/validation'/(stamp()+'__airsim_depth_compare_160x48_f000600__py_rate_cpu__r01')
    out.mkdir(exist_ok=False)
    print(out,flush=True)
    dump(out/'plan.json',dict(prepared=str(prepared),result=str(result) if result else None,
        responses=str(responses) if responses else None,score_response_frames=[20,99],center_delay_frames=4,
        dt_s=DT,intrinsics=plan['intrinsics'],reference='DepthPlanar, center pixel nearest resize, static rigid diagnostic',
        model_invalid_depth='uniform inverse depth fallback on same local support; counted separately',
        support='local energy and conditioning mask, fixed quality, same all methods',numpy=np.__version__))
    rates=[]
    if responses:
        old=load(responses/'artifact.json')
        if old['prepared_images_sha256']!=sha(prepared/'airsim_images.npz'): raise ValueError('response source mismatch')
        with np.load(checked(responses,'local_v1_rates.npz')) as f:
            np.testing.assert_array_equal(f['positions'],xy)
            np.testing.assert_array_equal(f['source_frames'],np.arange(20,100))
            rates=f['rates']
        inputs[str(responses/'local_v1_rates.npz')]=sha(responses/'local_v1_rates.npz')
    else:
        for ci,c in enumerate(CASES):
            model=MotionEnergyV1(160,48,DT)
            seq=[]
            for p,image in enumerate(gray[ci]):
                raw=model.step(image,p*DT)
                if p>=20: seq.append(raw[0,:,xy[:,:,1].ravel(),xy[:,:,0].ravel()].reshape(32,9,28))
            rates.append(seq)
            print(c,'V1 complete',flush=True)
        rates=np.asarray(rates,dtype='f4')
    assert rates.shape==(6,80,32,9,28)
    np.savez_compressed(out/'local_v1_rates.npz',rates=rates,positions=xy,source_frames=np.arange(20,100),
                        timestamps_s=np.arange(20,100)*DT)
    dump(out/'recording_metadata.json',dict(units='Hz',layout='case_frame_location_patch_filter',cases=CASES,
        scale_index=0,source_frames=list(range(20,100)),timestamps_s=(np.arange(20,100)*DT).tolist(),
        provenance=MotionEnergyV1(160,48,DT).provenance()))
    maps=None
    if result:
        with np.load(result,allow_pickle=False) as f:
            expected=[[c,p,p-4,*range(p-8,p-3)] for c in range(6) for p in range(20,100)]
            np.testing.assert_array_equal(f['rows'],expected)
            np.testing.assert_array_equal(f['cases'],CASES)
            assert str(f['input_sha256'])==sha(prepared/'airsim_images.npz')
            assert str(f['runner_sha256'])==manifest['sha256']['infer_airsim_pi3_v01.py']
            maps=f['depth']
            if maps.shape!=(480,48,160): raise ValueError('depth shape differs')
            dump(out/'model_provenance.json',{n:f[n].tolist() for n in
                ('input_sha256','weights_sha256','runner_sha256','gpu','torch_version','repo')})
        inputs[str(result.resolve())]=sha(result)
    rows=[]
    solver=RateConstraints()
    local=[]
    centers=xy[:,4]
    for ci,name in enumerate(CASES):
        for j,p in enumerate(range(20,100)):
            flow,mask,q,_,_=local_measurement(rates[ci,j],solver)
            w=mask*quality_weights(q)
            t=p-4
            d=ref[ci,t,centers[:,1],centers[:,0]].astype(float)
            valid=np.isfinite(d)&(d>0)
            safe=np.where(valid,d,1.)
            row=dict(case=name,frame=p,center_frame=t,available_time_s=p*DT,center_time_s=t*DT,
                     gt=float(gt[ci,t]),reference_invalid=int((~valid).sum()),
                     no_depth=fit(flow,w,centers,plan['intrinsics']),
                     reference=fit(flow,w,centers,plan['intrinsics'],1/safe))
            if maps is not None:
                d=maps[len(rows),centers[:,1],centers[:,0]].astype(float)
                ok=bool((np.isfinite(d)&(d>0)).all())
                row['model_fallback']=not ok
                row['pi3']=fit(flow,w,centers,plan['intrinsics'],1/d if ok else None)
            rows.append(row)
            local.append(np.c_[flow,w,d])
    np.savez_compressed(out/'local_fields.npz',values=local,
                        columns=['u_px_frame','v_px_frame','quality','sample_depth'],positions=centers)
    dump(out/'endpoints.json',rows)
    methods=['no_depth','reference']+(['pi3'] if maps is not None else [])
    scores={c:{m:summary([r for r in rows if c=='all' or r['case']==c],m) for m in methods}
            for c in ['all',*CASES]}
    dump(out/'summary.json',scores)
    lines=['# AirSim 六组旋转与深度对照','',
        '采用已有采集的指定 104ms 时间轴，响应 p 对齐 p−4，全部 20–99 帧参与。相邻响应相关。',
        '参考深度不保证动态表面与 RGB 严格同步，见准备目录 geometry_audit.json。未使用位姿预测转速。',
        '局部质量、稳健尺度、水平和垂直权重固定，无测试调参。此为独立旋转诊断，未接入正式模块。','',
        '| 条件 | 方法 | 有效/总数 | MAE 度/秒 | 零速误报 | 最长连续误报 |',
        '|---|---|---|---:|---:|---:|']
    for c,ss in scores.items():
        for m,a in ss.items():
            lines.append(f"| {c} | {m} | {a['valid']}/{a['total']} | {a['mae']} | {a['false']}/{a['zero_endpoints']} | {a['longest_false']} |")
    lines.append('\n存在无效参考深度的位置使用单位逆深度，端点计数保留。存在无效模型深度的端点回退无深度，单独计数。')
    lines.append('参考无效采样点总数 '+str(sum(r['reference_invalid'] for r in rows)))
    if maps is not None: lines.append('模型回退端点 '+str(sum(r['model_fallback'] for r in rows)))
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for n in ('run_airsim_depth_compare_v01.py','airsim_depth_common_v01.py'):
        shutil.copyfile(ROOT/'tools'/n,out/n)
    verify_freeze(frozen)
    inputs[str(prepared/'reference_and_gray.npz')]=sha(prepared/'reference_and_gray.npz')
    register(out,'validation',[prepared.name]+([responses.name] if responses else []),inputs,
             'Offline paired AirSim yaw with no depth, reference depth and optional Pi3.')
    art=load(out/'artifact.json')
    art['prepared_images_sha256']=sha(prepared/'airsim_images.npz')
    art['frozen_files_verified']=len(frozen)
    dump(out/'artifact.json',art)
    dump(out/'checksums.json',{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='checksums.json'})
    print('COMPLETE',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',required=True,type=Path)
    p.add_argument('--result',type=Path)
    p.add_argument('--responses',type=Path)
    a=p.parse_args()
    run(a.prepared,a.result,a.responses)
