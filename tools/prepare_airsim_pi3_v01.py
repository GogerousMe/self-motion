"""Prepare six aligned AirSim cases and image-only server export."""
import argparse,shutil,zipfile
from airsim_depth_common_v01 import *
from PIL import Image
from prepare_airsim_heading_stimuli import intrinsics_from_projection,resize_intrinsics,verify_checksums
from airsim_motion_geometry import local_velocity,unproject,transform,project
from neural_yaw_reliability_filter_audit_v01 import SAMPLE_XY
from run_neural_relative_yaw_spatial_v01 import verify_freeze
import cv2

SOURCE=ROOT/'experiments/validation/20261127_193631_824394__airsimnh_road090_yaw1_capture__airsim_rpc__r01'

def prepare(source):
    source=source.resolve()
    frozen=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(frozen)
    assert load(source/'completion.json')['complete'] and load(source/'restore.json')['ok']
    checked=verify_checksums(source)
    k0=intrinsics_from_projection(load(source/'camera_info.json')['scene_projection_matrix'],640,192)
    k=resize_intrinsics(k0,(640,192),(160,48))
    tag=stamp()
    out=ROOT/'experiments/validation'/(tag+'__airsim_pi3_prepare_640x192_f000600__image_cpu__r01')
    out.mkdir(exist_ok=False)
    print(out,flush=True)
    deps=['prepare_airsim_pi3_v01.py','infer_airsim_pi3_v01.py','run_airsim_depth_compare_v01.py','airsim_depth_common_v01.py']
    sources={('tools/'+n):sha(ROOT/'tools'/n) for n in deps}
    dump(out/'plan.json',dict(source=str(source),cases=CASES,dt_s=DT,score_response_frames=[20,99],
        center_delay_frames=4,pi3_window='five consecutive raw RGB frames ending at p-4',
        intrinsics=k,input_checksums_verified=checked,sources=sources,
        scope='Offline diagnostic, assigned cadence, static-rigid reference is not certified dense image flow.'))
    rgb=np.empty((6,100,192,640,3),np.uint8)
    gray=np.empty((6,100,48,160),np.uint8)
    refs=np.empty((6,100,48,160),np.float32)
    gt=np.zeros((6,100))
    audits=[]
    poses=[]
    input_hashes={str(source/'checksums.json'):sha(source/'checksums.json')}
    for ci,name in enumerate(CASES):
        folder=source/name
        rows=[__import__('json').loads(x) for x in (folder/'frames.jsonl').read_text().splitlines()]
        assert len(rows)==100 and [r['index'] for r in rows]==list(range(100))
        np.testing.assert_allclose([r['sequence_time_s'] for r in rows],np.arange(100)*DT,atol=1e-7)
        assert load(folder/'plan.json')['parameters']['frame_ms']==104.
        gaps=[]
        for p,r in enumerate(rows):
            np.testing.assert_allclose(r['scene_pose']['position_ned_m'],r['depth_pose']['position_ned_m'],atol=1e-6,rtol=0)
            qa=np.array(r['scene_pose']['orientation_xyzw'])
            qb=np.array(r['depth_pose']['orientation_xyzw'])
            assert min(np.linalg.norm(qa-qb),np.linalg.norm(qa+qb))<1e-6
            image=Image.open(folder/r['scene_path'])
            assert image.size==(640,192)
            rgb[ci,p]=np.array(image.convert('RGB'))
            gray[ci,p]=np.array(image.convert('L').resize((160,48),Image.Resampling.LANCZOS))
            depth=np.load(folder/r['depth_path'])
            assert depth.shape==(192,640)
            # Nearest sampling preserves measured depth at center-aligned pixels.
            refs[ci,p]=cv2.resize(depth,(160,48),interpolation=cv2.INTER_NEAREST_EXACT)
            lo,hi=max(0,p-1),min(99,p+1)
            _,omega=local_velocity(rows[lo]['scene_pose'],rows[hi]['scene_pose'],(hi-lo)*DT)
            gt[ci,p]=np.rad2deg(omega[2])
            gaps.append(abs(r['scene_timestamp_raw']-r['depth_timestamp_raw']))
        for p in (20,40,60,80):
            a,b=rows[p:p+2]
            dep=np.load(folder/a['depth_path'])
            dep2=np.load(folder/b['depth_path'])
            q=transform(unproject(dep,k0),a['scene_pose'],b['scene_pose'])
            uv=project(q,k0).astype('f4')
            good=np.isfinite(dep)&(dep>.2)&(dep<200)&np.isfinite(uv).all(-1)&(q[...,0]>.2)
            good &= (uv[...,0]>=1)&(uv[...,0]<638)&(uv[...,1]>=1)&(uv[...,1]<190)
            z=cv2.remap(dep2,uv[...,0],uv[...,1],cv2.INTER_LINEAR)
            good &= abs(z-q[...,0])<=np.maximum(.05,.02*q[...,0])
            im=cv2.cvtColor(rgb[ci,p+1],cv2.COLOR_RGB2GRAY)
            warp=cv2.remap(im,uv[...,0],uv[...,1],cv2.INTER_LINEAR)
            err=abs(warp.astype(float)-cv2.cvtColor(rgb[ci,p],cv2.COLOR_RGB2GRAY))
            audits.append(dict(case=name,frame=p,consistent_fraction=float(good.mean()),
                photo_median=float(np.median(err[good])) if good.any() else None))
        poses.append(rows)
        input_hashes[str(folder/'frames.jsonl')]=sha(folder/'frames.jsonl')
        print(name,'100 frames verified',flush=True)
        audits.append(dict(case=name,scene_depth_timestamp_gap_raw_max=int(max(gaps)),
            note='raw exposure gap retained, assigned 104ms cadence used for offline motion'))
    np.savez_compressed(out/'airsim_images.npz',rgb=rgb,source_frames=np.arange(100),timestamps_s=np.arange(100)*DT)
    np.savez_compressed(out/'reference_and_gray.npz',gray=gray,reference_depth=refs,gt_yaw=gt,
                        source_frames=np.arange(100),timestamps_s=np.arange(100)*DT,positions=np.array(SAMPLE_XY).reshape(32,9,2))
    dump(out/'poses_offline_only.json',poses)
    dump(out/'geometry_audit.json',audits)
    for n in deps: shutil.copyfile(ROOT/'tools'/n,out/n)
    dump(out/'image_manifest.json',dict(cases=CASES,input_shape=list(rgb.shape),units='uint8 RGB',
        dt_s=DT,source_frames=list(range(100)),target='p-4',window='target-4 through target',
        sha256={n:sha(out/n) for n in ('airsim_images.npz','infer_airsim_pi3_v01.py')}))
    with np.load(out/'airsim_images.npz') as f: np.testing.assert_array_equal(f['rgb'],rgb)
    export=ROOT/'exports'/('airsim_pi3__'+tag+'__v01')
    export.mkdir(exist_ok=False)
    zipname=export/'airsim_pi3_v01.zip'
    with zipfile.ZipFile(zipname,'x',zipfile.ZIP_DEFLATED) as z:
        for n in ('airsim_images.npz','image_manifest.json','infer_airsim_pi3_v01.py'): z.write(out/n,n)
        z.writestr('README.txt','Activate mstd_pi3. Run python infer_airsim_pi3_v01.py --check-inputs\n'
            'python infer_airsim_pi3_v01.py --repo /data/workspace/WYQ/Pi3MOS-SLAM-main --weights /data/workspace/WYQ/Pi3MOS-SLAM-main/checkpoints/model.safetensors\n'
            'Return airsim_pi3_results.npz. Optional --smoke writes a separate smoke file.\n')
    with zipfile.ZipFile(zipname) as z: assert z.testzip() is None
    verify_freeze(frozen)
    assert all(sha(ROOT/p)==h for p,h in sources.items())
    register(out,'validation',[source.name],input_hashes,'AirSim six-case aligned image preparation. Offline references excluded from server zip.')
    register(export,'export',[out.name],{str(out/'airsim_images.npz'):sha(out/'airsim_images.npz')},'Image-only Pi3 server package, six RGB sequences.')
    path=ROOT/'input/registry.csv'
    with path.open(encoding='utf-8-sig',newline='') as f: fields=csv.DictReader(f).fieldnames
    row=dict(path=(out/'airsim_images.npz').relative_to(ROOT).as_posix(),width=640,height=192,frames=600,channels=3,
             sha256=sha(out/'airsim_images.npz'),scope='fixture')
    with path.open('a',encoding='utf-8',newline='') as f: csv.DictWriter(f,fieldnames=fields).writerow(row)
    print('PREPARED',out,flush=True)
    print('EXPORT',zipname,flush=True)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=SOURCE)
    prepare(parser.parse_args().source)
