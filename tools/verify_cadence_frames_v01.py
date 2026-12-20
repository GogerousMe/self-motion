from airsim_depth_common_v01 import *
import zipfile
src=next((ROOT/'exports').glob('20261219_195248*/cadence_results.zip'))
z=zipfile.ZipFile(src)
read=lambda n:json.loads(z.read(n))
import io,cv2
from PIL import Image
from collect_airsim_cadence_v01 import plan
from validate_airsim_capture import pose_errors,rotation
from prepare_airsim_heading_stimuli import intrinsics_from_projection,resize_intrinsics

def main():
    h=sha(src)
    assert h==load(src.parent/'checksums.json')[src.name]
    cfg=read('plan.json')
    assert cfg==plan() and read('restore.json')['ok'] and read('artifact.json')['status']=='completed'
    checks=read('checksums.json')
    assert len(set(z.namelist()))==len(z.namelist())==len(checks)+2
    for name,digest in checks.items():
        assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
    print('checksums',len(checks),flush=True)
    k=resize_intrinsics(intrinsics_from_projection(read('camera_info.json')['scene_projection_matrix'],640,192),(640,192),(160,48))
    frames=[];depth=[];pos=[];rot=[];gaps=[]
    for c in cfg['cases']:
        prefix=c['name']+'/'
        rows=read(prefix+'rows.json')
        assert len(rows)==17
        for i,(r,p) in enumerate(zip(rows,c['poses'])):
            assert r==read(prefix+f'frames/f{i:06d}/metadata.json')
            assert (r['index'],r['offset_m'],r['heading_deg'],r['sequence_time_s'])==(i,p['distance_m'],p['heading_deg'],p['time_s'])
            for key in ('scene_pose','depth_pose'):
                e=pose_errors(r[key],r['expected_camera_pose'])
                assert e['position_m']<=.001 and e['rotation_deg']<=.05
            gaps.append(abs(r['scene_timestamp_raw']-r['depth_timestamp_raw']))
            im=Image.open(io.BytesIO(z.read(prefix+r['scene_path'])))
            assert im.size==(640,192)
            frames.append(np.array(im.convert('L').resize((160,48),Image.Resampling.LANCZOS)))
            dep=np.load(io.BytesIO(z.read(prefix+r['depth_path'])))
            assert dep.shape==(192,640) and (dep>0).any()
            if i==8: depth.append(cv2.resize(dep,(160,48),interpolation=cv2.INTER_NEAREST_EXACT))
            pos.append(r['scene_pose']['position_ned_m'])
            rot.append(rotation(r['scene_pose']['orientation_xyzw']))
    out=ROOT/'experiments/validation'/(stamp()+'__cadence_frames_160x48_f003672__image_cpu__r01')
    out.mkdir()
    np.savez_compressed(out/'samples.npz',gray=np.array(frames).reshape(216,17,48,160),depth=depth,
        pos=np.array(pos).reshape(216,17,3),rot=np.array(rot).reshape(216,17,3,3),timestamp_gap_raw=gaps)
    dump(out/'plan.json',dict(**cfg,intrinsics=k,resume=read('resume.json'),checks=len(checks)))
    register(out,'validation',[src.parent.name],{src.relative_to(ROOT).as_posix():h,Path(__file__).relative_to(ROOT).as_posix():sha(__file__)},'Matched windows, original compressed RGB and depth retained in source archive. Assigned time.')
    print(out,k)
if __name__=='__main__':main()
