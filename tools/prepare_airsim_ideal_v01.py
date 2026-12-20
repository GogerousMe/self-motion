"""Package immutable AirSim center samples and replay offline controls."""
from airsim_depth_common_v01 import ROOT,CASES,DT,sha,load,dump,np,stamp,register
from validate_airsim_capture import rotation
from run_airsim_ideal_v01 import run
import shutil
import zipfile

BASE=ROOT/'experiments/validation'
PREP=BASE/'20261219_133731_699784__airsim_pi3_prepare_640x192_f000600__image_cpu__r01'
OLD=BASE/'20261219_140826_238193__airsim_depth_compare_160x48_f000600__py_rate_cpu__r01'


def main():
    inputs={}
    def checked(p):
        h=sha(p)
        if h!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(str(p))
        inputs[p.relative_to(ROOT).as_posix()]=h
        return p
    plan=load(checked(PREP/'plan.json'))
    poses=load(checked(PREP/'poses_offline_only.json'))
    assert plan['cases']==list(CASES) and plan['dt_s']==DT
    for rows in poses:
        assert [r['index'] for r in rows]==list(range(100))
        np.testing.assert_allclose([r['sequence_time_s'] for r in rows],np.arange(100)*DT)
    pos=np.array([[r['scene_pose']['position_ned_m'] for r in rows] for rows in poses])
    rot=np.array([[rotation(r['scene_pose']['orientation_xyzw']) for r in rows] for rows in poses])
    with np.load(checked(OLD/'local_fields.npz')) as f:
        xy=f['positions']
        fields=f['values']
        assert list(f['columns'])==['u_px_frame','v_px_frame','quality','sample_depth']
    with np.load(checked(PREP/'reference_and_gray.npz')) as f:
        np.testing.assert_array_equal(xy,f['positions'][:,4])
        gt=f['gt_yaw'][:,16:96].reshape(-1)
        ref=f['reference_depth'][:,16:96].reshape(480,48,160)[:,xy[:,1],xy[:,0]].astype(float)
    rows=load(checked(OLD/'endpoints.json'))
    assert [(r['case'],r['frame'],r['center_frame']) for r in rows]==[(c,t+4,t) for c in CASES for t in range(16,96)]
    np.testing.assert_array_equal(gt,[r['gt'] for r in rows])
    baseline=np.array([[r['reference'],r['pi3']] for r in rows])
    tag=stamp()
    export=ROOT/'exports'/('airsim_ideal__'+tag+'__v01')
    out=BASE/(tag+'__airsim_ideal_160x48_f000480__numpy_cpu__r01')
    helper=checked(OLD/'airsim_depth_common_v01.py')
    assert sha(helper)==sha(ROOT/'tools'/helper.name)
    export.mkdir()
    bundle=export/'run_v01'
    bundle.mkdir()
    for path in (helper,ROOT/'tools/run_airsim_ideal_v01.py'):
        shutil.copyfile(path,bundle/path.name)
        inputs[path.relative_to(ROOT).as_posix()]=sha(path)
    np.savez_compressed(bundle/'inputs.npz',xy=xy,fields=fields,gt=gt,ref=ref,pos=pos,rot=rot,baseline=baseline)
    parents=[PREP.name,OLD.name]
    dump(bundle/'manifest.json',dict(cases=CASES,dt_s=DT,intrinsics=plan['intrinsics'],
        parents=parents,center_frames=[16,95],response_frames=[20,99],fields=['u','v','quality','pi3_depth'],
        files={p.name:sha(p) for p in bundle.iterdir()}))
    package=export/'airsim_ideal_v01.zip'
    with zipfile.ZipFile(package,'x',zipfile.ZIP_DEFLATED) as z:
        for p in bundle.iterdir():
            z.write(p,p.name)
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None
    print(export,sha(package),package.stat().st_size,flush=True)
    register(export,'export',parents,inputs,'AirSim offline geometric controls. Python and NumPy only.')
    run(bundle,out)
    inputs[package.relative_to(ROOT).as_posix()]=sha(package)
    register(out,'validation',parents+[export.name],inputs,'Rigid static geometry, fixed V1 quality. Includes replay of both previous baselines.')
    print(out)


if __name__=='__main__':
    main()
