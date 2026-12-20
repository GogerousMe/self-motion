"""Build the standalone RPC archive from the reviewed road090 capture."""
import zipfile
import subprocess
import sys
from airsim_depth_common_v01 import ROOT,load,sha,stamp,dump,register,Path

def main():
    parent=ROOT/'experiments/validation/20261127_193631_824394__airsimnh_road090_yaw1_capture__airsim_rpc__r01'
    checks=load(parent/'checksums.json')
    inputs={}
    for name in ['plan.json','camera_info.json','settings_snapshot.json','completion.json','restore.json']:
        p=parent/name
        assert sha(p)==checks[name]
        inputs[p.relative_to(ROOT).as_posix()]=checks[name]
    assert load(parent/'completion.json')['complete'] and load(parent/'restore.json')['ok']
    previous=load(parent/'plan.json')
    settings=ROOT/previous['base_route']['settings']
    assert load(settings)==load(parent/'settings_snapshot.json')
    files=[ROOT/'tools'/n for n in ('collect_airsim_cadence_v01.py','collect_airsim_heading.py',
        'survey_airsim_road.py','validate_airsim_capture.py','launch_airsimnh.py')]+[settings]
    for p in files+[Path(__file__)]:
        inputs[p.relative_to(ROOT).as_posix()]=sha(p)
    out=ROOT/'exports'/('airsim_cadence__'+stamp()+'__v01')
    out.mkdir()
    parents=[parent.name,*previous['source_run_ids']]
    dump(out/'road.json',dict(anchor=previous['anchor'],route=previous['base_route'],parents=parents,
        projection=load(parent/'camera_info.json')['scene_projection_matrix'],hashes={p.name:sha(p) for p in files}))
    package=out/'airsim_cadence_v01.zip'
    with zipfile.ZipFile(package,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files+[out/'road.json']:
            z.write(p,p.name)
    import tempfile
    with tempfile.TemporaryDirectory(dir=ROOT/'cache') as tmp:
        with zipfile.ZipFile(package) as z:
            assert z.testzip() is None
            z.extractall(tmp)
        subprocess.run([sys.executable,'collect_airsim_cadence_v01.py','--plan-only'],cwd=tmp,check=True)
    register(out,'export',parents,inputs,'Offline checked server collector for road090 paired spatial and temporal sampling. No model changes.')
    print(package,sha(package))

if __name__=='__main__':
    main()
