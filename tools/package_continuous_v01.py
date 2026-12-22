"""Build a single add-only deployment ZIP; do not bundle historical experimental inputs."""
from airsim_depth_common_v01 import ROOT,load,sha,register,stamp,Path
import json
import sys
import zipfile
import tempfile
import subprocess
import os
from continuous_air_common_v01 import ROAD
import replay_continuous_v01


def main():
    road=load(ROAD)
    parent=ROOT/'experiments/validation'/road['parents'][0]
    old=load(parent/'plan.json')
    assert road['anchor']==old['anchor'] and road['route']==old['base_route']
    assert road['projection']==load(parent/'camera_info.json')['scene_projection_matrix']
    assert load(parent/'restore.json')['ok'] and load(parent/'completion.json')['complete']
    assert sha(ROOT/road['route']['settings'])==road['route']['settings_sha256']
    files={ROAD,ROOT/road['route']['settings'],ROOT/'tools/launch_airsimnh.py'}
    for m in list(sys.modules.values()):
        if not getattr(m,'__file__',None):
            continue
        f=Path(m.__file__).resolve()
        if f!=Path(__file__).resolve() and f.suffix=='.py' and any(f.is_relative_to(ROOT/n) for n in ('tools','src')):
            files.add(f)
    files.update([ROOT/'tools/run_stage4_v01.py',ROOT/'tools/score_stage4_v01.py'])
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}
    entry=ROOT/'tools/stage47_entry_v01.py'
    out=ROOT/'exports'/('airsim_continuous__'+stamp()+'__v01')
    out.mkdir()
    target=out/'stage47_v01.zip'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        z.write(entry,'__main__.py')
        for n in hashes:
            z.write(ROOT/n,n)
        z.writestr('stage47_manifest.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
    with tempfile.TemporaryDirectory(dir=ROOT/'cache') as name:
        tmp=Path(name)
        for n in ['input','experiments']:
            (tmp/n).mkdir()
            (tmp/n/'registry.csv').write_bytes((ROOT/n/'registry.csv').read_bytes().splitlines()[0]+b'\n')
        def check():
            subprocess.run([sys.executable,'-B',str(target),'plan'],cwd=tmp,check=True)
        check()
        check()
        subprocess.run([sys.executable,'-B','-c','import replay_continuous_v01'],cwd=tmp,check=True,
                       env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,[tmp/'tools',ROOT/'cache/time_acceptance_python_deps']))))
        conflict=tmp/'tools/score_cadence_v1_v01.py'
        conflict.write_text('# simulated server change')
        check()
        assert conflict.read_text()=='# simulated server change'
    for f in [entry,Path(__file__).resolve(),parent/'plan.json',parent/'camera_info.json']:
        hashes[f.relative_to(ROOT).as_posix()]=sha(f)
    register(out,'export',road['parents']+['20261222_160238_373189__road090__stage4_platform__v01'],
             hashes,'python tools/package_continuous_v01.py. 26 ms road090 capture and dual-window replay, DepthPlanar.')
    print(target,sha(target),target.stat().st_size)


if __name__=='__main__':
    main()
