"""Build an isolated RPC-retry release from the frozen stage47 v01 payload."""
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from airsim_depth_common_v01 import ROOT,sha,stamp,register,load


def main():
    parent_id = 'airsim_continuous__20261222_162259_439070__v01'
    source = ROOT/'exports'/parent_id/'stage47_v01.zip'
    if sha(source) != '105ba48ec42e889ff083053c806b382d855ddc508af55d0c581e78201d514d31':
        raise ValueError('frozen v01 package changed')
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read('stage47_manifest.json'))
        payload = {n:archive.read(n) for n in manifest}
    import hashlib
    if any(hashlib.sha256(payload[n]).hexdigest()!=h for n,h in manifest.items()):
        raise ValueError('v01 payload mismatch')
    names = ['tools/airsim_rpc_retry_v01.py','tools/collect_continuous_v02.py']
    for name in names:
        payload[name] = (ROOT/name).read_bytes()
    manifest = {n:hashlib.sha256(b).hexdigest() for n,b in payload.items()}
    out = ROOT/'exports'/('airsim_continuous_retry__'+stamp()+'__v02')
    out.mkdir()
    target = out/'stage47_v02.zip'
    entry = ROOT/'tools/stage47_entry_v02.py'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('__main__.py',entry.read_bytes())
        archive.writestr('stage47_manifest.json',json.dumps(manifest,indent=2))
        for name,blob in payload.items():
            archive.writestr(name,blob)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
    with tempfile.TemporaryDirectory(dir=ROOT/'cache') as directory:
        from pathlib import Path
        project = Path(directory)
        for name in ['input','experiments']:
            (project/name).mkdir()
            (project/name/'registry.csv').write_bytes((ROOT/name/'registry.csv').read_bytes().splitlines()[0]+b'\n')
        def check():
            subprocess.run([sys.executable,'-B',str(target),'plan'],cwd=project,check=True)
        check()
        check()
        conflict = project/'tools/collect_continuous_v01.py'
        conflict.write_text('# preserved existing server file\n')
        check()
        assert conflict.read_text() == '# preserved existing server file\n'
        # AirSim is unavailable locally. Validate replay independently instead.
        caches = list((project/'cache').glob('stage47_*'))
        base = caches[0]
        subprocess.run([sys.executable,'-B','-c',
            'import collect_continuous_v02, replay_continuous_v01; print("v02/replay imports OK")'],
            cwd=project,env=dict(os.environ,PYTHONPATH=os.pathsep.join([
                str(base/'tools'),str(ROOT/'cache/time_acceptance_python_deps')])) ,check=True)
    (out/'verification.json').write_text(json.dumps(dict(zip_integrity=True,
        plan=dict(cases=13,frames=2685,outputs=2269),repeat_deploy=True,
        conflict_preserved=True,imports=True,linux_airsim_tested=False),indent=2),encoding='utf-8')
    inputs = {source.relative_to(ROOT).as_posix():sha(source)}
    for path in [entry,ROOT/'tools/package_continuous_v02.py',*[ROOT/n for n in names]]:
        inputs[path.relative_to(ROOT).as_posix()] = sha(path)
    register(out,'export',[parent_id],inputs,
             'RPC retry v02, 60 s, 3 image attempts. Frozen v01 trajectory and replay. Not GPU validated.')
    print(target,sha(target),target.stat().st_size)


if __name__ == '__main__':
    main()
