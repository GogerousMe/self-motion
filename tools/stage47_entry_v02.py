"""ZIP entry point. Add-only project deployment, never overwrite a server source."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def install(root,archive):
    with zipfile.ZipFile(archive) as z:
        manifest=z.read('stage47_manifest.json')
        hashes=json.loads(manifest)
        payload={name:z.read(name) for name in hashes}
        for name,blob in payload.items():
            if Path(name).parts[0] not in ('tools','configs','src') or '..' in Path(name).parts:
                raise ValueError(name)
            if hashlib.sha256(blob).hexdigest()!=hashes[name]:
                raise ValueError('bundle checksum '+name)
        def conflict(base,name,blob):
            p=base/name
            p.resolve().relative_to(base.resolve())
            return p.exists() and p.read_bytes()!=blob
        conflicts=[name for name,blob in payload.items() if conflict(root,name,blob)]
        if conflicts:
            print('Preserving local versions:',conflicts,flush=True)
            base=root/'cache'/('stage47_'+hashlib.sha256(manifest).hexdigest()[:16])
            payload['stage47_manifest.json']=manifest
        else:
            base=root
        for name,blob in payload.items():
            p=base/name
            p.resolve().relative_to(root)
            if conflict(base,name,blob):
                raise ValueError('existing cache differs: '+name)
            if not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:
                    f.write(blob)
        print('Code:',base,'Project:',root,flush=True)
        return base


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['plan','check','launch','smoke','full','replay'])
    parser.add_argument('capture',nargs='?')
    parser.add_argument('--environment',default='/data/workspace/WYQ/airSim/airsimnh_v181')
    parser.add_argument('--python',default='/data/workspace/WYQ/airsim_metric_v02/work/da3/env/bin/python')
    args=parser.parse_args()
    root=Path.cwd().resolve()
    if not (root/'experiments/registry.csv').is_file() or not (root/'input/registry.csv').is_file():
        parser.error('start at /data/workspace/WYQ/mstd/code with both registries')
    code=install(root,Path(sys.argv[0]))
    tools=code/'tools'
    settings=code/'configs/airsim/airsimnh_road_capture_v01.json'
    if args.mode=='launch':
        subprocess.run([sys.executable,'-B',str(tools/'launch_airsimnh.py'),'--environment',args.environment,
                        '--settings',str(settings)],check=True)
        return
    sys.path.insert(0,str(tools))
    import collect_continuous_v02 as capture
    if args.mode=='plan':
        sys.argv=['collector','plan']
        capture.main()
        return
    env=os.environ.copy()
    env['PYTHONPATH']=str(tools)
    subprocess.run([args.python,'-B','-c','import replay_continuous_v01 as r; print("Replay OK",r.np.__version__,r.cv2.__version__)'],
                   env=env,check=True)
    if args.mode=='replay':
        if not args.capture:
            parser.error('provide the CAPTURE_OK directory')
        path=Path(args.capture)
    else:
        import airsim,cv2,numpy
        if args.mode=='check':
            print('Capture imports OK. No connection attempted.')
            return
        sys.argv=['collector',args.mode]
        path=capture.main()
    subprocess.run([args.python,'-B','-u',str(tools/'replay_continuous_v01.py'),str(path)],env=env,check=True)


if __name__=='__main__':
    main()
