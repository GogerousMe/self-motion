"""Portable launcher for the three pre-downloaded source ZIPs. Requires Python 3.9+."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
RUNNER = HERE/'infer_airsim_metric_depth_v02.py'
IMAGES = HERE/'airsim_images.npz'
MODELS = {
    'da3': ('Depth-Anything-3-main.zip','src/depth_anything_3/api.py','3.11'),
    'depthpro': ('ml-depth-pro-main.zip','src/depth_pro/depth_pro.py','3.10'),
    'metric3d': ('Metric3D-main.zip','hubconf.py','3.10')
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def locate(folder, name):
    found = [p for p in folder.iterdir() if p.name.lower()==name.lower() and p.is_file()]
    if len(found)!=1:
        raise FileNotFoundError(folder/name)
    return found[0]


def inspect_zip(path,marker,dest=None):
    with zipfile.ZipFile(path) as z:
        paths = z.namelist()
        if any(Path(n).is_absolute() or '..' in Path(n).parts or '\\' in n for n in paths):
            raise ValueError('invalid archive path')
        roots = [s[:-len(marker)] for s in paths if s==marker or s.endswith('/'+marker)]
        if len(roots)!=1:
            raise ValueError(f'expected exactly one {marker} in {path}')
        if dest is not None:
            z.extractall(dest)
        return roots[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['check','setup','smoke','full','all'])
    parser.add_argument('model',choices=list(MODELS),nargs='?')
    parser.add_argument('--sources',type=Path,default=Path('/data/workspace/WYQ'))
    args = parser.parse_args()
    for name,h in json.loads((HERE/'checksums.json').read_text()).items():
        if digest(HERE/name)!=h:
            raise ValueError('package file changed: '+name)
    conda = os.environ.get('CONDA_EXE') or shutil.which('conda')
    if not conda:
        raise RuntimeError('Open a shell with conda initialized')
    if args.stage=='check':
        subprocess.run(['nvidia-smi'],check=True)
        subprocess.run([conda,'--version'],check=True)
        for model,(name,marker,_) in MODELS.items():
            try:
                path = locate(args.sources,name)
                print(model,inspect_zip(path,marker),digest(path))
            except (FileNotFoundError,ValueError,zipfile.BadZipFile) as exc:
                print(model,'NOT READY:',exc)
        print('Free GiB:',round(shutil.disk_usage(HERE).free/2**30,1))
        return
    if not args.model:
        parser.error('model required')
    name,marker,version = MODELS[args.model]
    path = locate(args.sources,name)
    root = HERE/'work'/args.model
    root.mkdir(parents=True,exist_ok=True)
    prefix = root/'env'
    repo = root/'source'/inspect_zip(path,marker)
    stamp = root/'source.sha256'
    h = digest(path)
    if stamp.exists() and stamp.read_text()!=h:
        raise ValueError('source changed, start with a fresh unpacked package')
    def call(cmd,cwd=HERE):
        print('Running',*cmd,flush=True)
        subprocess.run(cmd,cwd=cwd,check=True)
    def run(*cmd):
        call([conda,'run','--no-capture-output','-p',str(prefix),*cmd],repo)
    if args.stage in ('setup','all'):
        if not stamp.exists():
            if (root/'source').exists():
                raise ValueError('partial source folder; use a fresh package directory')
            inspect_zip(path,marker,root/'source')
            stamp.write_text(h)
        if not (prefix/'conda-meta/history').exists():
            call([conda,'create','-y','-p',str(prefix),'python='+version,'pip'])
        if args.model=='metric3d':
            run('python','-m','pip','install','torch==2.0.1','torchvision==0.15.2',
                'xformers==0.0.21','numpy==1.23.1','opencv-python<4.12','Pillow>=9.1',
                'mmengine','timm==0.9.16','einops','iopath','matplotlib','plyfile',
                'tensorboardX','imgaug','imagecorruptions','HTML4Vision','DateTime')
        else:
            run('python','-m','pip','install','-e','.', 'pillow>=9.1')
        if args.model=='depthpro' and not (repo/'checkpoints/depth_pro.pt').is_file():
            run('bash','get_pretrained_models.sh')
        run('python','-c','import torch; print(torch.__version__,torch.version.cuda); assert torch.cuda.is_available()')
        run('python',str(RUNNER),str(IMAGES),'--check')
        run('python','-m','pip','freeze')
        if args.stage=='setup':
            return
    if not stamp.is_file() or not (prefix/'conda-meta/history').is_file():
        raise RuntimeError('run setup first')
    results = HERE/'returns'
    results.mkdir(exist_ok=True)
    def infer(mode):
        filename = args.model+'_'+mode+'.npz'
        target = results/filename
        if target.exists():
            raise FileExistsError(str(target)+' already exists; preserve it')
        run('python',str(RUNNER),str(IMAGES),'--model',args.model,'--output',str(target),
            *(['--smoke'] if mode=='smoke' else []))
        print(target,digest(target))
    smoke = results/(args.model+'_smoke.npz')
    if args.stage in ('smoke','all') and not smoke.exists():
        infer('smoke')
    if args.stage in ('full','all'):
        if not smoke.is_file():
            raise RuntimeError('run smoke first')
        infer('full')
        run('python','-c',"""import numpy as np,sys
a,b = [np.load(n,allow_pickle=False) for n in sys.argv[1:]]
for key in ['input_sha256','runner_sha256','state_sha256','model']:
    assert str(a[key])==str(b[key]),key
assert b['depth_m'].shape==(480,48,160)
idx = np.arange(6)*80+4
np.testing.assert_array_equal(a['rows'],b['rows'][idx])
print('Smoke/full max depth difference:',abs(a['depth_m']-b['depth_m'][idx]).max())""",
            str(smoke),str(results/(args.model+'_full.npz')))


if __name__=='__main__':
    main()
