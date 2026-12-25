"""Linux launcher for the six downloaded ZIPs. Start from mstd/code in conda mstd."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path.cwd()
BASE = ROOT/'compare'
DL = BASE/'downloads'
SRC = BASE/'sources'/'road49'
W = BASE/'weights'
A = BASE/'stage49_local_v01'
APP = A/'stage49_v01.zip'
BUNDLE = ROOT/'exports/20261223_204009_873380__stage49_rgb__v01/stage49_rgb_v01.zip'
DEPTH = ROOT/'exports/20261223_190137_905395__stage48_metric3d_full__v01'
CONDA = os.environ.get('CONDA_EXE') or 'conda'
GROUP = dict(lk='cpu', farneback='cpu', mstd='cpu', hybrid='vo', color='vo',
             dpflow='flow', sea_raft_m='flow', mapanything='map', waft='waft',
             ufm='ufm', dwp='dwp', odom='odom')
SOURCES = dict(flow='ptlflow-main', map='map-anything-main', waft='WAFT-waftv2',
               ufm='UFM-main', dwp='BEV-DWPVO-main', odom='BEV-ODOM2-main')
HASHES = {
'flow':'1d8caff972e352bd57de552f6ac9beec7966f1b6b6fee78aba32fe00d7d222ab',
'map':'0be1098aea145c5b843bb4f5ed4d8d028dbc3161afe2bcf05a79c5368f8177e2',
'waft':'0d3c34175a3ac6edf7f381f33c27f27706c8b779b42c00758db54bacfa282e2d',
'ufm':'824aedad63a58a52fcee440a366e98ae414f229b74a96f185a8187ca9cc6d4b2',
'dwp':'6c191933b34e3506423ba247b76dda2d4662cb162bcd18d8e0fee1f39b7d8407',
'odom':'56fd1762574f80fdac8b48e64640b74a4e757744f1bdefd02cbfac59b58a2583'}

def run(*args, cwd=ROOT):
    print('>', cwd, *args, flush=True)
    subprocess.run(list(map(str,args)), cwd=cwd, check=True)

def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('Unexpected SHA256: '+str(path))

def write(path, data):
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError('Existing file differs, preserved: '+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        f.write(data)

def replace(s, old, new):
    if s.count(old)!=1:
        raise ValueError('Wrong runner version: '+old)
    return s.replace(old,new)

def prepare():
    verify(BUNDLE,'0cba816ed33c11008cd312a65ea5462a420915f7fae6bc70b2dcb98e8ce9712f')
    for folder in [W,BASE/'envs',BASE/'cache',SRC,A]:
        folder.mkdir(parents=True,exist_ok=True)
    for group,name in SOURCES.items():
        path=DL/(name+'.zip')
        verify(path,HASHES[group])
        with zipfile.ZipFile(path) as z:
            for item in z.infolist():
                p=SRC/item.filename
                if (SRC/name).resolve() not in p.resolve().parents and p.resolve()!=(SRC/name).resolve():
                    raise ValueError(p)
                if item.is_dir():
                    p.mkdir(parents=True,exist_ok=True)
                else:
                    write(p,z.read(item))
        print('SOURCE OK',name)
    with zipfile.ZipFile(BUNDLE) as z:
        for name in ['stage49_v01.zip','run.py']:
            write(A/name,z.read(name))
        m=z.read('stage49_mapanything_v01.py').decode().replace('\r\n','\n')
    m=replace(m,"repo = base / 'sources/map-anything'","repo = base / 'downloads/map-anything-main.zip'")
    m=replace(m,"revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()",
              "track(repo)\n        revision = 'zip-sha256:' + sha(repo)")
    m=replace(m,"preds = model.infer(", "shape = list(views[0]['img'].shape)\n            preds = model.infer(")
    m=replace(m,", list(views[0]['img'].shape)",", shape")
    compile(m,'map_rgb.py','exec')
    write(A/'map_rgb.py',m.encode())
    with zipfile.ZipFile(APP) as z:
        src=z.read('__main__.py').decode().replace('\r\n','\n')
    src=replace(src,'import cv2 as cv',"sys.path.insert(0,str(Path(__file__).with_name('stage49_v01.zip')))\nimport cv2 as cv")
    src=src.replace("'sea_raft_m','dpflow','waft'", "'sea_raft_m','dpflow','waft','ufm'")
    src=replace(src,"repo=ROOT/'compare/sources/WAFT'","repo=ROOT/'compare/sources/road49/WAFT-waftv2'")
    src=src.replace("config/tar-c-t-kitti.json","config/a2/twins/tar-c-t-kitti.json").replace("tar-c-t-kitti.pth","waft_twins_kitti.pth")
    src=replace(src,'    else:\n        import ptlflow',"""    elif name=='ufm':
        from uniflowmatch.models.ufm import UniFlowMatchConfidence
        net=UniFlowMatchConfidence.from_pretrained(str(W/'UFM-Base')).cuda().eval()
    else:
        import ptlflow""")
    src=replace(src,"        x=torch.from_numpy(np.stack([a,b]))", """        if name=='ufm':
            rgb=lambda im: torch.from_numpy(cv.cvtColor(im,cv.COLOR_BGR2RGB))
            pred=net.predict_correspondences_batched(source_image=rgb(a),target_image=rgb(b))
            y=pred.flow.flow_output[0]
            check(tuple(y.shape)==(2,192,640),'UFM geometry')
            return y.permute(1,2,0).float().cpu().numpy()
        x=torch.from_numpy(np.stack([a,b]))""")
    src=replace(src,"            files[weight.relative_to(ROOT).as_posix()]=sha(weight)", """            if name=='ufm':
                weight=W/'UFM-Base/model.safetensors'
                conf=W/'UFM-Base/config.json'
                files[conf.relative_to(ROOT).as_posix()]=sha(conf)
            bundle=app.with_name('stage49_v01.zip')
            source=ROOT/'compare/downloads'/({'ufm':'UFM-main','waft':'WAFT-waftv2'}.get(name,'ptlflow-main')+'.zip')
            for file in (weight,bundle,source):
                files[file.relative_to(ROOT).as_posix()]=sha(file)""")
    compile(src,'flow_rgb.py','exec')
    write(A/'flow_rgb.py',src.encode())
    print('PREPARE OK',A)

def python_cmd(group):
    return [CONDA,'run','--no-capture-output','-p',BASE/'envs'/('road49_'+group),'python','-B','-u']

def install(g):
    env=BASE/'envs'/('road49_'+g)
    repo=SRC/SOURCES.get(g,'')
    version=dict(cpu='3.10',vo='3.10',map='3.12',waft='3.12',dwp='3.9.18',odom='3.9.18').get(g,'3.11')
    if not (env/'conda-meta/history').exists():
        if env.exists():
            raise ValueError('Incomplete env: '+str(env))
        run(CONDA,'create','-y','-p',env,'python='+version,'pip')
    py=python_cmd(g)
    def pip(*args):
        run(*py,'-m','pip','install','--timeout','600','--retries','6',*args,cwd=repo)
    if g in ('cpu','vo'):
        pip('numpy==1.26.4','opencv-python-headless==4.11.0.86',*(['open3d==0.19.0'] if g=='vo' else []))
        run(*py,'-c','import cv2,numpy'+(',open3d' if g=='vo' else ''))
    elif g in ('dwp','odom'):
        run('nvcc','--version')
        pip('pip<24.1','setuptools==60.2.0','wheel')
        old=['torch==1.13.0+cu116','torchvision==0.14.0+cu116','torchaudio==0.13.0','--extra-index-url','https://download.pytorch.org/whl/cu116']
        pip(*old)
        pip('-r','requirements.txt')
        pip(*old)
        if g=='odom':
            pip('--upgrade','networkx')
            pip('--no-build-isolation','spatial-correlation-sampler==0.4.0')
        run(*py,'setup.py','develop',cwd=repo)
        if g=='dwp':
            run(*py,'test.py','--help',cwd=repo/'bevdwpvo')
        else:
            run(*py,'bevodom2/train_model/train.py','--help',cwd=repo)
    else:
        if g=='waft':
            pip('torch==2.7.0','torchvision==0.22.0','xformers==0.0.30','--index-url','https://download.pytorch.org/whl/cu128')
            pip('-r','requirements.txt','torch==2.7.0','torchvision==0.22.0')
            run(*py,'-c','from model import fetch_model; from inference_tools import InferenceWrapper',cwd=repo)
        else:
            pip('torch==2.6.0','torchvision==0.21.0','torchaudio==2.6.0','--index-url','https://download.pytorch.org/whl/cu124')
            if g=='ufm':
                sub=repo/'UniCeption'
                pin='ee7fa0b50d8295b3f0485e42c1d133fb534bfce7'
                archive=DL/('UniCeption-'+pin+'.zip')
                if archive.is_file():
                    with zipfile.ZipFile(archive) as z:
                        for item in z.infolist():
                            if item.is_dir():
                                continue
                            rel=Path(item.filename).relative_to(archive.stem)
                            if sub.resolve() not in (sub/rel).resolve().parents:
                                raise ValueError(item.filename)
                            write(sub/rel,z.read(item))
                elif not (sub/'pyproject.toml').exists() and not (sub/'setup.py').exists():
                    run('git','init',sub)
                    run('git','fetch','--depth','1','https://github.com/castacks/UniCeption.git',pin,cwd=sub)
                    run('git','checkout','--detach','FETCH_HEAD',cwd=sub)
                pip('-e',str(sub))
            pip('-e','.', 'torch==2.6.0','torchvision==0.21.0',*(['numpy==1.26.4','opencv-python==4.11.0.86'] if g=='flow' else []))
            run(*py,'-c',dict(flow='import ptlflow; print(ptlflow.__file__)',map='from mapanything.models import MapAnything',
                              ufm='from uniflowmatch.models.ufm import UniFlowMatchConfidence')[g])
        run(*py,'-c','import torch,cv2; print(torch.__version__,torch.cuda.get_device_name())')
    run(*py,'-m','pip','check')
    print('ENV OK',env)

def weights(model):
    if model in ('dpflow','sea_raft_m'):
        run(sys.executable,'-B',A/'run.py','weights',model)
    elif model in ('ufm','mapanything'):
        source='infinity1096/UFM-Base' if model=='ufm' else 'facebook/map-anything-apache'
        folder=W/source.split('/')[1]
        if not all((folder/k).is_file() for k in ['config.json','model.safetensors']):
            run(*python_cmd(GROUP[model]),'-c',
                "from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1],local_dir=sys.argv[2],allow_patterns=['config.json','model.safetensors'])",source,folder)
        for k in ['config.json','model.safetensors']:
            if not (folder/k).is_file():
                raise FileNotFoundError(folder/k)
        print('WEIGHTS OK',folder)
    elif model=='waft':
        print('WAFT bytes', (W/'waft_twins_kitti.pth').stat().st_size)
    else:
        raise SystemExit('No automatic weights step for '+model)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['prepare','check','install','weights','smoke','full'])
    cli.add_argument('model',nargs='?',choices=GROUP)
    args=cli.parse_args()
    if not (ROOT/'experiments/registry.csv').is_file():
        cli.error('cd /data/workspace/WYQ/mstd/code first')
    os.environ.update(PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',HF_HOME=str(BASE/'cache/hf'),TORCH_HOME=str(BASE/'cache/torch'))
    os.environ.pop('PYTHONPATH',None)
    if args.action=='prepare':
        return prepare()
    if not APP.is_file():
        cli.error('run prepare first')
    if args.action=='check':
        return run(sys.executable,'-B',A/'run.py','check','--depth',DEPTH)
    if not args.model:
        cli.error('model required')
    g=GROUP[args.model]
    if args.action=='install':
        return install(g)
    if args.action=='weights':
        return weights(args.model)
    if g in ('dwp','odom'):
        cli.error('BEV has no road090 data adapter. Official dataset only.')
    cmd=python_cmd(g)
    if g=='map':
        cmd.extend([A/'map_rgb.py',args.action])
    else:
        cmd.extend([A/'flow_rgb.py' if g in ('waft','ufm','flow') else APP,args.action,args.model,'--depth',DEPTH])
    print('>',*cmd,flush=True)
    out=None
    with subprocess.Popen(list(map(str,cmd)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as p:
        for line in p.stdout:
            print(line,end='',flush=True)
            if line.startswith('RETURN '):
                out=Path(line[7:].strip())
        if p.wait() or not out:
            raise SystemExit('Run failed')
    m=json.loads((out/'summary.json').read_text())['all']
    print('VALID',m['valid'],'/',m['n'])
    print('OUTPUT',out.resolve())
    if args.action=='smoke' and m['valid']!=13:
        raise SystemExit('Check continuous.csv before full')

if __name__=='__main__':
    main()
