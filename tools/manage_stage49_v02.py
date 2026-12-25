"""Deploy under code/compare/stage49_v02. Launch from the existing mstd shell."""
import argparse, os, subprocess, sys, json, hashlib, zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parent
APP=HERE/'stage49_v01.zip'
ENVS={'zero':'cpu','lk':'cpu','farneback':'cpu','mstd':'cpu','hybrid':'vo','color':'vo',
      'sea_raft_m':'flow','dpflow':'flow','waft':'waft'}
CK={'sea_raft_m':'sea_raft_m-kitti-e51f7603.ckpt','dpflow':'dpflow-kitti-4e97eac6.ckpt'}
WEIGHTS=BASE/'weights'
CONDA=os.environ.get('CONDA_EXE') or 'conda'
sys.path.insert(0,str(APP))
from stage48_v01 import DATA,HASH,RESULT,sha,CAP,CASES,ROWS

def run(*args):
    print('>',*args,flush=True)
    subprocess.run(list(map(str,args)),check=True,cwd=ROOT)

def check_data(depth=None,zero=False):
    d=ROOT/'exports'/DATA
    for name,expected in [('capture.zip',HASH),('results.zip',RESULT)]:
        if sha(d/name)!=expected:
            raise SystemExit('BAD SHA256 '+str(d/name))
        print('OK',d/name)
    with zipfile.ZipFile(d/'capture.zip') as z:
        names=set(z.namelist())
        if any(f'{CAP}/{CASES[i]}/frames/f{j+t:06d}/scene.png' not in names for i,j in ROWS for t in (-2,0,2)):
            raise SystemExit('Missing PNG')
    print('RGB OK: 13 sequences, 2269 centers')
    if zero:
        return
    opts=[depth] if depth else sorted((ROOT/'exports').glob('*__stage48_metric3d_full__v01'))
    opts=[p for p in opts if (p/'artifact.json').exists() and json.loads((p/'artifact.json').read_text())['status']=='completed']
    if not opts:
        raise SystemExit('Missing Metric3D. From code run: python -B -u exports/stage48_v01.zip full metric3d')
    if len(opts)>1:
        raise SystemExit('Choose --depth exports/<folder> from '+str(opts))
    p=opts[0]
    if sha(p/'full.npz')!=json.loads((p/'checksums.json').read_text())['full.npz']:
        raise SystemExit('Metric3D checksum mismatch')
    print('DEPTH OK',p/'full.npz')

def install(group,env):
    gpu=group in ('flow','waft')
    if not (env/'conda-meta/history').exists():
        if env.exists():
            raise SystemExit('Check incomplete environment: '+str(env))
        run(CONDA,'create','-y','-p',env,'python=3.11' if gpu else 'python=3.10','pip')
    py=[CONDA,'run','--no-capture-output','-p',env,'python']
    pip=py+['-m','pip','install','--timeout','900','--retries','15']
    if gpu:
        run(*pip,'--index-url','https://download.pytorch.org/whl/cu124','torch==2.6.0','torchvision==0.21.0')
        extra=['ptlflow==0.4.2'] if group=='flow' else ['timm','einops','scipy','wandb','matplotlib','tensorboard','tqdm','h5py']
        run(*pip,'torch==2.6.0','torchvision==0.21.0','numpy==1.26.4','opencv-python==4.11.0.86',*extra)
        run(*py,'-c','import cv2,torch; print(torch.cuda.get_device_name())')
    else:
        run(*pip,'numpy==1.26.4','opencv-python-headless==4.11.0.86',*(['open3d==0.19.0'] if group=='vo' else []))
        run(*py,'-c','import cv2,numpy'+(',open3d' if group=='vo' else '')+'; print(cv2.__version__)')
    if group=='waft':
        repo=BASE/'sources/WAFT'
        if not repo.exists():
            run('git','clone','--depth','1','--branch','main','https://github.com/princeton-vl/WAFT.git',repo)
        run('git','-C',repo,'rev-parse','HEAD')
    print('ENV OK',env)

def weights(model):
    if model in CK:
        path=WEIGHTS/(model+'.ckpt')
        name=CK[model]
        if not path.exists():
            tmp=path.with_suffix('.part')
            run('wget','-c','https://github.com/hmorimitsu/ptlflow/releases/download/weights1/'+name,'-O',tmp)
            if not sha(tmp).startswith(name[-13:-5]):
                raise SystemExit('Check download '+str(tmp))
            tmp.rename(path)
        if not sha(path).startswith(name[-13:-5]):
            raise SystemExit('Check weight '+str(path))
        print('WEIGHT OK',path)
    elif model=='waft':
        p=WEIGHTS/'tar-c-t-kitti.pth'
        if not p.is_file():
            raise SystemExit('Download tar-c-t-kitti.pth to '+str(p))
        print(p,sha(p))
    else:
        print('No additional weights')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','install','weights','smoke','full'])
    parser.add_argument('model',choices=list(ENVS),nargs='?')
    parser.add_argument('--depth',type=Path)
    a=parser.parse_args()
    if BASE.name!='compare' or not (ROOT/'experiments/registry.csv').is_file():
        raise SystemExit('Extract to code/compare/stage49_v02')
    if a.action=='check':
        return check_data(a.depth,a.model=='zero')
    if not a.model:
        parser.error('choose one model')
    for child in ['weights','sources','envs','logs','cache']:
        (BASE/child).mkdir(exist_ok=True)
    os.environ.update(TORCH_HOME=str(BASE/'cache/torch'),HF_HOME=str(BASE/'cache/hf'),OMP_NUM_THREADS='1',PYTHONNOUSERSITE='1')
    group=ENVS[a.model]
    env=BASE/'envs'/group
    if a.action=='install':
        return install(group,env)
    if a.action=='weights':
        return weights(a.model)
    if not (env/'conda-meta/history').exists():
        raise SystemExit('First run install '+a.model)
    extra=['--depth',a.depth.resolve()] if a.depth else []
    cmd=[CONDA,'run','--no-capture-output','-p',env,'python','-B','-u',APP,a.action,a.model,*extra]
    with subprocess.Popen(list(map(str,cmd)),cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
        out=None
        for line in proc.stdout:
            print(line,end='',flush=True)
            if line.startswith('RETURN '):
                out=Path(line[7:].strip())
        if proc.wait() or out is None:
            raise SystemExit('Run failed, see output above')
    result=json.loads((out/'summary.json').read_text())['all']
    print('VALID',result['valid'],'/',result['n'])
    print('OUTPUT',out)
if __name__=='__main__':
    main()
