"""Unpack into airsim_metric_v02/stage3_v01 and run with mstd Python."""
from pathlib import Path
import argparse, os, sys, subprocess, hashlib, json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WEIGHT='metric_depth_vit_large_800k.pth'
DIGEST='15328ffc42b528b95f188687418f6f03b3f123eb34ccdbd686c112abbea6d972'


def run(*cmd,cwd=ROOT):
    print('Running',*cmd,flush=True)
    subprocess.run(cmd,cwd=cwd,check=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['setup','continuous','cadence'])
    parser.add_argument('model',choices=['metric3d','da3','depthpro','pi3'])
    parser.add_argument('stage',nargs='?',choices=['smoke','full'])
    a=parser.parse_args()
    if a.action!='cadence' and a.model!='metric3d':
        parser.error('only metric3d needs setup and continuous runs')
    if (a.stage is None)!=(a.action=='setup'):
        parser.error('specify smoke or full for inference only')
    launcher=ROOT/'run_metric_server_v02.py'
    if not launcher.is_file():
        raise FileNotFoundError(launcher)
    if a.action=='setup':
        os.environ.update(PIP_DEFAULT_TIMEOUT='300',PIP_RETRIES='15')
        run(sys.executable,'-u',launcher,'setup','metric3d')
        return
    if a.model=='metric3d':
        cache=ROOT.parent/'weights/metric3d'
        p=cache/'hub/checkpoints'/WEIGHT
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1048576),b''):
                h.update(b)
        if h.hexdigest()!=DIGEST:
            raise ValueError('check '+str(p))
        os.environ['TORCH_HOME']=str(cache)
    if a.action=='continuous':
        run(sys.executable,'-u',launcher,a.stage,'metric3d')
        return
    os.environ['HF_HUB_OFFLINE']='1'
    base=ROOT/'work'/a.model
    if a.model=='pi3':
        repo=ROOT.parent/'Pi3MOS-SLAM-main'
        env=['-n','mstd_pi3']
    else:
        marker={'da3':'src/depth_anything_3/api.py','depthpro':'src/depth_pro/depth_pro.py',
                'metric3d':'hubconf.py'}[a.model]
        matches=[p for p in (base/'source').rglob(Path(marker).name) if p.as_posix().endswith('/'+marker)]
        if len(matches)!=1:
            raise ValueError(matches)
        repo=matches[0].parents[len(Path(marker).parts)-1]
        env=['-p',base/'env']
    run(os.environ.get('CONDA_EXE') or 'conda','run','--no-capture-output',*env,
        'python','-u',HERE/'infer_cadence_depth_v01.py',a.model,a.stage,cwd=repo)


if __name__=='__main__':
    main()
