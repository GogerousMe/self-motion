"""Shared utilities for a paired image-only depth experiment."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys, json, hashlib, csv
from pathlib import Path
from datetime import datetime,timezone,timedelta
ROOT = Path(__file__).resolve().parents[1]
if (ROOT/'src').is_dir():
    sys.path[:0] = [str(ROOT/p) for p in ('cache/time_acceptance_python_deps','src','tools','tools/prototypes')]
import numpy as np
CASES = ('static','translation','rotation_ym001','rotation_yp001',
         'translation_rotation_ym001','translation_rotation_yp001')
DT = .104

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def dump(p,v):
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def stamp():
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')

def register(out,kind,parents,inputs,note):
    artifact = dict(schema='mstd-artifact-v1',id=out.name,kind=kind,status='completed',
        parent_run_ids=parents,stimulus_ids=[],input_paths=list(inputs),input_sha256=inputs,notes=note)
    dump(out/'artifact.json',artifact)
    dump(out/'checksums.json',{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='checksums.json'})
    path = ROOT/'experiments/registry.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        keys = csv.DictReader(f).fieldnames
    row = dict(id=out.name,kind=kind,path=out.relative_to(ROOT).as_posix(),legacy_path='',status='completed',
        parent_run_ids=';'.join(parents),stimulus_ids='',notes=note)
    with path.open('a',encoding='utf-8',newline='') as f:
        csv.DictWriter(f,fieldnames=keys).writerow(row)

def fit(flow,q,xy,k,rho=None):
    """Horizontal translation and yaw, fixed IRLS. No pose/motion labels."""
    flow,q = np.asarray(flow,float),np.asarray(q,float)
    if flow.shape!=(32,2) or q.shape!=(32,) or not np.isfinite(flow).all() or not np.isfinite(q).all() or np.any(q<0):
        raise ValueError('invalid local support')
    x=(xy[:,0]-k['cx_px'])/k['fx_px']
    y=(xy[:,1]-k['cy_px'])/k['fy_px']
    r=np.ones(32) if rho is None else np.asarray(rho,float)
    if r.shape!=(32,) or not np.isfinite(r).all() or np.any(r<=0):
        raise ValueError('invalid relative inverse depths')
    r=r/r.mean()
    c=DT*np.pi/180
    # Rotation is deg/s. Translation coefficients are camera displacement per frame.
    a=np.r_[np.column_stack((-k['fx_px']*c*(1+x*x),-k['fx_px']*r,k['fx_px']*x*r)),
            np.column_stack((-k['fy_px']*c*x*y,np.zeros(32),k['fy_px']*y*r))]
    b=flow.T.ravel()
    initial=np.r_[.1*q*q,q]
    w=initial.copy()
    for _ in range(7):
        beta,_,rank,_=np.linalg.lstsq(a*np.sqrt(w)[:,None],b*np.sqrt(w),rcond=None)
        if rank!=3: return None
        w=initial*np.minimum(1.,.02/np.maximum(abs(b-a@beta),1e-20))
    return float(beta[0])
