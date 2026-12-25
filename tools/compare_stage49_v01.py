"""Combine full returns locally. Keep availability separate from paired accuracy."""
from airsim_depth_common_v01 import ROOT,register,load,sha,dump,Path,stamp
from stage49_v01 import ROWS,CASES,summarize
import csv,sys,numpy as np

records={}
files=[Path(__file__),ROOT/'tools/stage49_v01.py']
parents=[]
depth=set()
runners=set()
truth=None
for arg in sys.argv[1:]:
    folder=Path(arg).resolve()
    meta=load(folder/'artifact.json')
    if not folder.name.endswith('_full__v01') or meta['id']!=folder.name or meta['status']!='completed':
        raise ValueError(folder)
    parents.append(folder.name)
    files.append(folder/'checksums.json')
    for key,val in load(folder/'checksums.json').items():
        p=folder/key
        if sha(p)!=val:
            raise ValueError(p)
        files.append(p)
    name=load(folder/'config.json')['model']
    if name in records:
        raise ValueError(name)
    runners.update(v for k,v in meta['input_sha256'].items() if k.endswith('stage49_v01.zip'))
    if name=='mapanything':
        if any(k.endswith('full.npz') for k in meta['input_sha256']):
            raise ValueError('unexpected external depth for RGB-only baseline')
    elif name!='zero':
        depth.add(next(v for k,v in meta['input_sha256'].items() if k.endswith('full.npz')))
    with (folder/'continuous.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if [(r['sequence'],int(r['frame'])) for r in rows]!=[(CASES[i],j) for i,j in ROWS]:
        raise ValueError('alignment')
    for r in rows:
        for key in r.keys()-{'sequence','reason','valid'}:
            r[key]=float(r[key])
        r['frame']=int(r['frame'])
    gt=np.array([[r['vz_gt'],r['omega_gt']] for r in rows])
    if truth is not None:
        np.testing.assert_array_equal(truth,gt)
    truth=gt
    records[name]=rows
if len(runners)!=1 or len(depth)>1 or len(records)<2:
    raise ValueError('need at least two distinct full methods with same runner and depth')
mask=np.logical_and.reduce([[r['valid']=='True' and np.isfinite([r['vz'],r['omega']]).all() for r in rows] for rows in records.values()])
if not mask.any():
    raise ValueError('no shared outputs')
out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__stage49__v01')
out.mkdir(parents=True)
table=[]
for name,rows in records.items():
    for label,subset in [('all_available',rows),('paired',[r for r,ok in zip(rows,mask) if ok])]:
        report=summarize(subset)
        for group,m in report.items():
            if label=='paired':
                m.pop('transitions',None)
            table.append(dict(model=name,scope=label,group=group,**{k:v for k,v in m.items() if k!='transitions'}))
        dump(out/(name+'_'+label+'.json'),report)
with (out/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in table for k in r)))
    w.writeheader()
    w.writerows(table)
register(out,'comparison',parents,{p.relative_to(ROOT).as_posix():sha(p) for p in files},
         'python -B tools/compare_stage49_v01.py | all and paired, same road090 centers')
print(out)
