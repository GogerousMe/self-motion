"""Check archived stage 4.9 comparison and same-center errors around 33 m."""
from airsim_depth_common_v01 import ROOT,np,Path,register,stamp,sha,load,csv
p=ROOT/'outputs/comparisons/airsim/20261224_215613_335286__road090__stage49__v01'
meta=load(p/'artifact.json')
def read(f):
 with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
D={load(ROOT/'exports'/i/'config.json')['model']:read(ROOT/'exports'/i/'continuous.csv') for i in meta['parent_run_ids']}

files=[Path(__file__),p/'artifact.json',p/'comparison.csv']
for k,h in meta['input_sha256'].items():
    if sha(ROOT/k)!=h:
        raise ValueError(k)
for k,h in load(p/'checksums.json').items():
    if sha(p/k)!=h:
        raise ValueError(k)
q=ROOT/'outputs/comparisons/airsim/20261223_214059_103783__road090__stage48__v01'
files.append(q/'continuous.csv')
if sha(files[-1])!=load(q/'checksums.json')['continuous.csv']:
    raise ValueError(q)
ref=[r for r in read(files[-1]) if r['model']=='metric3d']
keys=lambda rows:[(r['sequence'],int(r['frame'])) for r in rows]
for name,rs in D.items():
    if keys(rs)!=keys(ref):raise ValueError(name)
    for field in ('vz_gt','omega_gt'):
        np.testing.assert_allclose([float(r[field]) for r in rs],[float(r[field]) for r in ref])
for field in ('vz','omega'):
    np.testing.assert_allclose([float(r[field]) for r in D['mstd']],[float(r[field]) for r in ref],atol=1e-7)
mask=np.logical_and.reduce([[r['valid']=='True' for r in rs] for rs in D.values()])
near=mask & np.array([r['sequence'] in ('straight_20','straight_30','start_stop') and 32<=float(r['offset_m'])<=34 for r in ref])
straight=mask & np.array([r['sequence'].startswith('straight_') for r in ref])
def omega(m):return np.array([float(r['omega']) for r in D[m]])
base=abs(omega('mstd'))>=.3
out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__stage49_positions__v01')
out.mkdir(parents=True)
with (out/'positions.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['method','group','n','alarms','negative_alarms','also_mstd','omega_mae','vz_mae'])
    for name,rs in D.items():
        x=omega(name)
        v=np.array([float(r['vz'])-float(r['vz_gt']) for r in rs])
        for label,m in [('near33',near),('straight',straight),('other',straight & ~near)]:
            alarm=(abs(x)>=.3)&m
            row=[name,label,m.sum(),alarm.sum(),((x<=-.3)&m).sum(),(alarm&base).sum(),abs(x[m]).mean(),abs(v[m]).mean()]
            w.writerow(row)
            if label!='other':print(*row)
with (out/'centers.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['sequence','frame','offset_m',*D])
    for i in np.flatnonzero(near):
        r=ref[i]
        w.writerow([r['sequence'],r['frame'],r['offset_m'],*[rs[i]['omega'] for rs in D.values()]])
register(out,'comparison',[p.name,q.name],{f.relative_to(ROOT).as_posix():sha(f) for f in files},'python -B tools/audit_stage49_positions_v01.py | matched centers, 32-34 m post hoc')
print(out)
