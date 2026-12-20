"""Verify paired inputs and evaluate the fixed joint readout on older cached fields."""
import sys
from check_yaw_joint_v02 import ROOT,PARENT,load,digest,joint,np,CENTER


def verify(path):
    checks = load(path/'checksums.json')
    assert all(digest(path/k)==v for k,v in checks.items())


def compare(rows):
    def report(name,rr):
        print(name,len(rr))
        y = np.array([r['gt'] for r in rr])
        for key in ('base','first','joint'):
            a = np.array([r[key] for r in rr])
            moving = abs(y)>1e-5
            print(key, int(((abs(a)>=.3)&~moving).sum()),round(float(abs(a-y).mean()),4),
                  round(float(abs(a-y)[moving].mean()),4) if moving.any() else '-',
                  int((a*y>0).sum()))
    for mode in sorted({r['mode'] for r in rows}):
        report(mode,[r for r in rows if r['mode']==mode])


def replay():
    path = ROOT/'experiments/validation'/PARENT
    verify(path)
    rows = load(path/'endpoints.json')
    with np.load(path/'fields.npz') as f:
        fields,weights = f['flow'],f['quality']
    assert len(rows)==len(fields)==len(weights)
    for r,flow,w in zip(rows,fields,weights):
        r['joint'],r['tx_joint'] = joint(flow,w)
        r['first'] = r['spatial']
    compare(rows)


def audit(run):
    path = ROOT/'experiments/validation'/run
    verify(path)
    assert all(digest(ROOT/k)==v for k,v in load(path/'data_hashes.json').items())
    bundle = ROOT/load(path/'artifact.json')['input_paths'][0]
    reference = {}
    for spec in load(path/'scene_manifest_before_generation.json'):
        name = spec['name']
        images = np.fromfile(bundle/(name+'.dat'),dtype=np.uint8,offset=25).reshape(32,48,160)
        np.testing.assert_array_equal(reference.setdefault(spec['group'],images[CENTER]),images[CENTER])
        with np.load(path/'sequences'/name/'local_v1_rates.npz') as f:
            assert f['rates'].shape==(12,32,9,28)
            np.testing.assert_array_equal(f['source_frames'],np.arange(20,32))
    rows = load(path/'predictions.json')
    assert len(reference)==4 and len(rows)==480
    print(load(path/'summary.json'))
    for r in rows:
        if r['mode']=='translation':
            r['mode']=r['group']
        elif r['mode'] in ('mixed','yaw'):
            r['mode']+='_'+str(abs(r['gt']))
    compare(rows)


if __name__=='__main__':
    if len(sys.argv)==1:
        replay()
    else:
        audit(sys.argv[1])
