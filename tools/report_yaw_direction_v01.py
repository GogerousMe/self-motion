"""Read-only direction checks and matched error breakdown."""
import sys
from check_yaw_direction_v01 import ROOT,PARENT,load,digest,np,CENTER,estimate


def report(rows):
    for mode in sorted({r['mode'] for r in rows}):
        for level in (None,.5,1.5) if mode=='yaw' else (None,):
            rr = [r for r in rows if r['mode']==mode and (level is None or abs(r['gt'])==level)]
            if not rr:
                continue
            y = np.array([r['gt'] for r in rr])
            print(mode,level,len(rr))
            for k in ('base','vertical','joint','open','locked'):
                a = np.array([r[k] for r in rr])
                e = abs(a-y)
                m = abs(y)>1e-5
                print(k,round(float(e.mean()),4),int((~m&(abs(a)>=.3)).sum()),
                      round(float(e[m].mean()),4) if m.any() else '-',int((a*y>0).sum()))
            if 'forward' in rr[0]:
                z = np.array([r['forward'] for r in rr])
                print('forward mean, >.08',round(float(z.mean()),4),int((z>.08).sum()))
                if mode=='yaw':
                    shift = np.array([r['shift'] for r in rr])
                    locked = np.array([r['locked'] for r in rr])
                    joint = np.array([r['joint'] for r in rr])
                    print('mean |shift|, same sign, lock wins, gains locked/joint',
                          round(float(abs(shift).mean()),5),int((shift*y>0).sum()),
                          int((abs(locked-y)<abs(joint-y)).sum()),locked@y/(y@y),joint@y/(y@y))


def audit(run):
    p = ROOT/'experiments/validation'/run
    assert all(digest(p/k)==h for k,h in load(p/'checksums.json').items())
    assert all(digest(ROOT/k)==h for k,h in load(p/'data_hashes.json').items())
    refs = {}
    for path in (p.parent/PARENT,p):
        bundle = ROOT/'input/stimuli/selfmotion'/load(path/'artifact.json')['stimulus_ids'][0]
        for s in load(path/'scene_manifest_before_generation.json'):
            img = np.fromfile(bundle/(s['name']+'.dat'),dtype='u1',offset=25).reshape(32,48,160)[CENTER]
            np.testing.assert_array_equal(img,refs.setdefault(s['group'],img))
            with np.load(path/'sequences'/s['name']/'local_v1_rates.npz') as f:
                assert f['rates'].shape==(12,32,9,28)
                np.testing.assert_array_equal(f['source_frames'],np.arange(20,32))
    report(load(p/'predictions.json'))


def replay():
    parent = ROOT/'experiments/validation'/PARENT
    p = parent.parent/load(parent/'artifact.json')['parent_run_ids'][0]
    for k in ('fields.npz','endpoints.json'):
        assert digest(p/k)==load(p/'checksums.json')[k]
    rows = load(p/'endpoints.json')
    with np.load(p/'fields.npz') as f:
        fields,weights = f['flow'],f['quality']
    for r,field,q in zip(rows,fields,weights):
        for k in ('locked','vertical','lateral','open'):
            r['joint' if k=='lateral' else k] = estimate(field,q,k)[0]
    report(rows)


if __name__=='__main__':
    audit(sys.argv[1]) if len(sys.argv)>1 else replay()
