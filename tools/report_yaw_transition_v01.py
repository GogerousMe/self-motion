"""Read-only paired temporal audit. Supply validation run ID."""
import sys
from statistics import mean
from check_yaw_transition_v01 import ROOT, load, digest, np, PAIRS, REFERENCE, EVENT


def main(run):
    path = ROOT/'experiments/validation'/run
    assert all(digest(path/k)==h for k,h in load(path/'checksums.json').items())
    assert all(digest(ROOT/k)==h for k,h in load(path/'data_hashes.json').items())
    bundle = ROOT/load(path/'artifact.json')['input_paths'][0]
    rows = load(path/'predictions.json')
    data = {(r['group'],r['mode'],r['offset']):r for r in rows}
    groups = sorted({r['group'] for r in rows})
    for group in groups:
        def images(mode):
            return np.fromfile(bundle/(group+'_'+mode+'.dat'),dtype='u1',offset=25).reshape(48,48,160)
        for mode,(before,after) in PAIRS.items():
            with np.load(path/'sequences'/(group+'_'+mode)/'local_v1_rates.npz') as f:
                assert f['rates'].shape==(28,32,9,28)
                np.testing.assert_array_equal(f['source_frames'],np.arange(20,48))
            np.testing.assert_array_equal(images(mode)[:EVENT+1],images(REFERENCE[before])[:EVENT+1])
            np.testing.assert_array_equal(images(mode)[EVENT:],images(REFERENCE[after])[EVENT:])
    for mode in PAIRS:
        sel = [r for r in rows if r['mode']==mode]
        print(mode,'recovery local/locked/free',[list(s['recovery'].values()) for s in load(path/'summary.json') if s['mode']==mode])
        def show(label,rr):
            vals = [mean(r[k] for r in rr) for k in ('gt','local','locked','free','translation','u','v')]
            vals += [mean(abs(r[k]-r['gt']) for r in rr) for k in ('locked','free')]
            print(label,*[round(x,5) for x in vals],sum(abs(r['free'])>=.3 and abs(r['gt'])<1e-5 for r in rr))
        if mode in REFERENCE.values():
            show('steady',sel)
            continue
        for i in range(-4,5):
            show(i,[r for r in sel if r['offset']==i])
        show('change',[r for r in sel if abs(r['offset'])<4])
        for g in groups:
            before,after = PAIRS[mode]
            for k in ('local','translation'):
                changed = [i for i in range(-4,1) if abs(data[g,mode,i][k]-data[g,REFERENCE[before],i][k])>1e-8]
                settled = [i for i in range(5) if abs(data[g,mode,i][k]-data[g,REFERENCE[after],i][k])>1e-8]
                print(g, k, 'first difference and first sustained match',min(changed,default=None),max(settled,default=-1)+1)


if __name__=='__main__':
    main(sys.argv[1])
