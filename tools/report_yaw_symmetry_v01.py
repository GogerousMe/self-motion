"""Independent checks and error-symmetry diagnostic. Truth only in offline controls."""
import sys
from check_yaw_symmetry_v01 import ROOT,N,CENTER,load,digest,np,estimate,MIRROR,paired


def strict(flow,q):
    """Also equalize original quality before every robust pair update."""
    q = np.asarray(q)
    return paired(flow,.5*(q+q[MIRROR])*(q>0)*(q[MIRROR]>0))


def sym_control(row):
    f = np.array(row['flow'])
    e = f-np.array(row['truth'])
    # Under true forward translation, remove only the mirror-odd error of v.
    # Using error rather than raw flow preserves genuine depth discontinuities.
    f[:,1] -= .5*(e[:,1]-e[MIRROR,1])
    return estimate(f,row['quality'],'open')[0]


def main(run):
    path = ROOT/'experiments/validation'/run
    for k,h in load(path/'checksums.json').items():
        assert digest(path/k)==h
    for k,h in load(path/'data_hashes.json').items():
        assert digest(ROOT/k)==h
    bundle = ROOT/'input/stimuli/selfmotion'/load(path/'artifact.json')['stimulus_ids'][0]
    refs = {}
    for s in load(path/'scene_manifest_before_generation.json'):
        img = np.fromfile(bundle/(s['name']+'.dat'),dtype='u1',offset=25).reshape(N,48,160)[CENTER]
        np.testing.assert_array_equal(refs.setdefault(s['group'],img),img)
        with np.load(path/'sequences'/s['name']/'local_v1_rates.npz') as f:
            assert f['rates'].shape==(12,32,9,28)
            np.testing.assert_array_equal(f['source_frames'],np.arange(20,32))
    rows = load(path/'predictions.json')
    assert len(rows)==1184
    for r in rows:
        if r['mode']=='forward_only':
            r['sym_v']=sym_control(r)
            r['strict']=strict(r['flow'],r['quality'])
            if r['old'] and abs(r['open'])>=.3:
                print('old',r['p'],*[round(r[k],4) for k in ('open','initial','balanced','fix_u','fix_v','sym_v')])
    def show(label,rr):
        y = np.array([r['gt'] for r in rr])
        keys = ['open','initial','balanced']
        if all('sym_v' in r for r in rr):
            keys += ['fix_u','fix_v','sym_v','ideal','strict']
        print(label,len(rr),end=' ')
        for k in keys:
            a = np.array([r[k] for r in rr])
            print(k,round(float(abs(a-y).mean()),4),int(((y==0)&(abs(a)>=.3)).sum()),
                  int((a*y<0).sum()),end=' ')
        print()
    new = [r for r in rows if not r['old']]
    for mode in sorted({r['mode'] for r in new}):
        rr = [r for r in new if r['mode']==mode]
        show(mode,rr)
        for val in sorted({r['speed'] or abs(r['gt']) for r in rr}):
            show(val,[r for r in rr if (r['speed'] or abs(r['gt']))==val])
    for group in sorted(refs):
        show(group,[r for r in new if r['group']==group and r['mode']=='forward_only'])
    for old in (True,False):
        rr = [r for r in rows if r['old']==old and r['mode']=='forward_only']
        failed = [r for r in rr if abs(r['open'])>=.3]
        if failed:
            show('forward failure subset old='+str(old),failed)
    print('new failures',[(r['seq'],r['p'],round(r['open'],3)) for r in new if not r['gt'] and abs(r['open'])>=.3])


if __name__=='__main__':
    main(sys.argv[1])
