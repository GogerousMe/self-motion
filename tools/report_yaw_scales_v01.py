"""Read-only verification and spatial/seed breakdown for a scale experiment."""
import sys
from check_yaw_scales_v01 import ROOT,N,CENTER,load,digest,np,longest_run,estimate

METHODS = ('open','local','exact')


def region_stats(rows):
    labels = np.asarray([r['regions'] for r in rows])
    def stack(k):
        return np.asarray([r[k] for r in rows])
    err = (stack('flow')-stack('truth'))[:,:,1]
    stats = {}
    for label in ('near','far','edge','plane'):
        select = labels==label
        e = err[select]
        if len(e):
            stats[label] = [len(e),abs(e).mean(),np.percentile(abs(e),95),e.mean(),
                stack('quality')[select].mean(),stack('estimated_scale')[select].mean(),
                stack('reference_scale')[select].mean()]
    return stats


def summary(rows,k):
    y = np.array([r['gt'] for r in rows])
    a = np.array([r[k] for r in rows])
    moving = abs(y)>1e-6
    e = abs(a-y)
    bad = (abs(a)>=.3)&~moving
    n = max(longest_run(b.tolist()) for b in bad.reshape(-1,8))
    return [int(bad.sum()),n,e[~moving].mean() if not moving.all() else None,
            e[moving].mean() if moving.any() else None,
            np.percentile(e[moving],95) if moving.any() else None,
            int((a*y>0).sum()),a@y/(y@y) if moving.any() else None]


def show(label,vals):
    print(label,*[round(float(v),5) if v is not None else '-' for v in vals])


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
    assert len(refs)==9 and len({digest_bytes(img) for img in refs.values()})==9
    rows = load(path/'predictions.json')
    new = [r for r in rows if not r['old']]
    assert len(rows)==1568 and len(new)==864
    print('Regions: n MAE p95 bias mean_quality fitted_scale reference_scale')
    for name,rr in [('new',new)]+[(f,[r for r in new if r['family']==f]) for f in sorted({r['family'] for r in new})]:
        for key,values in region_stats(rr).items():
            show(name+' '+key,values)
    print('Methods: false longest zero_MAE moving_MAE moving_p95 correct_direction gain')
    groups = {'new':new,'old':[r for r in rows if r['old']]}
    for key in ('family','speed'):
        for v in sorted({r[key] for r in new}):
            groups[str(v)] = [r for r in new if r[key]==v]
    for label,rr in groups.items():
        print(label,len(rr),sum(r['gt']==0 for r in rr))
        for k in METHODS+(('ideal_open','ideal_exact') if label=='new' else ()):
            show(k,summary(rr,k))
    print('Each seed: false counts, moving MAE, region MAE')
    for name in sorted(refs):
        rr = [r for r in new if r['group']==name]
        show(name,[summary(rr,k)[j] for j in (0,3) for k in METHODS]+[v[1] for v in region_stats(rr).values()])
    # Diagnostic only. Keep all weights and the common-scale solver unchanged.
    for label in ('near','far','edge'):
        for r in new:
            f = np.array(r['flow'])
            mask = np.array(r['regions'])==label
            f[mask,1] = np.array(r['truth'])[mask,1]
            r['replace_v'] = estimate(f,r['quality'],'open')[0]
        show('replace_v_'+label,summary(new,'replace_v'))
    for k in METHODS[1:]:
        print(k,'rescued/new',sum(abs(r['open'])>=.3>abs(r[k]) for r in new if not r['gt']),
              sum(abs(r[k])>=.3>abs(r['open']) for r in new if not r['gt']))


def digest_bytes(img):
    import hashlib
    return hashlib.sha256(img.tobytes()).hexdigest()


if __name__=='__main__':
    main(sys.argv[1])
