"""Equal-size correction groups to control the number of corrected points."""
from audit_yaw_far_error_v01 import (base,p,load,sha,ROOT,np,design,estimate_yaw,
    score,Path,dump,stamp,register)


def main():
    parent = next(base.glob('20261220_171616*'))
    controls = next(base.glob('20261220_171705*'))
    for folder in (parent,p,controls):
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    f = np.load(p/'records.npz')
    config = load(p/'plan.json')
    a = design(f['xy'][:,4],config['intrinsics'],f['depth'],.104)
    l = f['local'][:,config['intervals_ms'].index('104')]
    z = np.load(parent/'predictions.npz')
    def read(k):
        return z['half104_'+k]
    far,speed,gt = map(read,['input_far','input_speed','input_gt'])
    err = abs(read('input_u')-read('truth'))
    report,raw = {},{}
    for label,risk in [('actual',err),('geometry',read('risk_depth'))]:
        rank = np.argsort(np.where(far,-risk,np.inf),axis=1,kind='stable').argsort(1)
        for i in range(4):
            m = rank//4==i
            assert (m.sum(1)==4).all() and (m<=far).all()
            key = label+str(i)
            y = estimate_yaw(l[:,:,4:6],l[:,:,7],a,.104,replacement=read('truth'),far=m)
            if i==0:
                np.testing.assert_allclose(y,np.load(controls/'predictions.npz')[label+'_fix'])
            raw[key] = y
            report[key] = dict(all=score(y,gt,speed>0),local=float(err[m&(speed>0)[:,None]].mean()))
    out = base/(stamp()+'__yaw_far_quartiles_160x48_f000216__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',report)
    np.savez_compressed(out/'predictions.npz',**raw)
    files = [parent/'predictions.npz',controls/'predictions.npz',p/'records.npz',p/'plan.json',Path(__file__),
        ROOT/'tools/audit_yaw_far_error_v01.py',ROOT/'tools/audit_axis_reliability_v01.py']
    files += [ROOT/'tools/prototypes'/('yaw_'+n+'_v01.py') for n in
              ['far_error','axis_reliability','spatial_consistency']]
    register(out,'validation',[parent.name,controls.name,p.name],{x.relative_to(ROOT).as_posix():sha(x) for x in files},
             'python tools/check_yaw_far_quartiles_v01.py. Equal-size oracle correction, half104.')
    print(out)

if __name__=='__main__':
    main()
