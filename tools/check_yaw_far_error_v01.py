"""Post-hoc controls. All truth-assisted methods are diagnostic only."""
from audit_yaw_far_error_v01 import (base,p,load,sha,ROOT,np,design,top4,estimate_yaw,
    score,Path,dump,stamp,register)

def main():
    parent = next(base.glob('20261220_171616*'))
    for folder in (parent,p):
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    f = np.load(p/'records.npz')
    config = load(p/'plan.json')
    a = design(f['xy'][:,4],config['intrinsics'],f['depth'],.104)
    l = f['local'][:,config['intervals_ms'].index('104')]
    flow,q = l[:,:,4:6],l[:,:,7]
    z = np.load(parent/'predictions.npz')
    def read(k):
        return z['half104_'+k]
    far, speed, gt = map(read,['input_far','input_speed','input_gt'])
    u,t = read('input_u'), read('truth')
    np.testing.assert_allclose(flow[:,:,0],u)
    report,raw = {},{}
    def test(name,**kwargs):
        y = estimate_yaw(flow,q,a,.104,**kwargs)
        raw[name] = y
        report[name] = dict(all=score(y,gt,speed>0),fast=score(y,gt,speed>=20))
    test('base')
    np.testing.assert_allclose(raw['base'],read('yaw_base'))
    for label, risk in [('actual',abs(u-t)),('geometry',read('risk_depth'))]:
        mask = top4(risk,far)
        test(label+'_half',reduce=mask)
        test(label+'_fix',replacement=t,far=mask)
        test(label+'_rest',replacement=t,far=far&~mask)
    np.testing.assert_allclose(raw['geometry_half'],read('yaw_depth'))
    test('all_fix',replacement=t,far=far)
    out = base/(stamp()+'__yaw_far_error_controls_160x48_f000216__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',report)
    np.savez_compressed(out/'predictions.npz',**raw)
    files = [parent/'predictions.npz',p/'records.npz',p/'plan.json',Path(__file__),
        ROOT/'tools/audit_yaw_far_error_v01.py',ROOT/'tools/audit_axis_reliability_v01.py']
    files += [ROOT/'tools/prototypes'/('yaw_'+n+'_v01.py') for n in
              ['far_error','axis_reliability','spatial_consistency']]
    register(out,'validation',[parent.name,p.name],{x.relative_to(ROOT).as_posix():sha(x) for x in files},
             'python tools/check_yaw_far_error_v01.py. Post-hoc oracle far horizontal controls, half104.')
    print(out)

if __name__=='__main__':
    main()
