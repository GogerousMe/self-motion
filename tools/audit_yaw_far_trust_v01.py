from audit_yaw_depth_roles_v01 import (np, base, p, seq, src, sha, load, dump,
    DT, Path, ROOT, score, stamp, register, longest_run, verify_freeze)
from yaw_far_trust_v01 import solve, predict


def main():
    parent = next(base.glob('20261220_162353*'))
    verify_freeze(load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'])
    for folder in (parent, p, seq):
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    prev = np.load(parent/'predictions.npz')
    raw, report = {}, {}

    def run(key, flow, q, xy, k, d, dt, gt, speed, truth=None):
        results = predict(flow, q, xy, k, d, dt)
        for method, old in [('full_seed','base'),('both','far_first'),('both_seed','far')]:
            np.testing.assert_allclose(results[method], prev[key+'_'+old][:,0], atol=1e-7, rtol=0)
        moving = speed>0
        mix = moving & (abs(gt)>=.01)
        straight = moving & ~mix
        masks = {'all':moving, 'still_or_turn':~moving, 'fast':speed>=20}
        if truth is not None:
            masks.update({str(s):speed==s for s in [1,5,10,20,30]})
        if key=='half104':
            far = d.argsort(1).argsort(1)>=16
            for region, m in [('near',~far),('far',far)]:
                for axis in [0,1]:
                    v = flow.copy()
                    v[:,:,axis] = np.where(m, truth[:,:,axis], flow[:,:,axis])
                    corrected = solve(v,q,xy,k,d,dt)
                    for name in ['full_seed','both']:
                        results[region+'uv'[axis]+'_'+name] = corrected[name]
        stats = report[key] = {}
        for name, yaw in results.items():
            assert np.isfinite(yaw).all()
            raw[key+'_'+name] = yaw
            if name.endswith('spread') or name=='use':
                continue
            stats[name] = {n:score(yaw,gt,m) for n,m in masks.items()}
            if key.startswith('sequence'):
                stats[name]['longest'] = longest_run((abs(yaw[80:160])>=.3).tolist())
            original = abs(results['full_seed'][straight])>=.3
            alarm = abs(yaw[straight])>=.3
            stats[name]['removed_added'] = [int((original&~alarm).sum()),int((~original&alarm).sum())]
        delta = abs(results['both']-gt)-abs(results['full_seed']-gt)
        for group, m in [('chosen',results['use']),('fallback',~results['use']),
                         ('fast_chosen',results['use']&(speed>=20)),('fast_fallback',~results['use']&(speed>=20))]:
            v = delta[mix&m]
            stats[group] = dict(n=len(v), improved=int((v<0).sum()),
                mean_delta=float(v.mean()) if len(v) else None, straight=int((straight&m).sum()))
        raw[key+'_gt'],raw[key+'_speed'] = gt,speed

    f = np.load(p/'records.npz')
    meta = load(p/'plan.json')
    speed = np.array([c['kmh'] for c in meta['cases']])
    for j, ms in enumerate(meta['intervals_ms']):
        l = f['local'][:,j]
        for i, scale in enumerate(['full','half']):
            run(scale+ms,l[:,:,2+2*i:4+2*i],l[:,:,6+i],f['xy'][:,4],meta['intrinsics'],
                f['depth'],int(ms)/1000,f['yaw'][:,j,0],speed,l[:,:,:2])
    info = load(seq/'run.json')
    assert sha(src)==info['files']['inputs.npz']
    data = np.load(src)
    fields = data['fields']
    for label,z in [('ref',data['ref']),('pi3',fields[:,:,3])]:
        run('sequence_'+label,fields[:,:,:2]/DT,fields[:,:,2],data['xy'],info['intrinsics'],
            z,DT,data['gt'],np.repeat([0,30,0,0,30,30],80))
    out = base/(stamp()+'__yaw_far_trust_160x48_f001128__numpy_cpu__r01')
    out.mkdir()
    np.savez_compressed(out/'predictions.npz',**raw)
    dump(out/'summary.json',report)
    paths = [parent/'predictions.npz',p/'records.npz',p/'plan.json',seq/'run.json',src,Path(__file__),
        ROOT/'docs/AIRSIM_FAR_TRUST_PROTOCOL_V01.md',ROOT/'tools/audit_axis_reliability_v01.py',
        ROOT/'tools/audit_yaw_depth_roles_v01.py',ROOT/'tools/airsim_depth_common_v01.py']
    paths += [ROOT/'tools/prototypes'/('yaw_'+n+'_v01.py') for n in
              ['far_trust','depth_roles','axis_reliability','spatial_consistency']]
    register(out,'validation',[parent.name,p.name,seq.name],{x.relative_to(ROOT).as_posix():sha(x) for x in paths},
        'python tools/audit_yaw_far_trust_v01.py. Paired far axis and quadrant stability. Yaw deg/s.')
    print(out)


if __name__=='__main__':
    main()
