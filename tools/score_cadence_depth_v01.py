"""Score a single matched cadence return. Pi3 fixed-104 primary, matched timing secondary."""
import argparse
from audit_airsim_planar_v01 import ROOT, Path, base, p, np, sha, load, dump, estimate, summarize, stamp, register

bundle=ROOT/'exports/airsim_stage3__20261221_144208_746611__v01'
prior=next(base.glob('20261220_190649_*'))
models={'depthpro':'apple/ml-depth-pro','da3':'depth-anything/DA3METRIC-LARGE',
        'metric3d':'Metric3D-v2/ViT-Large','pi3':'pi3'}


def score(depths):
    meta=load(p/'plan.json')
    f=np.load(p/'records.npz')
    ref=np.load(prior/'predictions.npz')
    speed=ref['speed_kmh']
    move=speed>0
    turn=ref['turn']!=0
    groups=dict(static=~move&~turn,pure_yaw=~move&turn,straight=move&~turn,
                mixed=move&turn,moving=move)
    for s in (1,5,10,20,30):
        for g in ('straight','mixed','moving'):
            groups[g+str(s)]=(speed==s)&groups[g]
    report,raw={},dict(speed=speed,case=ref['case'],turn=ref['turn'])
    for j,ms in enumerate(meta['intervals_ms']):
        z=depths[ms]
        ratio=z/f['depth']
        raw['depth_'+ms]=z
        local=f['local'][:,j]
        for i,scale in enumerate(('full','half')):
            key=scale+ms
            e=estimate(local[:,:,2+2*i:4+2*i],local[:,:,6+i],f['xy'][:,4],
                       meta['intrinsics'],z,int(ms)/1000,meters_per_unit=1.)
            gt=ref['omega_gt_'+ms]
            stats=summarize(e,gt,ref['vz_gt_'+ms],groups)
            for g,m in groups.items():
                r=ratio[m][f['depth'][m]<=80]
                stats[g].update(depth_abs_rel=float(abs(r-1).mean()),median_ratio=float(np.median(r)))
                if turn[m].all():
                    stats[g]['correct']=int((e['omega_deg_s'][m]*gt[m]>0).sum())
            report[key]=stats
            raw.update({key+'_'+k:v for k,v in e.items()})
    return report,raw


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('result',type=Path)
    path=parser.parse_args().result.resolve()
    name=path.name.split('_')[0]
    pi=name=='pi3'
    trial=path.with_name(name+'_smoke.npz')
    files=[path,trial,bundle/'manifest.json',bundle/'infer_cadence_depth_v01.py',
           Path(__file__).resolve(),ROOT/'tools/audit_airsim_planar_v01.py',
           ROOT/'tools/prototypes/planar_motion_v01.py']
    for folder in (p,prior,bundle):
        for n,h in load(folder/'checksums.json').items():
            if n in ('records.npz','plan.json','summary.json','predictions.npz','manifest.json','infer_cadence_depth_v01.py'):
                assert sha(folder/n)==h
                files.append(folder/n)
    a,b=np.load(trial),np.load(path)
    for k in ('model','input_sha256','manifest_sha256','runner_sha256','state_sha256','unit','fx_px'):
        assert a[k]==b[k]
    assert b['model']==models[name] and b['manifest_sha256']==sha(files[2])
    assert b['input_sha256']==load(files[2])['rgb'] and b['runner_sha256']==sha(files[3])
    assert b['unit']==('relative' if pi else 'm') and b['fx_px']==load(p/'plan.json')['intrinsics']['fx_px']*4
    times=[26,52,104] if pi else [0]
    rows=np.array([(i,t) for i in range(216) for t in times])
    np.testing.assert_array_equal(b['rows'],rows)
    mask=np.isin(rows[:,0],[0,1,3,4,213,215])
    np.testing.assert_array_equal(a['rows'],rows[mask])
    z=b['depth']
    assert z.shape==(len(rows),48,160) and np.isfinite(z).all() and z.min()>0
    np.testing.assert_allclose(a['depth'],z[mask],rtol=1e-5,atol=1e-6)
    xy=np.load(p/'records.npz')['xy'][:,4]
    factor=load(prior/'summary.json')['scale_m_per_unit'] if pi else 1.
    sample=z[:,xy[:,1],xy[:,0]].astype(float)*factor
    data={str(t):sample[rows[:,1]==(t if pi else 0)] for t in [26,52,104]}
    stats,raw=score({t:data['104'] for t in data})
    report=dict(primary=stats,scale=factor,model=models[name],state=str(b['state_sha256']),
                median_seconds=float(np.median(b['seconds'])),peak_bytes=int(b['peak_bytes']))
    if pi:
        assert a['weights_sha256']==b['weights_sha256']
        report['matched'],extra=score(data)
        raw.update({'matched_'+k:v for k,v in extra.items()})
    inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files}
    out=base/(stamp()+'__cadence_'+name+'_160x48_f000216__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',report)
    np.savez_compressed(out/'predictions.npz',**raw)
    register(out,'validation',[bundle.name,p.name,prior.name],inputs,
             'python tools/score_cadence_depth_v01.py '+path.relative_to(ROOT).as_posix())
    print(out)


if __name__=='__main__':
    main()
