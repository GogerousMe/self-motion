"""Paired road090 replay with V1 and ideal motion. No new scale fitting."""
from itertools import groupby
from audit_airsim_planar_v01 import (ROOT, base, seq, src, np, DT, load, dump,
    estimate, geometry, summarize, register, sha, stamp, Path)


def main():
    parents = [next(base.glob(prefix+'*')) for prefix in
               ('20261220_190649_', '20261221_142140_531194', '20261221_142141_535357')]
    files = [Path(__file__).resolve(), src, seq/'run.json', ROOT/'tools/audit_airsim_planar_v01.py',
             ROOT/'tools/run_airsim_ideal_v01.py', ROOT/'tools/prototypes/planar_motion_v01.py']
    for parent in parents:
        for name, digest in load(parent/'checksums.json').items():
            assert sha(parent/name) == digest
            files.append(parent/name)
    data = np.load(src)
    prior = np.load(parents[0]/'predictions.npz')
    scale = load(parents[0]/'summary.json')['scale_m_per_unit']
    z = data['ref']
    fields = data['fields']
    depths = dict(airsim=z, pi3=fields[:,:,3]*scale)
    for name, parent in zip(('depthpro','da3'),parents[1:]):
        depths[name] = np.load(parent/'predictions.npz')['depth_m']
        files.extend((ROOT/'exports/airsim_metric_v02/returns').glob(name+'_*.npz'))
    t = np.arange(16,96)[:,None]+np.arange(-1,2)
    pos, rot = [data[n][:,t].reshape((480,3)+data[n].shape[2:]) for n in ('pos','rot')]
    k = load(seq/'run.json')['intrinsics']
    ideal = np.array([geometry(data['xy'],k,d,x,r)[0]/DT for d,x,r in zip(z,pos,rot)])
    i = np.arange(480)
    masks = dict(static=i<80, straight=(i>=120)&(i<160), pure_yaw=(i>=160)&(i<320), mixed=i>=320)
    report = {}
    raw = dict(center=prior['seq_center_frame'],case=prior['seq_case'],
               omega_gt=data['gt'],vz_gt=prior['seq_vz_gt'])
    for name, depth in depths.items():
        valid = (z>0)&(z<=80)
        ratio = np.divide(depth,z,out=np.full(z.shape,np.nan),where=valid)
        frame = np.nanmedian(ratio,axis=1)
        raw[name+'_ratio'] = frame
        entry = report[name] = {}
        for group,m in masks.items():
            entry[group] = dict(abs_rel=float(np.nanmean(abs(ratio[m]-1))),
                frame_ratio_p05_p50_p95=np.percentile(frame[m],[5,50,95]).tolist())
        for mode,flow in [('v1',fields[:,:,:2]/DT),('ideal',ideal)]:
            est = estimate(flow,fields[:,:,2],data['xy'],k,depth,DT,meters_per_unit=1.)
            w = est['omega_deg_s']
            stats = summarize(est,data['gt'],raw['vz_gt'],masks)
            for group,m in masks.items():
                if group in ('mixed','pure_yaw'):
                    stats[group]['correct'] = int((w[m]*data['gt'][m]>0).sum())
                else:
                    stats[group]['longest'] = max((len(list(g)) for alarm,g in
                        groupby(abs(w[m])>=.3) if alarm),default=0)
            entry[mode] = stats
            raw.update({name+'_'+mode+'_'+key:v for key,v in est.items()})
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__metric_depth__v01')
    out.mkdir(parents=True)
    dump(out/'summary.json',report)
    np.savez_compressed(out/'predictions.npz',**raw)
    register(out,'comparison',[x.name for x in parents+[seq]],
             {p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python tools/compare_airsim_metric_returns_v01.py. Same road090 centers, 160x48 104ms, 32 points. Straight 56-95. Pi3 fixed calibration.')
    print(out)


if __name__ == '__main__':
    main()
