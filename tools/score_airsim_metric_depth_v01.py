"""Score complete model returns without fitting an evaluation scale."""
import argparse
from audit_airsim_planar_v01 import (ROOT,base,src,seq,sha,load,dump,register,Path,
    estimate,np,DT,stamp,summarize)
from infer_airsim_metric_depth_v01 import IMAGE_HASH,FX


def compare(z,data,k,truth):
    if not np.isfinite(z).all() or (z<=0).any():
        raise ValueError('invalid sampled depth, no silent fallback')
    fields = data['fields']
    est = estimate(fields[:,:,:2]/DT,fields[:,:,2],data['xy'],k,z,DT,meters_per_unit=1.)
    i = np.arange(480)
    masks = dict(static=i<80,straight=(i>=120)&(i<160),pure_yaw=(i>=160)&(i<320),mixed=i>=320)
    stats = summarize(est,data['gt'],truth,masks)
    for label,m in masks.items():
        ref = data['ref'][m]
        valid = (ref>0)&(ref<=80)
        stats[label]['depth_abs_rel'] = float(abs(z[m][valid]/ref[valid]-1).mean())
        stats[label]['depth_median_ratio'] = float(np.median(z[m][valid]/ref[valid]))
    return stats,est


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('result',type=Path)
    result = parser.parse_args().result.resolve()
    parent = next(base.glob('20261220_190649*'))
    for folder in (parent,seq):
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    runner = ROOT/'tools/infer_airsim_metric_depth_v01.py'
    camera = load(seq/'run.json')
    assert sha(src)==camera['files']['inputs.npz']
    data = np.load(src)
    prior = np.load(parent/'predictions.npz')
    with np.load(result,allow_pickle=False) as f:
        if str(f['runner_sha256'])!=sha(runner):
            runner = ROOT/'tools/infer_airsim_metric_depth_v02.py'
        if (str(f['runner_sha256'])!=sha(runner) or str(f['input_sha256'])!=IMAGE_HASH
                or float(f['fx_px'])!=FX or f['depth_m'].shape!=(480,48,160)):
            raise ValueError('check runner, input and full frame count')
        np.testing.assert_array_equal(f['rows'],[(c,t+4,t) for c in range(6) for t in range(16,96)])
        xy = data['xy']
        z = f['depth_m'][:,xy[:,1],xy[:,0]]
        stats,est = compare(z,data,camera['intrinsics'],prior['seq_vz_gt'])
        stats.update(model=str(f['model']),state_sha256=str(f['state_sha256']),
                     median_seconds=float(np.median(f['seconds'])),peak_bytes=int(f['peak_bytes']))
    files = [result,runner,Path(__file__),src,seq/'run.json',parent/'predictions.npz',
             ROOT/'tools/audit_airsim_planar_v01.py',ROOT/'tools/prototypes/planar_motion_v01.py',
             ROOT/'tools/prototypes/yaw_spatial_consistency_v01.py',ROOT/'tools/prototypes/yaw_axis_reliability_v01.py']
    inputs = {x.relative_to(ROOT).as_posix():sha(x) for x in files}
    out = base/(stamp()+'__airsim_metric_depth_160x48_f000480__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',stats)
    np.savez_compressed(out/'predictions.npz',depth_m=z,**est)
    register(out,'validation',[parent.name,seq.name],inputs,'python tools/score_airsim_metric_depth_v01.py '+result.relative_to(ROOT).as_posix())
    print(out)


if __name__=='__main__':
    main()
