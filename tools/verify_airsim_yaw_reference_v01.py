"""Read-only replay of the AirSim development reference from archived local fields."""
from airsim_depth_common_v01 import ROOT, load, sha, np
from yaw_axis_budget_v01 import predict
from run_neural_relative_yaw_spatial_v01 import verify_freeze


def main():
    config = load(ROOT/'configs/prototypes/airsim_yaw_reference_v01.json')
    for name, expected in config['sha256'].items():
        if sha(ROOT/name)!=expected:
            raise ValueError('Reference mismatch '+name)
    verify_freeze(load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'])
    paths = {name:ROOT/path for name,path in config['inputs'].items()}
    expected = np.load(paths['reference'])
    count = 0
    def check(key, flow, q, xy, k, d, dt):
        nonlocal count
        result = [predict(v,w,xy,k,z,dt,**config['predict']) for v,w,z in zip(flow,q,d)]
        if None in result:
            raise ValueError('Unexpected invalid prediction')
        np.testing.assert_allclose(result,expected[key+'_yaw_base'],rtol=0,atol=1e-7)
        count += len(result)
    f = np.load(paths['fields'])
    meta = load(paths['plan'])
    for j,ms in enumerate(meta['intervals_ms']):
        l = f['local'][:,j]
        for i,scale in enumerate(['full','half']):
            check(scale+ms,l[:,:,2+2*i:4+2*i],l[:,:,6+i],f['xy'][:,4],meta['intrinsics'],
                  f['depth'],int(ms)/1000)
    seq = np.load(paths['continuous'])
    fields = seq['fields']
    dt = config['continuous_dt_s']
    for label,z in [('ref',seq['ref']),('pi3',fields[:,:,3])]:
        check('sequence_'+label,fields[:,:,:2]/dt,fields[:,:,2],seq['xy'],
              load(paths['camera'])['intrinsics'],z,dt)
    print('Reference replay OK:',count,'outputs')


if __name__=='__main__':
    main()
