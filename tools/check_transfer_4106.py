"""Paired sign audit on road180 and depth control on archived road090."""
from transfer_4106 import (ROOT,Path,sha,stamp,dump,register,write,np,groups,ROWS,CASES,CASE_INDEX,
    verify,estimate,POINTS,load,old_depth,NEW,DEPTH)
from score_stage48_v01 import read_return,SCALE
from stage48_v01 import FX

BASE = ROOT/'outputs/comparisons/airsim/20261227_204838_101256__road090_road180__transfer4106__v01'
LK = BASE.parent/'20261227_204857_779658__road180__lk4106__v01'
OTHER = ['20261223_192221_669381__stage48_depthpro_full__v01',
         '20261223_202345_743117__stage48_da3_full__v01','20261223_202615_661115__stage48_pi3_full__v01']

def main():
    hashes = {}
    for p in (BASE,LK):
        verify(p,hashes)
    runner = ROOT/'exports/20261223_185408_691399__stage48__v01/stage48_v01.zip'
    app = ROOT/'exports/20261227_011325_105348__road180__capture4106__v01/metric4106.zip'
    with np.load(DEPTH/'full.npz') as f:
        assert str(f['runner_sha256'])==sha(app)
    assert load(DEPTH/'artifact.json')['input_sha256']['exports/metric4106.zip']==sha(app)
    for p in (runner,app,Path(__file__),ROOT/'tools/score_stage48_v01.py',ROOT/'tools/transfer_4106.py',
              ROOT/'tools/prototypes/planar_motion_v01.py'):
        hashes[p.relative_to(ROOT).as_posix()] = sha(p)
    with np.load(BASE/'traces.npz') as f,np.load(LK/'traces.npz') as b:
        np.testing.assert_array_equal(f['180_frame'],b['frame'])
        g = f['180_omega_gt']
        np.testing.assert_allclose(g,b['omega_gt'],atol=1e-8)
        np.testing.assert_allclose(f['180_vz_gt'],b['vz_gt'],atol=1e-8)
        v,q,t = [f['90_'+key] for key in ('candidate_short_flow','candidate_short_support','vz_gt')]
        yaws = {n:f['180_'+n+'_yaw'] for n in ('energy','full','candidate')}
        yaws['lk'] = b['yaw']
        ref = f['90_candidate_metric']
    audit = []
    for j,(i,frame) in enumerate(ROWS):
        audit.append(dict(sequence=CASES[i],frame=frame,center_ms=26*frame,gt=g[j],
                          **{name:w[j] for name,w in yaws.items()}))
    table,signals = [],dict(frame=ROWS,gt=t)
    k = dict(fx_px=FX/4,fy_px=FX/4,cx_px=79.5,cy_px=23.5)
    for folder in [old_depth]+[ROOT/'exports'/name for name in OTHER]:
        verify(folder,hashes)
        name,z,_ = read_return(folder,sha(runner))
        sol = estimate(v,q,POINTS,k,z,.026,meters_per_unit=1.)
        if not sol['valid'].all():
            raise ValueError(name)
        speed = sol['vz_m_s']
        if name=='metric3d':
            np.testing.assert_allclose(speed,ref,rtol=0,atol=1e-9)
        signals[name] = speed
        for group,m in groups().items():
            err = (speed-t)[m]
            table.append(dict(depth=name,group=group,n=m.sum(),mae=abs(err).mean(),
                              bias=err.mean(),p95=np.percentile(abs(err),95)))
    out = BASE.parent/(stamp()+'__road090_road180__audit4106__v01')
    out.mkdir()
    write(out,'road180_yaw.csv',audit)
    write(out,'road090_speed.csv',table)
    np.savez_compressed(out/'road090.npz',**signals)
    dump(out/'config.json',dict(k=k,cases=CASES,pi3_scale=SCALE,backend='numpy CPU '+np.__version__,seed=None,
         units='yaw deg/s, speed m/s',interval_ms=26,paired='within each road only'))
    register(out,'comparison',[BASE.name,LK.name,old_depth.name,DEPTH.name]+OTHER,hashes,
             'python -B tools/check_transfer_4106.py | paired sign and alternative depth controls')
    print(out)
if __name__=='__main__':
    main()
