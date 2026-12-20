"""Paired coarse-depth and perturbation audit on stored V1 fields, no model fitting."""
from check_yaw_scales_v01 import (ROOT,DT,CENTER,project,SAMPLE_XY,load,dump,np,digest,verify_freeze,
    append_registry,datetime,timezone,timedelta,shutil,Path,longest_run)
from yaw_joint_direction_v01 import DESIGN,DELTA

PARENT = ROOT/'experiments/validation/20261218_144632__yaw_scales_160x48_f003456__py_rate_cpu__r01'


def batch(flow,q,rho):
    if not np.isfinite(rho).all() or (rho<=0).any():
        raise ValueError('positive depth multipliers required')
    rho = rho/rho.mean(1,keepdims=True)
    a = np.broadcast_to(DESIGN,(len(flow),64,3)).copy()
    a[:,:,1:] *= np.tile(rho,(1,2))[:,:,None]
    b = flow.transpose(0,2,1).reshape(-1,64)
    initial = np.column_stack((.1*q*q,q))
    w = initial
    for _ in range(7):
        at = (a*w[:,:,None]).transpose(0,2,1)
        x = np.linalg.solve(at@a,at@b[:,:,None])
        e = abs(b-(a@x)[:,:,0])
        w = initial*np.minimum(1.,DELTA/np.maximum(e,1e-20))
    return x[:,0,0]


def metrics(a,y):
    m = abs(y)>1e-5
    false = (abs(a)>=.3)&~m
    err = abs(a[m]-y[m])
    return dict(false=int(false.sum()),longest=max(longest_run(z.tolist()) for z in false.reshape(-1,8)),
        zero_mae=float(abs(a[~m]).mean()),mae=float(err.mean()),p95=float(np.percentile(err,95)),
        sign=int((a[m]*y[m]>0).sum()),gain=float(a@y/(y@y)))


def main():
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    checks = load(PARENT/'checksums.json')
    inputs = {}
    def checked(key):
        p = PARENT/key
        h = digest(p)
        assert checks[key]==h
        inputs[p.relative_to(ROOT).as_posix()] = h
        return load(p)
    specs = {s['name']:s for s in checked('scene_manifest_before_generation.json')}
    rows = [r for r in checked('predictions.json') if not r['old']]
    ids = checked('artifact.json')['stimulus_ids'][:1]
    assert len(rows)==864
    for i in range(0,len(rows),8):
        assert len({r['seq'] for r in rows[i:i+8]})==1 and [r['p'] for r in rows[i:i+8]]==list(range(24,32))
    rid = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'__yaw_tolerance_160x48_f000864__numpy_cpu__r01'
    out = PARENT.parent/rid
    out.mkdir(exist_ok=False)
    print(out,flush=True)
    sources = [Path(__file__),ROOT/'tools/check_yaw_scales_v01.py',ROOT/'tools/check_yaw_direction_v01.py',
               ROOT/'tools/prototypes/yaw_joint_direction_v01.py',ROOT/'tools/prototypes/yaw_population_joint_v02.py']
    hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in sources}
    for p in sources:
        shutil.copyfile(p,out/p.name)
    levels = [2,5,10,15,20,25,30,40,50]
    ratios = [1.25,1.5,1.75,2.,2.5,3.,4.]
    plan = dict(command='python tools/check_yaw_depth_tolerance_v01.py',sources=hashes,numpy=np.__version__,
        scope='108 stored sequences x 8 frames, 4/10m stripes. Source row order retained. No training.',
        levels=levels,ratios=ratios,seed=181222,repeats=20,
        perturb='Depth multiplied by 1 +/- p with equal chance; independently flip near/far labels with probability p. Errors persistent over each eight-frame segment. Flip ratio 2:1.',
        shifts='near/far from horizontal shifts of both signs 1,2,4,8,12,16 px with border clamp. Ratio 2:1.',
        guide='Exploratory half benefit marker on average MAE and false count between common and exact. Not acceptance. Report sign, tail and longest too.')
    dump(out/'plan.json',plan)
    y = np.array([r['gt'] for r in rows])
    f = np.array([r['flow'] for r in rows])
    q = np.array([r['quality'] for r in rows])
    inv = np.array([r['reference_scale'] for r in rows])
    xy = np.array(SAMPLE_XY).reshape(32,9,2)[:,4]
    def labels(dx):
        coords = xy.copy()
        coords[:,0] = np.clip(coords[:,0]+dx,0,159)
        result = []
        for r in rows:
            s = specs[r['seq']]
            k = r['p']-4
            t = (k-CENTER)*DT
            result.append(project(s['layout'],s['angles_deg'][k],s['tx']*t,s['tz']*t,coords)[:,2]==4)
        return np.array(result)
    near = labels(0)
    assert np.array_equal(near,inv>1)
    pred,summary = {},{}
    def test(name,scales,errors=None):
        values = np.stack([batch(f,q,rho) for rho in scales])
        pred[name] = values
        mm = [metrics(a,y) for a in values]
        avg = {k:float(np.mean([m[k] for m in mm])) for k in mm[0]}
        summary[name] = dict(mean=avg,trials=mm,wrong_fraction=errors)
    test('common',[np.ones_like(inv)])
    test('exact',[inv])
    for k,ref in [('common','open'),('exact','exact')]:
        np.testing.assert_allclose(pred[k][0],[r[ref] for r in rows],atol=1e-8,rtol=0)
    for ratio in ratios:
        test('ratio_'+str(ratio),[np.where(near,ratio,1.)])
    rng = np.random.default_rng(plan['seed'])
    shape = (plan['repeats'],len(y)//8,32)
    signs = np.repeat(rng.choice([-1,1],size=shape),8,axis=1)
    chance = np.repeat(rng.random(shape),8,axis=1)
    for l in levels:
        test('depth_'+str(l),inv/(1+signs*l/100))
        flip = chance<l/100
        test('flip_'+str(l),np.where(near^flip,2.,1.),float(flip.mean()))
        print(l,flush=True)
    for dx in (1,2,4,8,12,16):
        shifted = np.stack([labels(-dx),labels(dx)])
        test('shift_'+str(dx),np.where(shifted,2.,1.),float((shifted!=near).mean()))
    np.savez_compressed(out/'outputs.npz',**pred,gt=y,near=near)
    dump(out/'summary.json',summary)
    verify_freeze(freeze)
    assert all(digest(ROOT/p)==h for p,h in {**inputs,**hashes}.items())
    note='Relative depth sensitivity, synthetic controls only. No SLAM predictions.'
    dump(out/'artifact.json',dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',
         parent_run_ids=[PARENT.name],stimulus_ids=ids,input_paths=list(inputs),input_sha256=inputs,notes=note))
    dump(out/'checksums.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),
        legacy_path='',status='completed',parent_run_ids=PARENT.name,stimulus_ids=';'.join(ids),notes=note))


if __name__=='__main__':
    main()
