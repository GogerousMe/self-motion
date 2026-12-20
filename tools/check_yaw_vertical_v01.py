"""Paired offline V1 channel ablation and spatial consistency audit."""
from audit_yaw_false_positions_v01 import (ROOT,PARENT,PREV,DT,SAMPLE_XY,np,solve,local_measurement,
    RateConstraints,quality_weights,depth_blocks,load,dump,digest,verify_freeze,append_registry,
    datetime,timezone,timedelta,shutil,Path,ideal,describe)
from mstd.v1 import MotionEnergyV1, ORIENTATIONS
from yaw_vertical_v01 import assess


def reduced(drop):
    # Zero both observation and corresponding operator rows, including exact fallback.
    solver = RateConstraints()
    probe = solver.probe
    a = probe.matrix.copy()
    a[drop] = 0
    probe.matrix, probe.inverse = a, np.linalg.pinv(a)
    r = a.copy()
    ids = []
    for _ in range(10):
        j = np.argmax((r*r).sum(1))
        ids.append(j)
        unit = r[j]/np.linalg.norm(r[j])
        r -= np.outer(r@unit,unit)
    probe.rows = np.array(ids)
    probe.sub_inverse = np.linalg.inv(a[ids])
    probe.project = a@probe.sub_inverse
    return solver


def scales(path,out,reference,solver):
    model = MotionEnergyV1(160,48,DT)
    images = np.fromfile(path,dtype='u1',offset=25).reshape(96,48,160)
    x,y = np.array(SAMPLE_XY).T
    blocks = []
    for p,image in enumerate(images):
        raw = model.step(image,p*DT)
        if p>=20:
            blocks.append(raw[:,:,y,x].transpose(0,2,1).reshape(3,32,9,28))
    rates = np.stack(blocks)
    np.testing.assert_array_equal(rates[:,0],reference)
    frames = np.arange(20,96)
    np.savez_compressed(out/'scales.npz',rates=rates,positions=np.array(SAMPLE_XY).reshape(32,9,2),
                        source_frames=frames,timestamps_s=frames*DT)
    with np.load(out/'scales.npz') as f:
        np.testing.assert_array_equal(f['rates'],rates)
    norm = rates/np.maximum(rates.sum(-1,keepdims=True),1e-30)
    dump(out/'recording_metadata.json',dict(input=path.name,sha256=digest(path),units='Hz',
        layout='frame_scale_location_patch_filter',provenance=model.provenance(),
        max_share_difference=float(abs(norm-norm[:,:1]).max())))
    return np.array([[local_measurement(a,solver)[0][:,1] for a in row] for row in rates[4:]])


def main():
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    inputs = {}
    def check(path,h):
        key = path.relative_to(ROOT).as_posix()
        assert digest(path)==h
        inputs[key]=h
        return path
    checks = load(PARENT/'checksums.json')
    def parent(rel):
        return check(PARENT/rel,checks[rel])
    specs = [s for s in load(parent('scene_manifest_before_generation.json')) if not s['loss_frames']]
    old = {(r['seq'],r['frame']):r for r in load(check(PREV/'predictions.json',load(PREV/'checksums.json')['predictions.json']))}
    meta = load(PARENT/'artifact.json')
    focus = 'difference_noise_stripes4_10_translation'
    dat = meta['input_paths'][0]+'/'+focus+'.dat'
    path = check(ROOT/dat,meta['input_sha256'][dat])
    rid = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'__yaw_vertical_160x48_f001536__py_rate_cpu__r01'
    out = PREV.parent/rid
    out.mkdir(exist_ok=False)
    print(out,flush=True)
    drops = {k:np.argsort(-np.abs(a))[:7].tolist() for k,a in zip('xyt',ORIENTATIONS)}
    deps = [Path(__file__),ROOT/'tools/prototypes/yaw_vertical_v01.py', ROOT/'tools/audit_yaw_false_positions_v01.py',
            ROOT/'tools/check_yaw_soft_depth_v01.py',ROOT/'tools/validate_neural_yaw_analytic_unseen_v01.py',
            ROOT/'tools/prototypes/neural_yaw_soft_depth_v01.py',ROOT/'tools/prototypes/neural_yaw_analytic_repair_v01.py',
            ROOT/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py']
    sources = {p.relative_to(ROOT).as_posix():digest(p) for p in deps}
    for p in deps[:2]:
        shutil.copyfile(p,out/p.name)
    dump(out/'plan.json',dict(command='python tools/check_yaw_vertical_v01.py',numpy=np.__version__,sources=sources,
        scale_replay=focus,scope='16 prior no-loss sequences 96 frames each, evaluate 24..95 at lag 4, 104ms',
        channels='drop 7 largest absolute steering components, every eighth endpoint',drop_indices=drops,
        rule='same-frame LOO vertical IRLS, delta .02 px/frame, influence scale .1 deg/s, floor .2, no rejection',
        controls='spatial only, combined, combined without depth. Adaptive solver uses synthetic reference depth.'))
    solver = RateConstraints()
    subsets = {k:reduced(d) for k,d in drops.items()}
    rows,points,channels = [],[],[]
    for s in specs:
        name = s['name']
        with np.load(parent('sequences/'+name+'/local_v1_rates.npz')) as f:
            np.testing.assert_array_equal(f['positions'],np.array(SAMPLE_XY).reshape(32,9,2))
            np.testing.assert_array_equal(f['source_frames'],np.arange(20,96))
            patches = f['rates']
        if name==focus:
            sv = scales(path,out,patches,solver)
        for p,patch in enumerate(patches[4:],24):
            flow,mask,q,_,_ = local_measurement(patch,solver)
            w = mask*quality_weights(q)
            v = flow[:,1]
            pred,impact,factor = assess(v,w)
            inv = depth_blocks(s,p)
            prior = old[name,p]
            base = solve(flow,w,inv,True)
            assert abs(base-prior['adaptive'])<1e-9
            spatial = np.maximum(.2,1/(1+(abs(v-pred)/.02)**2))
            rows.append(dict(seq=name,frame=p,motion=s['motion'],gt=prior['gt'],base=base,
                spatial=solve(flow,w*spatial,inv,True),combined=solve(flow,w*factor,inv,True),
                off=prior['off'],no_depth=solve(flow,w*factor)))
            truth = ideal(s,p)[:,1]
            points.append(np.stack([truth,v,pred,w,impact,factor,q['ratio'],q['residual'],inv.min(1)/inv.max(1)]))
            if p%8==0:
                group = [truth,v]
                for k,d in drops.items():
                    a = patch.copy()
                    a[...,d] = 0
                    group.append(local_measurement(a,subsets[k])[0][:,1])
                channels.append(np.stack(group))
        print(name,flush=True)
    assert len(rows)==1152
    dump(out/'endpoints.json',rows)
    np.savez_compressed(out/'local.npz',points=points,channels=channels,scale_v=sv,
        fields=['truth','v','pred','quality','impact','factor','ratio','residual','depth_ratio'],
        channel_fields=['truth','full','drop_x','drop_y','drop_t'],xy=np.array(SAMPLE_XY).reshape(32,9,2)[:,4])
    summary = {}
    for key in sorted({r[k] for r in rows for k in ('motion','seq')}):
        rr = [r for r in rows if key in (r['motion'],r['seq'])]
        y = np.array([r['gt'] for r in rr])
        summary[key] = {k:dict(**describe(rr,k),gain=float(y@[r[k] for r in rr]/(y@y)) if y@y>1e-9 else None)
                        for k in ('base','spatial','combined','off','no_depth')}
    dump(out/'summary.json',summary)
    verify_freeze(freeze)
    assert all(digest(ROOT/p)==h for p,h in {**inputs,**sources}.items())
    parents=[PREV.name,PARENT.name]
    ids=meta['stimulus_ids']
    note='Offline V1 direction ablation, scale check and vertical spatial weighting. Reference depth controls only.'
    dump(out/'artifact.json',dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=parents,
         stimulus_ids=ids,input_paths=list(inputs),input_sha256=inputs,notes=note,frozen_files_verified=len(freeze)))
    dump(out/'checksums.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),
        legacy_path='',status='completed',parent_run_ids=';'.join(parents),stimulus_ids=';'.join(ids),notes=note))


if __name__=='__main__':
    main()
