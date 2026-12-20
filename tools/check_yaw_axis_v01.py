"""Compare vertical precision and whole-location weights on cached rates."""
from audit_yaw_false_positions_v01 import (ROOT,PARENT,PREV,DT,SAMPLE_XY,np,solve,local_measurement,
    RateConstraints,quality_weights,depth_blocks,load,dump,digest,verify_freeze,append_registry,
    datetime,timezone,timedelta,shutil,Path,ideal,describe)
from yaw_vertical_v01 import assess
from yaw_axis_precision_v01 import solve_axis
LAST = PREV.parent/'20261217_223027__yaw_vertical_160x48_f001536__py_rate_cpu__r01'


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
    old = {(r['seq'],r['frame']):r for r in load(check(LAST/'endpoints.json',load(LAST/'checksums.json')['endpoints.json']))}
    meta = load(PARENT/'artifact.json')
    rid = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'__yaw_axis_160x48_f001152__numpy_cpu__r01'
    out = PREV.parent/rid
    out.mkdir(exist_ok=False)
    print(out,flush=True)
    deps = [Path(__file__),ROOT/'tools/prototypes/yaw_axis_precision_v01.py',ROOT/'tools/prototypes/yaw_vertical_v01.py', ROOT/'tools/audit_yaw_false_positions_v01.py',
            ROOT/'tools/check_yaw_soft_depth_v01.py',ROOT/'tools/validate_neural_yaw_analytic_unseen_v01.py',
            ROOT/'tools/prototypes/neural_yaw_soft_depth_v01.py',ROOT/'tools/prototypes/neural_yaw_analytic_repair_v01.py',
            ROOT/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py']
    sources = {p.relative_to(ROOT).as_posix():digest(p) for p in deps}
    for p in deps[:2]:
        shutil.copyfile(p,out/p.name)
    dump(out/'plan.json',dict(command='python tools/check_yaw_axis_v01.py',numpy=np.__version__,sources=sources,
        scope='16 cached no-loss sequences frames 24..95 lag 4 dt104ms',
        rule='same spatial multiplier floor .2 delta .02 px/frame, scale vertical equation only by sqrt(multiplier)',
        controls='baseline, whole point, axis. Both reference depth and no depth. No rejection.'))
    solver = RateConstraints()
    rows = []
    for s in specs:
        name = s['name']
        with np.load(parent('sequences/'+name+'/local_v1_rates.npz')) as f:
            np.testing.assert_array_equal(f['positions'],np.array(SAMPLE_XY).reshape(32,9,2))
            np.testing.assert_array_equal(f['source_frames'],np.arange(20,96))
            patches = f['rates']
        for p,patch in enumerate(patches[4:],24):
            flow,mask,q,_,_ = local_measurement(patch,solver)
            w = mask*quality_weights(q)
            v = flow[:,1]
            pred,_,_ = assess(v,w)
            inv = depth_blocks(s,p)
            prior = old[name,p]
            spatial = np.maximum(.2,1/(1+(abs(v-pred)/.02)**2))
            row = {k:prior[k] for k in ('seq','frame','motion','gt','base','spatial','off')}
            for k,d in [('base',inv),('off',None)]:
                assert abs(solve_axis(flow,w,np.ones(32),d,d is not None)-prior[k])<1e-8
                row['axis_'+k] = solve_axis(flow,w,spatial,d,d is not None)
            row['spatial_off'] = solve(flow,w*spatial)
            rows.append(row)
        print(name,flush=True)
    assert len(rows)==1152
    dump(out/'endpoints.json',rows)
    summary = {}
    for key in sorted({r[k] for r in rows for k in ('motion','seq')}):
        rr = [r for r in rows if key in (r['motion'],r['seq'])]
        y = np.array([r['gt'] for r in rr])
        moving = abs(y)>=1e-5
        summary[key] = {}
        for k in ('base','spatial','axis_base','off','spatial_off','axis_off'):
            a = np.array([r[k] for r in rr])
            b = np.array([r['off' if k.endswith('off') else 'base'] for r in rr])
            summary[key][k] = dict(**describe(rr,k),
                introduced=int((~moving&(abs(a)>=.3)&(abs(b)<.3)).sum()),
                moving_mae=float(abs(a-y)[moving].mean()) if moving.any() else None,
                sign_ok=int((a[moving]*y[moving]>0).sum()),
                gain=float(y@a/(y@y)) if moving.any() else None)
    dump(out/'summary.json',summary)
    verify_freeze(freeze)
    assert all(digest(ROOT/p)==h for p,h in {**inputs,**sources}.items())
    parents=[LAST.name,PARENT.name]
    ids=meta['stimulus_ids']
    note='Offline vertical precision versus whole point. Reference depth and no depth.'
    dump(out/'artifact.json',dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=parents,
         stimulus_ids=ids,input_paths=list(inputs),input_sha256=inputs,notes=note,frozen_files_verified=len(freeze)))
    dump(out/'checksums.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),
        legacy_path='',status='completed',parent_run_ids=';'.join(parents),stimulus_ids=';'.join(ids),notes=note))


if __name__=='__main__':
    main()
