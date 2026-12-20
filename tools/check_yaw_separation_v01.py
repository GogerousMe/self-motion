"""Matched translation lock diagnostic on identical pure yaw responses."""
from audit_yaw_false_positions_v01 import (ROOT,PARENT,PREV,DT,SAMPLE_XY,np,solve,local_measurement,
    RateConstraints,quality_weights,depth_blocks,load,dump,digest,verify_freeze,append_registry,
    datetime,timezone,timedelta,shutil,Path,ideal,describe)
from yaw_vertical_v01 import assess
from yaw_separation_v01 import separate
LAST = PREV.parent/'20261218_130209__yaw_axis_160x48_f001152__numpy_cpu__r01'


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
    specs = [s for s in load(parent('scene_manifest_before_generation.json')) if not s['loss_frames'] and s['motion']=='yaw']
    old = {(r['seq'],r['frame']):r for r in load(check(LAST/'endpoints.json',load(LAST/'checksums.json')['endpoints.json']))}
    meta = load(PARENT/'artifact.json')
    rid = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'__yaw_separation_160x48_f000288__numpy_cpu__r01'
    out = PREV.parent/rid
    out.mkdir(exist_ok=False)
    print(out,flush=True)
    deps = [Path(__file__),ROOT/'tools/prototypes/yaw_separation_v01.py',ROOT/'tools/prototypes/yaw_vertical_v01.py', ROOT/'tools/audit_yaw_false_positions_v01.py',
            ROOT/'tools/check_yaw_soft_depth_v01.py',ROOT/'tools/validate_neural_yaw_analytic_unseen_v01.py',
            ROOT/'tools/prototypes/neural_yaw_soft_depth_v01.py',ROOT/'tools/prototypes/neural_yaw_analytic_repair_v01.py',
            ROOT/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py']
    sources = {p.relative_to(ROOT).as_posix():digest(p) for p in deps}
    for p in deps[:2]:
        shutil.copyfile(p,out/p.name)
    dump(out/'plan.json',dict(command='python tools/check_yaw_separation_v01.py',numpy=np.__version__,sources=sources,
        scope='4 pure yaw cached no-loss sequences frames 24..95 lag 4 dt104ms',
        rule='same reference depth and profile search; lock translation amplitude to zero versus fit freely',
        controls='original quality, vertical downweight, and ideal geometry flow with same original weights. No rejection.'))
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
            row = {k:prior[k] for k in ('seq','frame','gt')}
            assert s['tx']==0
            for key,field,factor in [('base',flow,np.ones(32)),('axis',flow,spatial),
                                     ('ideal',ideal(s,p),np.ones(32))]:
                locked = separate(field,w,factor,inv,True)
                free = separate(field,w,factor,inv,False)
                assert locked[1:]==(0.,0.)
                if key!='ideal':
                    assert abs(free[0]-prior['base' if key=='base' else 'axis_base'])<1e-8
                row[key] = dict(locked=locked[0],free=free[0],shift=free[1],magnitude=free[2])
            rows.append(row)
        print(name,flush=True)
    assert len(rows)==288
    dump(out/'endpoints.json',rows)
    summary = {}
    for name in ['all']+[s['name'] for s in specs]:
        rr = [r for r in rows if name in ('all',r['seq'])]
        y = np.array([r['gt'] for r in rr])
        m = abs(y)>=1e-5
        result = {}
        for key in ('base','axis','ideal'):
            a,b,shift,mag = np.array([[r[key][k] for k in ('locked','free','shift','magnitude')] for r in rr]).T
            def metrics(v):
                e = abs(v-y)[m]
                return dict(mae=float(e.mean()),p95=float(np.percentile(e,95)),gain=float(v@y/(y@y)),
                            zero_false=int((abs(v[~m])>=.3).sum()),sign_ok=int((v[m]*y[m]>0).sum()))
            result[key] = dict(n=int(m.sum()),locked=metrics(a),free=metrics(b),
                locked_better=int((abs(a-y)[m]<abs(b-y)[m]).sum()),
                mean_translation=float(mag[m].mean()),p95_translation=float(np.percentile(mag[m],95)),
                translation_along_yaw=int((shift[m]*y[m]<0).sum()))
        summary[name]=result
    dump(out/'summary.json',summary)
    verify_freeze(freeze)
    assert all(digest(ROOT/p)==h for p,h in {**inputs,**sources}.items())
    parents=[LAST.name,PARENT.name]
    ids=meta['stimulus_ids']
    note='Matched zero versus free translation on pure yaw with synthetic reference depth.'
    dump(out/'artifact.json',dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=parents,
         stimulus_ids=ids,input_paths=list(inputs),input_sha256=inputs,notes=note,frozen_files_verified=len(freeze)))
    dump(out/'checksums.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),
        legacy_path='',status='completed',parent_run_ids=';'.join(parents),stimulus_ids=';'.join(ids),notes=note))


if __name__=='__main__':
    main()
