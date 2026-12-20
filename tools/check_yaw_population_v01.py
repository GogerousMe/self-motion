"""Two-head spatial readout on complete held-out texture families."""
from audit_yaw_false_positions_v01 import (ROOT,PARENT,PREV,DT,SAMPLE_XY,np,solve,local_measurement,
    RateConstraints,quality_weights,depth_blocks,load,dump,digest,verify_freeze,append_registry,
    datetime,timezone,timedelta,shutil,Path,ideal,describe)
from yaw_spatial_population_v01 import encode,fit,predict
from run_neural_relative_yaw_spatial_v01 import longest_run
TRANS = PREV.parent/'20261218_131846__yaw_transition_160x48_f001152__py_rate_cpu__r01'
METHODS = ('mean','shuffled','spatial','horizontal','vertical')


def main():
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    inputs = {}
    def check(path,h):
        key = path.relative_to(ROOT).as_posix()
        assert digest(path)==h
        inputs[key]=h
        return path
    roots = (PARENT,TRANS,PREV)
    checks = {r:load(r/'checksums.json') for r in roots}
    def checked(r,key):
        return check(r/key,checks[r][key])
    metas = [load(checked(r,'artifact.json')) for r in roots[:2]]
    old = {(r['seq'],r['frame']):r for r in load(checked(PREV,'predictions.json'))}
    scenes = [[s for s in load(checked(r,'scene_manifest_before_generation.json')) if not s['loss_frames']] for r in roots[:2]]
    rid = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'__yaw_population_160x48_f001728__numpy_cpu__r01'
    out = PREV.parent/rid
    out.mkdir(exist_ok=False)
    print(out,flush=True)
    deps = [Path(__file__),ROOT/'tools/prototypes/yaw_spatial_population_v01.py', ROOT/'tools/audit_yaw_false_positions_v01.py',
            ROOT/'tools/check_yaw_soft_depth_v01.py',ROOT/'tools/validate_neural_yaw_analytic_unseen_v01.py',
            ROOT/'tools/prototypes/neural_yaw_soft_depth_v01.py',ROOT/'tools/prototypes/neural_yaw_analytic_repair_v01.py',
            ROOT/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py']
    sources = {p.relative_to(ROOT).as_posix():digest(p) for p in deps}
    for p in deps[:2]:
        shutil.copyfile(p,out/p.name)
    families = ('crossed_grid','difference_noise')
    split = {f:dict(train=[s['name'] for s in scenes[0] if s['family']!=f],
                    test=[s['name'] for group in scenes for s in group if s['family']==f]) for f in families}
    dump(out/'plan.json',dict(command='python tools/check_yaw_population_v01.py',numpy=np.__version__,sources=sources,
        split=split,seed=731,methods=METHODS,primary='spatial',scope='paired exploratory comparison. Previous scenes and separate transition controls, 24..end lag 4 dt104ms',
        readout='fixed tanh pools and ridge .05, no time or depth. Translation score target sign of tx, cutoff .5. Yaw deg/s.',
        controls='mean pools; independent per frame permutation preserving weights; spatial horizontal-only and vertical-only; old no-depth solver',
        scoring='no rejection. zero false >=.3 deg/s, moving yaw MAE, sign, gain, sequence drift. No tuning or promotion.'))
    solver = RateConstraints()
    rng = np.random.default_rng(731)
    rows,fields,weights = [],[],[]
    vectors = {k:[] for k in METHODS}
    for root,group in zip(roots,scenes):
        for s in group:
            name = s['name']
            with np.load(checked(root,'sequences/'+name+'/local_v1_rates.npz')) as f:
                np.testing.assert_array_equal(f['positions'],np.array(SAMPLE_XY).reshape(32,9,2))
                np.testing.assert_array_equal(f['source_frames'],np.arange(20,len(s['angles_deg'])))
                patches = f['rates'][4:]
            for p,patch in enumerate(patches,24):
                flow,mask,q,_,_ = local_measurement(patch,solver)
                w = mask*quality_weights(q)
                perm = rng.permutation(32)
                vectors['mean'].append(encode(flow,w,False))
                vectors['shuffled'].append(encode(flow[perm],w[perm]))
                vectors['spatial'].append(encode(flow,w))
                vectors['horizontal'].append(encode(flow*[1,0],w))
                vectors['vertical'].append(encode(flow*[0,1],w))
                fields.append(flow)
                weights.append(w)
                gt = (s['angles_deg'][p-3]-s['angles_deg'][p-5])/(2*DT)
                base = solve(flow,w)
                if root==PARENT:
                    assert abs(base-old[name,p]['off'])<1e-8
                rows.append(dict(seq=name,frame=p,family=s['family'],transfer=root==TRANS,
                    mode=s.get('motion',s.get('mode')),gt=gt,tx=float(np.sign(s['tx'])),base=base))
            print(name,flush=True)
    assert len(rows)==1728
    np.savez_compressed(out/'fields.npz',flow=fields,quality=weights,positions=np.array(SAMPLE_XY).reshape(32,9,2)[:,4],**vectors)
    for family in families:
        train = np.array([r['seq'] in split[family]['train'] for r in rows])
        test = np.flatnonzero([r['seq'] in split[family]['test'] for r in rows])
        assert train.sum()==576 and len(test)==864 and not train[test].any()
        y = np.array([[r['gt'],r['tx']] for r in rows])[train]
        models = {}
        for key in METHODS:
            x = np.array(vectors[key])
            models[key] = fit(x[train],y)
            for i,(yaw,tx) in zip(test,predict(x[test],models[key])):
                rows[i][key] = float(yaw)
                rows[i][key+'_tx'] = float(tx)
        np.savez(out/('heldout_'+family+'.npz'),**models)
    dump(out/'endpoints.json',rows)
    summary = {}
    for name in sorted({r[k] for r in rows for k in ('seq','mode')}):
        rr = [r for r in rows if name in (r['mode'],r['seq'])]
        y = np.array([r['gt'] for r in rr])
        t = np.array([r['tx'] for r in rr])
        moving = abs(y)>1e-5
        n = 24 if rr[0]['transfer'] else 72
        summary[name] = {}
        for k in ('base',)+METHODS:
            a = np.array([r[k] for r in rr])
            e = abs(a-y)
            false = (~moving)&(abs(a)>=.3)
            d = dict(n=len(rr),false=int(false.sum()),mae=float(e.mean()),p95=float(np.percentile(e,95)),
                longest=max(longest_run(false[i:i+n].tolist()) for i in range(0,len(rr),n)),
                drift_deg=float(np.mean(abs((a-y).reshape(-1,n).sum(1)*DT))),
                moving_mae=float(e[moving].mean()) if moving.any() else None,
                gain=float(a@y/(y@y)) if moving.any() else None,sign_ok=int((a[moving]*y[moving]>0).sum()))
            if k!='base':
                score = np.array([r[k+'_tx'] for r in rr])
                d['tx_correct'] = int(((np.sign(score)*(abs(score)>=.5))==t).sum())
            summary[name][k]=d
    dump(out/'summary.json',summary)
    verify_freeze(freeze)
    assert all(digest(ROOT/p)==h for p,h in {**inputs,**sources}.items())
    parents=[r.name for r in roots]
    ids=[m['stimulus_ids'][0] for m in metas]
    note='Two-output spatial readout of frozen V1 local fields. Exploratory cross-texture, no depth or history.'
    dump(out/'artifact.json',dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=parents,
         stimulus_ids=ids,input_paths=list(inputs),input_sha256=inputs,notes=note,frozen_files_verified=len(freeze)))
    dump(out/'checksums.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),
        legacy_path='',status='completed',parent_run_ids=';'.join(parents),stimulus_ids=';'.join(ids),notes=note))


if __name__=='__main__':
    main()
