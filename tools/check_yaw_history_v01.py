"""Cross-texture causal transition probe and paired transfer controls."""
from audit_yaw_false_positions_v01 import (ROOT,PARENT,PREV,DT,SAMPLE_XY,np,solve,local_measurement,
    RateConstraints,quality_weights,depth_blocks,load,dump,digest,verify_freeze,append_registry,
    datetime,timezone,timedelta,shutil,Path,ideal,describe)
from yaw_history_v01 import History, features
TRANS = PREV.parent/'20261218_131846__yaw_transition_160x48_f001152__py_rate_cpu__r01'


def main():
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    inputs = {}
    def check(path,h):
        key = path.relative_to(ROOT).as_posix()
        assert digest(path)==h
        inputs[key]=h
        return path
    roots = (TRANS,PARENT,PREV)
    checks = {root:load(root/'checksums.json') for root in roots}
    def checked(root,rel):
        return check(root/rel,checks[root][rel])
    previous = {(r['seq'],r['frame']):r for r in load(checked(PREV,'predictions.json'))}
    metas = [load(checked(root,'artifact.json')) for root in roots[:2]]
    rid = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'__yaw_history_160x48_f001728__numpy_cpu__r01'
    out = PREV.parent/rid
    out.mkdir(exist_ok=False)
    print(out,flush=True)
    deps = [Path(__file__),ROOT/'tools/prototypes/yaw_history_v01.py',ROOT/'tools/prototypes/yaw_separation_v01.py', ROOT/'tools/audit_yaw_false_positions_v01.py',
            ROOT/'tools/check_yaw_soft_depth_v01.py',ROOT/'tools/validate_neural_yaw_analytic_unseen_v01.py',
            ROOT/'tools/prototypes/neural_yaw_soft_depth_v01.py',ROOT/'tools/prototypes/neural_yaw_analytic_repair_v01.py',
            ROOT/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py']
    sources = {p.relative_to(ROOT).as_posix():digest(p) for p in deps}
    for p in deps[:2]:
        shutil.copyfile(p,out/p.name)
    dump(out/'plan.json',dict(command='python tools/check_yaw_history_v01.py',numpy=np.__version__,sources=sources,
        scope='24 paired sequences, hold out entire texture family. Transfer to 16 prior non-blackout sequences, same holdout.',
        training='mirrored 3 nearest examples; current plus previous 4 V1 fields only. No timing, depth or GT at inference.',
        labels='response history straddles rate change in 8 intervals ending at p. Core event scored separately. Transfer reports change vs steady only.',
        correction='mean training gt minus no-depth solve for matching majority, capped .6 deg/s. No frame rejection.',
        risk='post-event offsets 1..3, compare no-depth yaw to matched constant control; flag difference >=.2 deg/s'))
    solver = RateConstraints()
    rows = []
    vectors = []
    for root in roots[:2]:
        paired = root==TRANS
        for s in load(checked(root,'scene_manifest_before_generation.json')):
            if s['loss_frames']: continue
            name = s['name']
            with np.load(checked(root,'sequences/'+name+'/local_v1_rates.npz')) as f:
                patches = f['rates']
                np.testing.assert_array_equal(f['source_frames'],np.arange(20,len(s['angles_deg'])))
                np.testing.assert_array_equal(f['positions'],np.array(SAMPLE_XY).reshape(32,9,2))
            history = []
            angles = np.array(s['angles_deg'])
            for p,patch in enumerate(patches,20):
                flow,mask,q,_,_ = local_measurement(patch,solver)
                history.append(flow)
                if p<24: continue
                gt = float((angles[p-3]-angles[p-5])/(2*DT))
                base = solve(flow,mask*quality_weights(q))
                if not paired:
                    assert abs(base-previous[name,p]['off'])<1e-8
                changed = np.ptp(np.diff(angles[p-8:p+1]))>1e-7
                mode = s['mode'] if paired else s['motion']
                rows.append(dict(seq=name,frame=p,paired=paired,family=s['family'],mode=mode,gt=gt,base=base,
                                 label=(mode if paired else 'change') if changed else 'steady'))
                vectors.append(features(history[-5:]))
            print(name,flush=True)
    x = np.stack(vectors)
    assert len(rows)==1728
    np.save(out/'features.npy',x)
    for family in ('crossed_grid','difference_noise'):
        train = [i for i,r in enumerate(rows) if r['paired'] and r['family']!=family]
        assert len(train)==288
        probe = History(x[train],[rows[i]['label'] for i in train],
                        [rows[i]['gt']-rows[i]['base'] for i in train])
        for i,r in enumerate(rows):
            if r['family']!=family: continue
            label,delta = probe.predict(x[i])
            r.update(pred=label,corrected=r['base']+delta)
    dump(out/'endpoints.json',rows)
    def metrics(rr):
        result = dict(n=len(rr),alerts=sum(r['pred']!='steady' for r in rr),
                      correct_type=sum(r['pred']==r['label'] for r in rr))
        for k in ('base','corrected'):
            e = np.array([abs(r[k]-r['gt']) for r in rr])
            result[k] = dict(mae=float(e.mean()),p95=float(np.percentile(e,95)),
                false=sum(abs(r['gt'])<1e-5 and abs(r[k])>=.3 for r in rr))
        return result
    summary = {}
    for paired in (True,False):
        group = [r for r in rows if r['paired']==paired]
        prefix = 'paired_' if paired else 'transfer_'
        for field in ('mode','label'):
            for key in sorted({r[field] for r in group}):
                summary[prefix+field+'_'+key] = metrics([r for r in group if r[field]==key])
        summary[prefix+'changes'] = metrics([r for r in group if r['label']!='steady'])
    events = []
    idx = {(r['seq'],r['frame']):r for r in rows if r['paired']}
    for name in sorted({r['seq'] for r in rows if r['paired'] and r['label']!='steady'}):
        group,mode = name.rsplit('_',1)
        ref = group+'_'+dict(start='positive',stop='still',reverse='negative')[mode]
        offsets = [p-32 for p in range(29,36) if idx[name,p]['pred']==mode]
        events.append(dict(seq=name,correct_offsets=offsets))
        for p in range(33,36):
            row = idx[name,p]
            row['residual'] = abs(row['base']-idx[ref,p]['base'])
    risk = [r for r in rows if 'residual' in r]
    summary['post_change'] = {k:metrics([r for r in risk if (r['residual']>=.2)==flag])
                              for k,flag in [('large',True),('small',False)] if any((r['residual']>=.2)==flag for r in risk)}
    dump(out/'risk.json',risk)
    dump(out/'events.json',events)
    dump(out/'summary.json',summary)
    verify_freeze(freeze)
    assert all(digest(ROOT/p)==h for p,h in {**inputs,**sources}.items())
    parents=[root.name for root in roots]
    ids=[m['stimulus_ids'][0] for m in metas]
    note='Causal V1 history diagnostic, texture holdout and transfer, no depth.'
    dump(out/'artifact.json',dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=parents,
         stimulus_ids=ids,input_paths=list(inputs),input_sha256=inputs,notes=note,frozen_files_verified=len(freeze)))
    dump(out/'checksums.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),
        legacy_path='',status='completed',parent_run_ids=';'.join(parents),stimulus_ids=';'.join(ids),notes=note))


if __name__=='__main__':
    main()
