"""Paired attribution of false yaw. Oracle substitutions are scoring diagnostics only."""
from check_yaw_soft_depth_v01 import (ROOT, PARENT, DT, SAMPLE_XY, np, solve, local_measurement,
    RateConstraints, quality_weights, depth_blocks, world_points, load, dump, digest, verify_freeze,
    append_registry, datetime, timezone, timedelta, shutil, Path)
from neural_yaw_local_field_check_v01 import POSITIONS, FX
from run_neural_relative_yaw_spatial_v01 import longest_run

PREV = PARENT.parent/'20261217_214211__yaw_soft_depth_160x48_f001152__numpy_cpu__r01'
RULES = ('low_quality', 'vertical_deviation', 'change')


def ideal(s, p):
    t = p-4
    w = world_points(s['layout'], s['angles_deg'][t], s['tx']*t*DT, POSITIONS)
    def project(i):
        a = np.deg2rad(s['angles_deg'][i])
        x = w[:, 0]-s['tx']*i*DT
        z = w[:, 2]
        return FX*np.column_stack((np.cos(a)*x-np.sin(a)*z, w[:, 1]))/(np.sin(a)*x+np.cos(a)*z)[:, None]
    return (project(t+1)-project(t-1))/2


def alerts(previous, earlier, weights):
    # All arguments are available by p-1. No target, depth or current response.
    scores = (-weights, abs(previous[:, 1]-np.median(previous[:, 1])),
              np.linalg.norm(previous-earlier, axis=1))
    return {k:np.argsort(-v, kind='stable')[:4] for k,v in zip(RULES,scores)}


def describe(rows, key):
    errors = np.array([abs(r[key]-r['gt']) for r in rows])
    false = [abs(r['gt'])<1e-5 and abs(r[key])>=.3 for r in rows]
    return dict(n=len(rows), false=sum(false), mae=float(errors.mean()), p95=float(np.percentile(errors,95)),
                longest=max(longest_run(false[i:i+72]) for i in range(0,len(rows),72)))


def attribution(rows):
    base = np.array([abs(r['base']) for r in rows])
    delta = base[:,None]-np.abs([r['single'] for r in rows])
    bad = base>=.3
    n = int(bad.sum())
    rescue = ((delta>base[:,None]-.3)&bad[:,None])
    harm = ((np.abs([r['single'] for r in rows])>=.3)&~bad[:,None])
    result = dict(endpoints=len(rows),false=n)
    if not n:
        return result
    pos = [dict(index=j,xy=xy,mean_drop_on_false=float(delta[bad,j].mean()),rescued=int(rescue[:,j].sum()),
                new_false=int(harm[:,j].sum())) for j,xy in enumerate(POSITIONS.tolist())]
    result['positions'] = sorted(pos,key=lambda a:-a['mean_drop_on_false'])
    result['predictors'] = {}
    for k in RULES:
        indices = np.array([r['alerts'][k] for r in rows])
        take = lambda x: np.take_along_axis(x,indices,axis=1)
        errors = np.array([r['local_error'] for r in rows])
        result['predictors'][k] = dict(
            mean_local_error_selected=float(take(errors).mean()),mean_local_error_all=float(errors.mean()),
            mean_single_drop_selected=float(take(delta)[bad].mean()),mean_single_drop_random=float(delta[bad].mean()),
            hit_best_helpful=int(((indices==delta.argmax(1)[:,None]).any(1)&bad&(delta.max(1)>0)).sum()),
            eligible_best=int((bad&(delta.max(1)>0)).sum()),
            hit_any_rescue=int(take(rescue).any(1).sum()),rescuable=int(rescue.any(1).sum()))
    return result


def main():
    from math import comb
    freeze = load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    inputs = {}
    def checked(root, rel):
        path = root/rel
        h = digest(path)
        if load(root/'checksums.json')[rel]!=h:
            raise RuntimeError(rel)
        inputs[path.relative_to(ROOT).as_posix()]=h
        return path
    specs = load(checked(PARENT,'scene_manifest_before_generation.json'))
    old = {(r['seq'],r['frame']):r for r in load(checked(PREV,'predictions.json'))}
    rid = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')+'__yaw_false_attribution_160x48_f001152__numpy_cpu__r01'
    out = PREV.parent/rid
    out.mkdir(exist_ok=False)
    print(out,flush=True)
    shutil.copyfile(__file__,out/'replay.py')
    deps = [Path(__file__),ROOT/'tools/check_yaw_soft_depth_v01.py',ROOT/'tools/validate_neural_yaw_analytic_unseen_v01.py',
            ROOT/'tools/prototypes/neural_yaw_soft_depth_v01.py',ROOT/'tools/prototypes/neural_yaw_analytic_repair_v01.py',
            ROOT/'tools/prototypes/neural_yaw_reliability_filter_audit_v01.py']
    plan = dict(method='adaptive soft depth, frozen weights and inverse depth for oracle substitutions',
        scope='16 previously seen no-blackout sequences, 24..95, no tuning. Single-position and component substitutions on pure translation and zero-rate mixed intervals.',
        alerts='p-1 quality, absolute vertical deviation from spatial median, p-1 vs p-2 change. Top four, halve their weights, compare with seeded random four. No rejection.',
        chance='best positive single correction hit probability 4/32. Exact any-rescue chance without replacement.',
        seed=731, numpy=np.__version__, sources={p.relative_to(ROOT).as_posix():digest(p) for p in deps},
        command='python tools/audit_yaw_false_positions_v01.py')
    dump(out/'plan.json',plan)
    rng = np.random.default_rng(plan['seed'])
    solver = RateConstraints()
    rows = []
    for s in specs:
        if s['loss_frames']:
            continue
        name = s['name']
        path = checked(PARENT,'sequences/'+name+'/local_v1_rates.npz')
        with np.load(path,allow_pickle=False) as f:
            np.testing.assert_array_equal(f['positions'],np.array(SAMPLE_XY).reshape(32,9,2))
            np.testing.assert_array_equal(f['source_frames'],np.arange(20,96))
            patches = f['rates']
        history = []
        for p,patch in enumerate(patches,20):
            flow,mask,q,_,_ = local_measurement(patch,solver)
            weights = mask*quality_weights(q)
            if p>=24:
                flags = alerts(history[-1][0],history[-2][0],history[-1][1])
                flags['random'] = rng.choice(32,4,replace=False)
                inv = depth_blocks(s,p)
                def read(field,w=weights):
                    return solve(field,w,inv,True)
                base = read(flow)
                prior = old[name,p]
                assert abs(base-prior['adaptive'])<1e-9
                r = dict(seq=name,frame=p,gt=prior['gt'],motion=s['motion'],base=base,
                         alerts={k:v.tolist() for k,v in flags.items()})
                for k,idx in flags.items():
                    w = weights.copy()
                    w[idx] *= .5
                    r[k] = read(flow,w)
                if s['motion'] in ('translation','mixed') and abs(r['gt'])<1e-5:
                    truth = ideal(s,p)
                    r.update(horizontal=read(np.column_stack((truth[:,0],flow[:,1]))),
                             vertical=read(np.column_stack((flow[:,0],truth[:,1]))),both=read(truth),
                             local_error=np.linalg.norm(flow-truth,axis=1).tolist(),single=[])
                    for i in range(32):
                        fixed = flow.copy()
                        fixed[i] = truth[i]
                        r['single'].append(read(fixed))
                rows.append(r)
            history.append((flow,weights))
        print(name,flush=True)
    assert len(rows)==1152
    dump(out/'endpoints.json',rows)
    report = {}
    for k in sorted({r['seq'] for r in rows}|{'translation','mixed','yaw','static'}):
        rr = [r for r in rows if k in (r['motion'],r['seq'])]
        report[k] = {m:describe(rr,m) for m in ('base',*RULES,'random')}
    dump(out/'downweight.json',report)
    groups = {}
    for m in ('translation','mixed'):
        rr = [r for r in rows if r['motion']==m and 'single' in r]
        groups[m] = rr
        for k in {r['seq'] for r in rr}:
            seq = [r for r in rr if r['seq']==k]
            groups[k] = seq
            run = []
            for r in seq+[None]:
                if run and (r is None or r['frame']!=run[-1]['frame']+1 or abs(r['base'])<.3):
                    if len(run)>=2:
                        groups[k+'_'+str(run[0]['frame'])+'_'+str(run[-1]['frame'])] = run
                    run = []
                if r is not None and abs(r['base'])>=.3:
                    run.append(r)
    results = {}
    for k,rr in groups.items():
        a = attribution(rr)
        a['random_expected_rescue_hits']=sum(1-comb(32-sum(abs(x)<.3 for x in r['single']),4)/comb(32,4)
                                               for r in rr if abs(r['base'])>=.3)
        for key in ('base','horizontal','vertical','both'):
            errors = [abs(r[key]) for r in rr]
            a[key] = dict(false=sum(e>=.3 for e in errors),mae=float(np.mean(errors)),
                rescued=sum(abs(r['base'])>=.3 and abs(r[key])<.3 for r in rr),
                introduced=sum(abs(r['base'])<.3 and abs(r[key])>=.3 for r in rr))
        results[k] = a
    dump(out/'diagnostics.json',results)
    verify_freeze(freeze)
    assert all(digest(ROOT/p)==h for p,h in {**inputs,**plan['sources']}.items())
    parents=[PREV.name,PARENT.name]
    ids=load(PARENT/'artifact.json')['stimulus_ids']
    note='Offline component and location attribution, causal top-four diagnostics on prior responses, no deployment.'
    dump(out/'artifact.json',dict(schema='mstd-artifact-v1',id=rid,kind='validation',status='completed',parent_run_ids=parents,
         stimulus_ids=ids,input_paths=list(inputs),input_sha256=inputs,notes=note,frozen_files_verified=len(freeze)))
    dump(out/'checksums.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    append_registry(ROOT/'experiments/registry.csv',dict(id=rid,kind='validation',path=out.relative_to(ROOT).as_posix(),
        legacy_path='',status='completed',parent_run_ids=';'.join(parents),stimulus_ids=';'.join(ids),notes=note))


if __name__=='__main__':
    main()
