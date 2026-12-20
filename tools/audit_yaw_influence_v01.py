from audit_yaw_far_error_v01 import (np, base, p, seq, src, sha, load, dump,
    DT, Path, ROOT, score, stamp, register, longest_run, verify_freeze, design, estimate_yaw)
from yaw_influence_v01 import trace, single_changes, select
from yaw_axis_reliability_v01 import weights

def main():
    parent = next(base.glob('20261220_171616*'))
    freeze = ROOT/'configs/prototypes/relative_yaw_freeze_v01.json'
    verify_freeze(load(freeze)['files_sha256'])
    for folder in (parent,p,seq):
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    prev = np.load(parent/'predictions.npz')
    raw, report = {}, {}

    def run(key, flow, q, xy, k, d, dt, truth=None):
        def read(label):
            return prev[key+'_'+label]
        def save(label,x):
            assert np.isfinite(x).all()
            raw[key+'_'+label] = x
        gt, speed, far = map(read,['input_gt','input_speed','input_far'])
        np.testing.assert_allclose(flow[:,:,0],read('input_u'))
        np.testing.assert_array_equal(far,d.argsort(1).argsort(1)>=16)
        a = design(xy,k,d,dt)
        w0 = weights(q,flow*0)
        beta,w,coeff = trace(a,flow,w0,dt)
        y = beta[:,0]
        np.testing.assert_allclose(y,read('yaw_base'),atol=1e-7,rtol=0)
        sens, fixed = single_changes(a,flow,w0,dt,truth)
        masks = select(a,flow,q,dt,far,sens)
        stats = report[key] = {}
        moving = speed>0
        zero = moving & (abs(gt)<.01)
        for name, mask in [('base',None),*masks.items()]:
            yaw = y if mask is None else estimate_yaw(flow,q,a,dt,reduce=mask)
            if name=='gap':
                np.testing.assert_allclose(yaw,read('yaw_depth'),atol=1e-7,rtol=0)
            save('yaw_'+name,yaw)
            stats[name] = dict(all=score(yaw,gt,moving),still=score(yaw,gt,~moving),
                               fast=score(yaw,gt,speed>=20))
            if key.startswith('sequence'):
                stats[name]['longest'] = longest_run((abs(yaw[80:160])>=.3).tolist())
            if mask is not None:
                save('mask_'+name,mask)
                old,new = abs(y[zero])>=.3,abs(yaw[zero])>=.3
                stats[name]['removed_added'] = [int((old&~new).sum()),int((new&~old).sum())]
        for name,v in dict(initial=w0,actual=w,coeff=coeff,sensitivity=sens,gt=gt,
                           speed=speed,far=far,xy=xy,beta=beta).items():
            save(name,v)
        if truth is None:
            return
        err = flow-truth
        contributions = coeff*err.transpose(0,2,1).reshape(-1,64)
        residual = y-gt-contributions.sum(1)
        np.testing.assert_allclose(residual,0,atol=1e-6)
        save('contributions',contributions)
        save('error',err)
        save('fixed',fixed)
        delta = abs(y[:,None]-fixed)
        e = abs(err[:,:,0])
        rank = np.argsort(np.where(far,-e,np.inf),axis=1,kind='stable').argsort(1)
        groups = {}
        for j in range(4):
            m = (rank//4==j)&moving[:,None]
            initial, actual = w0[:,:32], w[:,:32]
            share = lambda x:float(((x*m).sum(1)/x.sum(1))[moving].mean())
            groups[str(j)] = dict(error=float(e[m].mean()),initial=share(initial),actual=share(actual),
                kept=float(actual[m].sum()/initial[m].sum()),sensitivity=float(abs(sens[m]).mean()),
                change=float(delta[m].mean()))
        stats['groups'] = groups
        small = far&(e<=1)&moving[:,None]
        stats['small'] = dict(n=int(small.sum()),large_change=int((small&(delta>=.1)).sum()),
            max_change=float(delta[small].max()))
        parts = dict(small=small,big=far&(e>1),near=~far,
                     left=small&(xy[:,0]<k['cx_px']),right=small&(xy[:,0]>=k['cx_px']))
        terms = {name:contributions[:,:32]*m for name,m in parts.items()}
        terms['vertical'] = contributions[:,32:]
        terms['all'] = contributions
        for name, subset in [('alarms',zero&(abs(y)>=.3)),('quiet',zero&(abs(y)<.3))]:
            stats[name] = {}
            for label,term in terms.items():
                net = term[subset].sum(1)
                stats[name][label] = dict(gross=float(abs(term[subset]).sum(1).mean()),
                    net=float(abs(net).mean()),aligned=float((net*np.sign(y[subset])).mean()))
            lr = terms['left'].sum(1)*terms['right'].sum(1)
            stats[name]['same_lr'] = int((lr[subset]>0).sum())
        stats['small_map'] = [dict(x=int(x),y=int(v),n=int(m.sum()),
            sensitivity=float(abs(sens[m,i]).mean()) if m.any() else None,
            change=float(delta[m,i].mean()) if m.any() else None)
            for i,(x,v) in enumerate(xy) for m in [small[:,i]]]

    f = np.load(p/'records.npz')
    meta = load(p/'plan.json')
    for j,ms in enumerate(meta['intervals_ms']):
        l = f['local'][:,j]
        for i,scale in enumerate(['full','half']):
            run(scale+ms,l[:,:,2+2*i:4+2*i],l[:,:,6+i],f['xy'][:,4],meta['intrinsics'],
                f['depth'],int(ms)/1000,l[:,:,:2])
    info = load(seq/'run.json')
    assert sha(src)==info['files']['inputs.npz']
    data = np.load(src)
    fields = data['fields']
    for label,z in [('ref',data['ref']),('pi3',fields[:,:,3])]:
        run('sequence_'+label,fields[:,:,:2]/DT,fields[:,:,2],data['xy'],info['intrinsics'],z,DT)
    out = base/(stamp()+'__yaw_influence_160x48_f001128__numpy_cpu__r01')
    out.mkdir()
    np.savez_compressed(out/'predictions.npz',**raw)
    dump(out/'summary.json',report)
    paths = [parent/'predictions.npz',p/'records.npz',p/'plan.json',seq/'run.json',src,Path(__file__),freeze,
        ROOT/'docs/AIRSIM_YAW_INFLUENCE_PROTOCOL_V01.md',ROOT/'tools/audit_axis_reliability_v01.py',
        ROOT/'tools/audit_yaw_depth_roles_v01.py',ROOT/'tools/airsim_depth_common_v01.py',
        ROOT/'tools/audit_yaw_far_error_v01.py',ROOT/'tools/score_cadence_v1_v01.py']
    paths += [ROOT/'tools/prototypes'/('yaw_'+n+'_v01.py') for n in
              ['influence','far_error','axis_reliability','spatial_consistency']]
    register(out,'validation',[parent.name,p.name,seq.name],{x.relative_to(ROOT).as_posix():sha(x) for x in paths},
        'python tools/audit_yaw_influence_v01.py. Seven rounds, last used weights, horizontal +/-0.5 px/s, yaw deg/s.')
    print(out)

if __name__=='__main__':
    main()
