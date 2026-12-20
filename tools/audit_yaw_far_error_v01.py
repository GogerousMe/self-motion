from audit_yaw_depth_roles_v01 import (np, base, p, seq, src, sha, load, dump,
    DT, Path, ROOT, score, stamp, register, longest_run, verify_freeze)
from yaw_far_error_v01 import design, top4, signals, estimate_yaw

def mean(x):
    return float(np.mean(x)) if x.size else None

def run(key, flow, q, xy, k, d, dt, gt, speed, extra, prev, raw):
    far, risks, replacements = signals(flow,q,xy,k,d,dt,extra)
    a = design(xy,k,d,dt)
    moving = speed>0
    mask = far & moving[:,None]
    zero = moving & (abs(gt)<.01)
    u = flow[:,:,0]
    summary = {}
    def save(name,x):
        assert np.isfinite(x).all()
        raw[key+'_'+name] = x
    def test(name, **kwargs):
        y = estimate_yaw(flow,q,a,dt,**kwargs)
        save('yaw_'+name,y)
        stats = dict(all=score(y,gt,moving),still=score(y,gt,~moving),fast=score(y,gt,speed>=20))
        if key.startswith('sequence'):
            stats['longest'] = longest_run((abs(y[80:160])>=.3).tolist())
        summary[name] = stats
        return y
    y0 = test('base')
    np.testing.assert_allclose(y0,prev[key+'_full_seed'],atol=1e-7,rtol=0)
    for label, data in dict(gt=gt,speed=speed,far=far,u=u).items():
        save('input_'+label,data)
    if extra is not None:
        alt, rates, true, center = extra
        save('truth',true)
        save('alt',alt)
        err = u-true
        e = abs(err)
        worst = top4(e,far)
        mag = abs(u)-abs(true)
        avg = (err*far).sum(1)/16
        group = {}
        for name, delta in [('over',mag),('under',-mag),('right',err),('left',-err)]:
            concentrated = ((delta>0)&far).sum(1)>=12
            group[name] = [int((concentrated&m).sum()) for m in
                           (moving,zero,zero&(abs(y0)>=.3),speed>=20)]
        summary['common'] = group
        summary['offset'] = dict(mean_abs=mean(abs(avg[moving])),
            alarm=mean(abs(avg[zero&(abs(y0)>=.3)])),quiet=mean(abs(avg[zero&(abs(y0)<.3)])),
            corr=float(np.corrcoef(avg[zero],y0[zero])[0,1]))
        test('oracle_center',replacement=u-avg[:,None],far=far)
        close = risks['gap']<=1
        both = (e>1)&(abs(alt-true)>1)&(err*(alt-true)>0)
        summary['local'] = dict(mae=mean(e[mask]),bad=mean(e[mask]>1),close=int((close&mask).sum()),
            close_bad=mean(e[mask&close]>1),close_both=int((mask&close&both).sum()),
            disagree_bad=mean(e[mask&~close]>1),both=int((mask&both).sum()))
    for name, risk in risks.items():
        selected = top4(risk,far)
        save('risk_'+name,risk)
        test(name,reduce=selected)
        if extra is None:
            continue
        high, low = mask&selected,mask&~selected
        bins = np.digitize(abs(true),[1,2,4,8,16,32])
        parts = []
        for i in np.unique(bins[mask]):
            h,l = high&(bins==i),low&(bins==i)
            if h.any() and l.any():
                parts.append([int(h.sum()+l.sum()),mean(e[h]>1),mean(e[l]>1)])
        summary[name]['risk'] = dict(precision=mean(e[high]>1),other=mean(e[low]>1),
            recall=mean(selected[mask&(e>1)]),hit=mean(worst[high]),high=mean(e[high]),low=mean(e[low]),
            matched_n=sum(x[0] for x in parts),
            matched=np.average(np.array(parts)[:,1:],axis=0,weights=np.array(parts)[:,0]).tolist())
    for name, v in replacements.items():
        save('pred_'+name,v)
        label = 'replace_'+name
        test(label,replacement=v,far=far)
        if extra is not None:
            ae = abs(v-true)
            hard = mask&(e>1)
            summary[label]['local'] = dict(mae=mean(ae[mask]),hard=mean(ae[hard]),
                rescued=int((hard&(ae<=1)).sum()),added=int((mask&(e<=1)&(ae>1)).sum()))
    return summary

def main():
    parent = next(base.glob('20261220_163757*'))
    verify_freeze(load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256'])
    for folder in (parent,p,seq):
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    prev = np.load(parent/'predictions.npz')
    raw, report = {}, {}
    f = np.load(p/'records.npz')
    meta = load(p/'plan.json')
    speed = np.array([c['kmh'] for c in meta['cases']])
    center = np.array([c['center_m'] for c in meta['cases']])
    rates = f['rates']
    for j, ms in enumerate(meta['intervals_ms']):
        l = f['local'][:,j]
        for i, scale in enumerate(['full','half']):
            key = scale+ms
            report[key] = run(key,l[:,:,2+2*i:4+2*i],l[:,:,6+i],f['xy'][:,4],meta['intrinsics'],
                f['depth'],int(ms)/1000,f['yaw'][:,j,0],speed,
                (l[:,:,4-2*i],rates[:,j,i],l[:,:,0],center),prev,raw)
    info = load(seq/'run.json')
    assert sha(src)==info['files']['inputs.npz']
    data = np.load(src)
    fields = data['fields']
    for label,z in [('ref',data['ref']),('pi3',fields[:,:,3])]:
        key = 'sequence_'+label
        report[key] = run(key,fields[:,:,:2]/DT,fields[:,:,2],data['xy'],info['intrinsics'],
            z,DT,data['gt'],np.repeat([0,30,0,0,30,30],80),None,prev,raw)
    out = base/(stamp()+'__yaw_far_error_160x48_f001128__numpy_cpu__r01')
    out.mkdir()
    np.savez_compressed(out/'predictions.npz',**raw)
    dump(out/'summary.json',report)
    paths = [parent/'predictions.npz',p/'records.npz',p/'plan.json',seq/'run.json',src,Path(__file__),
        ROOT/'docs/AIRSIM_FAR_ERROR_PROTOCOL_V01.md',ROOT/'tools/audit_axis_reliability_v01.py',
        ROOT/'tools/audit_yaw_depth_roles_v01.py',ROOT/'tools/airsim_depth_common_v01.py']
    paths += [ROOT/'tools/prototypes'/('yaw_'+n+'_v01.py') for n in
              ['far_error','axis_reliability','spatial_consistency']]
    register(out,'validation',[parent.name,p.name,seq.name],{x.relative_to(ROOT).as_posix():sha(x) for x in paths},
        'python tools/audit_yaw_far_error_v01.py. Held-out road blocks. Yaw deg/s, speed px/s.')
    print(out)


if __name__=='__main__':
    main()
