"""Matched one-step controls and far horizontal motion diagnostics."""
from audit_yaw_depth_roles_v01 import *
from yaw_depth_roles_v01 import design,weights,fit
from run_neural_relative_yaw_spatial_v01 import longest_run
parent=next(base.glob('20261220_162353*'))

def main():
    for folder in [parent,p,seq,frames]:
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    archive=np.load(parent/'predictions.npz')
    results={}
    def test(name,flow,q,xy,k,d,dt,gt,sp):
        a=design(xy,k,d,dt)
        b=(flow.transpose(0,2,1)*dt).reshape(-1,64,1)
        w=weights(q,np.zeros_like(flow))
        stats={}
        for start in ['base','near','far']:
            prior=archive[name+'_'+start]
            err=abs(b[:,:,0]-(a@prior[:,:,None])[:,:,0])
            at=a.transpose(0,2,1)*(w*np.minimum(1,.02/np.maximum(err,1e-20)))[:,None,:]
            yaw=np.linalg.solve(at@a,at@b)[:,0,0]
            if start=='far':
                np.testing.assert_allclose(yaw,archive[name+'_far_first'][:,0])
            stats[start]=score(yaw,gt,sp>0)
            if name.startswith('seq'):
                stats[start]['longest']=longest_run((abs(yaw[80:160])>=.3).tolist())
        full=archive[name+'_base'][:,0]
        hybrid=archive[name+'_far_first'][:,0]
        z=(sp>0)&(abs(gt)<.01)
        b0=abs(full[z])>=.3
        b1=abs(hybrid[z])>=.3
        stats['rescued']=int((b0&~b1).sum())
        stats['added']=int((~b0&b1).sum())
        results[name]=stats
        print(name,[(n,round(stats[n]['mae'],3),stats[n]['false'],round(stats[n]['p95'],3)) for n in ['base','near','far']],stats['rescued'],stats['added'])
    f=np.load(p/'records.npz')
    meta=load(p/'plan.json')
    sp=np.array([c['kmh'] for c in meta['cases']])
    l=f['local']
    for j,ms in enumerate(meta['intervals_ms']):
        for i,scale in enumerate(['full','half']):
            test(scale+ms,l[:,j,:,2+2*i:4+2*i],l[:,j,:,6+i],f['xy'][:,4],meta['intrinsics'],f['depth'],int(ms)/1000,f['yaw'][:,j,0],sp)
    run=load(seq/'run.json')
    assert sha(src)==run['files']['inputs.npz']
    a=np.load(src)
    fields=a['fields']
    for label,z in [('ref',a['ref']),('pi3',fields[:,:,3])]:
        test('sequence_'+label,fields[:,:,:2]/DT,fields[:,:,2],a['xy'],run['intrinsics'],z,DT,a['gt'],np.repeat([0,30,0,0,30,30],80))
    j=meta['intervals_ms'].index('104')
    mask=(sp>0)[:,None]&(f['depth'].argsort(1).argsort(1)>=16)
    gt=l[:,j,:,0][mask]
    u=l[:,j,:,4][mask]
    vel=np.abs(gt)
    tex=texture(np.load(frames/'samples.npz')['gray'][:,8],f['xy'][:,4])
    detail={}
    for name,values in tex.items():
        high=values[mask]>=np.median(values[mask])
        # Standardize both groups to identical observed speed-bin frequencies.
        bins=np.digitize(vel,[1,2,4,8,16,32])
        parts=[]
        for k in np.unique(bins):
            m=bins==k
            if (m&high).any() and (m&~high).any():
                parts.append([int(m.sum()),*[float(np.mean(abs(u-gt)[m&g])) for g in (~high,high)]])
        detail[name]=dict(n=sum(x[0] for x in parts),low_high=np.average(np.array(parts)[:,1:],axis=0,weights=np.array(parts)[:,0]).tolist())
    for n,g in [('small',vel*DT<.1),('other',vel*DT>=.1)]:
        detail[n]=dict(n=int(g.sum()),absolute_error_share=float(abs(u-gt)[g].sum()/abs(u-gt).sum()))
    print(detail)
    out=base/(stamp()+'__yaw_depth_controls_160x48_f001128__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',dict(one_update=results,texture=detail))
    paths=[parent/'predictions.npz',p/'records.npz',p/'plan.json',frames/'samples.npz',seq/'run.json',src,Path(__file__),ROOT/'tools/audit_yaw_depth_roles_v01.py',ROOT/'tools/prototypes/yaw_depth_roles_v01.py']
    register(out,'validation',[parent.name],{x.relative_to(ROOT).as_posix():sha(x) for x in paths},'Additional full field update from three initial estimates. Speed-stratified texture analysis.')
    print(out)
if __name__=='__main__':main()
