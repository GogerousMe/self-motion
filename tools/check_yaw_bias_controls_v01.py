"""Stratified oracle substitutions and equivariance check for the fixed solver."""
from audit_airsim_yaw_bias_v01 import p,prev,base,load,sha,Path,ROOT,np,stamp,register,avg,count
from yaw_spatial_consistency_v01 import evaluate,design,weights,fit
from airsim_depth_common_v01 import dump
parent=next(base.glob('20261220_160307*'))

def main():
    for folder in (p,parent):
        assert all(sha(folder/k)==h for k,h in load(folder/'checksums.json').items())
    f=np.load(p/'records.npz')
    a0=np.load(parent/'records.npz')
    meta=load(p/'plan.json')
    d=f['depth']
    xy=f['xy'][:,4]
    near=np.argsort(np.argsort(d,axis=1),axis=1)<16
    speed=np.array([c['kmh'] for c in meta['cases']])
    k=meta['intrinsics']
    summary={}
    for j,ms in enumerate(meta['intervals_ms']):
        dt=int(ms)/1000
        a=design(xy,k,d,dt)
        gt=f['yaw'][:,j,0]
        z=(speed>0)&(abs(gt)<.01)
        m=(speed>0)&~z
        l=f['local'][:,j]
        for idx,scale in enumerate(['full','half']):
            name=scale+ms
            flow=l[:,:,2+idx*2:4+idx*2]
            ideal=l[:,:,:2]
            q=l[:,:,6+idx]
            w=weights(q,flow*0)
            results={}
            raw=a0[name+'_raw']
            for label,region in [('near',near),('far',~near),('all',np.ones_like(near))]:
                for axis,axes in [('u',[1,0]),('v',[0,1]),('uv',[1,1])]:
                    v=np.where(region[:,:,None]&np.array(axes,bool),ideal,flow)
                    y=fit(a,v,w,dt)[:,0]
                    results[label+'_'+axis]=dict(false=count(abs(y[z])>=.3),rescued=count((abs(y[z])<.3)&(abs(raw[z])>=.3)),
                        added=count((abs(y[z])>=.3)&(abs(raw[z])<.3)),mixed=avg(abs(y[m]-gt[m])),zero=avg(abs(y[z])))
            if name=='half104':
                delta=a[:,:,0].reshape(-1,2,32).transpose(0,2,1)/dt
                pred,_,out=evaluate(flow,q,xy,k,d,dt)
                shifted,_,out2=evaluate(flow+delta,q,xy,k,d,dt)
                np.testing.assert_allclose(out['both'],a0[name+'_both'],atol=1e-9)
                results['residual_change']=float(abs((shifted-flow-delta)-(pred-flow)).max())
                results['yaw_shift_error']=float(abs(out2['both']-out['both']-1).max())
                assert max(results['residual_change'],results['yaw_shift_error'])<1e-7
            summary[name]=results
            print(name,[(key,v['false'],round(v['mixed'],3)) for key,v in results.items() if type(v)==dict])
    out=base/(stamp()+'__yaw_bias_controls_160x48_f000648__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',summary)
    paths=[p/'records.npz',p/'plan.json',parent/'records.npz',Path(__file__),ROOT/'tools/audit_airsim_yaw_bias_v01.py',ROOT/'tools/prototypes/yaw_spatial_consistency_v01.py']
    register(out,'validation',[parent.name,p.name],{x.relative_to(ROOT).as_posix():sha(x) for x in paths},'Replace near or far errors keeping full support. Test shared yaw-shaped shift with fixed q.')
    print(out)
if __name__=='__main__':main()
