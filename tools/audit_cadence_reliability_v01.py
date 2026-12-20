"""Paired readout controls, no trained parameters."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from airsim_depth_common_v01 import ROOT,Path,load,dump,sha,np,stamp,register,DT

def fit_batch(a,b,q,scale=1):
    initial=scale*np.concatenate([.1*q*q,q],axis=1)
    w=initial
    for _ in range(7):
        at=a.transpose(0,2,1)*w[:,None,:]
        beta=np.linalg.solve(at@a,at@b)
        w=initial*np.minimum(1,.02/np.maximum(abs(b-a@beta)[:,:,0],1e-20))
    return beta[:,0,0]

def order(q,flow,ideal):
    i,j=np.triu_indices(32,1)
    delta=q[:,i]-q[:,j]
    speed=np.linalg.norm(ideal,axis=2)*DT
    bins=np.digitize(speed,[1,2,4,8])
    result={'ties':float((delta==0).mean())}
    for name,err in zip(['u','v','vector'],[abs(flow-ideal)[:,:,0],abs(flow-ideal)[:,:,1],np.linalg.norm(flow-ideal,axis=2)]):
        good=(err[:,j]-err[:,i])*delta
        for suffix,mask in [('',delta!=0),('_same',(delta!=0)&(bins[:,i]==bins[:,j]))]:
            x=good[mask]
            result[name+suffix]=[len(x),float(((x>0)+.5*(x==0)).mean()) if len(x) else None]
    return result

def main():
    p=next((ROOT/'experiments/validation').glob('20261219_233522*'))
    prev=next(p.parent.glob('20261219_233643*'))
    for folder in (p,prev):
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    f=np.load(p/'records.npz')
    meta=load(p/'plan.json')
    k=meta['intrinsics']
    speed=np.array([c['kmh'] for c in meta['cases']])
    t=np.array([c['yaw'] for c in meta['cases']])
    x,y=((f['xy'][:,4]-[k['cx_px'],k['cy_px']])/[k['fx_px'],k['fy_px']]).T
    r=1/f['depth']
    r/=r.mean(1,keepdims=True)
    c=DT*np.pi/180
    a=np.stack([np.concatenate([-k['fx_px']*c*(1+x*x)+0*r,-k['fy_px']*c*x*y+0*r],1),
        np.concatenate([-k['fx_px']*r,r*0],1),np.concatenate([k['fx_px']*x*r,k['fy_px']*y*r],1)],2)
    catalog={};raw={}
    for j,ms in enumerate(meta['intervals_ms']):
        dt=int(ms)/1000
        l=f['local'][:,j]
        y0=f['yaw'][:,j]
        for idx,label in enumerate(['full','half']):
            rng=np.random.default_rng(20261219)
            flow=l[:,:,2+2*idx:4+2*idx]
            b=(flow.transpose(0,2,1)*dt).reshape(-1,64,1)
            q=l[:,:,6+idx]
            other=l[:,:,7-idx]
            ratio=lambda u:(u*u).sum(1,keepdims=True)/u.sum(1,keepdims=True)
            methods={'native':q,'uniform':np.ones_like(q)*ratio(q),'ones':np.ones_like(q),
               'small':q*.5,'large':q*2,'other':other,'matched_other':other*ratio(q)/ratio(other)}
            predict=lambda w:fit_batch(a,b,w)*DT/dt
            pred={n:predict(w)[None] for n,w in methods.items()}
            np.testing.assert_allclose(pred['native'][0],y0[:,2 if idx==0 else 5],atol=1e-7,rtol=0)
            np.testing.assert_allclose(pred['other'][0],np.load(prev/'original_half_weights.npy')[:,j] if idx==0 else y0[:,4],atol=1e-7,rtol=0)
            np.testing.assert_allclose(fit_batch(a,b,q,2)*DT/dt,pred['native'][0],atol=1e-9)
            pred['shuffle']=np.array([predict(np.take_along_axis(q,rng.random(q.shape).argsort(1),1)) for _ in range(100)])
            key=label+'_'+ms
            catalog[key]={}
            for n,v in pred.items():
                assert np.isfinite(v).all()
                raw[key+'_'+n]=v
            for sp in [-1,0,1,5,10,20,30]:
                keep=speed>0 if sp<0 else speed==sp
                zero=keep&(t==0); turning=keep&(t!=0)
                g={'order':order(q[keep],flow[keep],l[keep,:,:2]),'scores':{}}
                for n,v in pred.items():
                    e=v[:,turning]-y0[turning,0]
                    metrics=np.stack([abs(e).mean(1),(abs(v[:,zero])>=.3).sum(1),(v[:,turning]*t[turning]>0).sum(1),
                         np.percentile(abs(e),95,axis=1),e.mean(1),abs(e).max(1)],1)
                    g['scores'][n]=np.median(metrics,axis=0).tolist()
                    if n=='shuffle':g['shuffle_range']=np.percentile(metrics,[5,95],axis=0).tolist()
                catalog[key][str(sp)]=g
    out=p.parent/(stamp()+'__cadence_reliability_160x48_f000648__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',dict(metrics=['mae','false','sign','p95','bias','max'],seed=20261219,results=catalog))
    np.savez_compressed(out/'yaw.npz',**raw)
    paths=[p/'records.npz',p/'plan.json',prev/'original_half_weights.npy',Path(__file__),ROOT/'docs/AIRSIM_WEIGHT_PROTOCOL_V01.md']
    register(out,'validation',[p.name,prev.name],{n.relative_to(ROOT).as_posix():sha(n) for n in paths},'Weight attribution. Speed -1 pools translations. Same-speed bins use 104ms equivalent displacement.')
    print(out)

if __name__=='__main__':main()
