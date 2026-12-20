"""Blocked cross-validation of independent directional quality weights."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from airsim_depth_common_v01 import ROOT,Path,load,dump,sha,np,stamp,register,DT

def fit_batch(a,b,initial):

    w=initial
    for _ in range(7):
        at=a.transpose(0,2,1)*w[:,None,:]
        beta=np.linalg.solve(at@a,at@b)
        w=initial*np.minimum(1,.02/np.maximum(abs(b-a@beta)[:,:,0],1e-20))
    return beta[:,0,0]


from yaw_axis_reliability_v01 import features,train,estimate,weights
from run_neural_relative_yaw_spatial_v01 import verify_freeze

def relation(e,p,h):
    u,v=(e>h).transpose(2,0,1)
    which=p[:,:,0]-p[:,:,1]
    result={'counts':[int(mask.sum()) for mask in (~u&~v,u&~v,~u&v,u&v)]}
    hits=[float(((which[m]*direction>0)+.5*(which[m]==0)).mean()) for m,direction in [(u&~v,1),(~u&v,-1)]]
    result.update(recall=hits,balanced=float(np.mean(hits)))
    return result

def order(e,p):
    i,j=np.triu_indices(32,1)
    true=e[:,i]-e[:,j]
    pred=p[:,i]-p[:,j]
    return [float(((x*y>0)+.5*(y==0))[x!=0].mean()) for x,y in zip(true.T,pred.T)]

def score(a,gt,z):
    zero=z&(abs(gt)<.01)
    turn=z&~zero
    err=abs(a[turn]-gt[turn])
    return dict(false=int((abs(a[zero])>=.3).sum()),zero_n=int(zero.sum()),
        zero_mae=float(abs(a[zero]-gt[zero]).mean()),sign=int((a[turn]*gt[turn]>0).sum()),n=len(err),
        mae=float(err.mean()),p95=float(np.percentile(err,95)),max=float(err.max()))

def main():
    p=next((ROOT/'experiments/validation').glob('20261219_233522*'))
    prev=next(p.parent.glob('20261220_151202*'))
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
    frozen=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(frozen)
    centers=np.array([c['center_m'] for c in meta['cases']])
    blocks=np.split(np.unique(centers),3)
    catalog={};raw={}
    rates=f['rates']
    previous=np.load(prev/'yaw.npz')
    for j,ms in enumerate(meta['intervals_ms']):
        dt=int(ms)/1000
        l=f['local'][:,j]
        y0=f['yaw'][:,j]
        for idx,label in enumerate(['full','half']):
            name=label+ms
            flow=l[:,:,2+idx*2:4+idx*2]
            q=l[:,:,6+idx]
            assert (q>0).all()
            errors=abs(flow-l[:,:,:2])
            x0=features(rates[:,j,idx])
            pred=np.full_like(errors,np.nan)
            folds={}
            for n,block in enumerate(blocks):
                test=np.isin(centers,block)
                trainmask=(centers<block.min()-6)|(centers>block.max()+6)
                assert np.min(abs(centers[test,None]-centers[trainmask]))>=12
                model=train(x0[trainmask],errors[trainmask])
                pred[test]=estimate(x0[test],model)
                folds[str(n)]=test
                for k0,val in enumerate(model): raw[f'{name}_model_{n}_{k0}']=val
            assert np.isfinite(pred).all()
            raw[name+'_pred']=pred
            active=speed>0
            e=errors[active];pr=pred[active]
            same=np.repeat(pred.mean(-1,keepdims=True),2,axis=-1)
            g={'relation':{str(h):relation(e,pr,h) for h in (.5,1,2)},
               'order_q':order(e,-np.repeat(q[active,:,None],2,axis=-1)),
               'order_pred':order(e,pr),'order_common':order(e,same[active]),
               'order_swapped':order(e,pr[:,:,::-1]),'scores':{}}
            b=(flow.transpose(0,2,1)*dt).reshape(-1,64,1)
            options=dict(fixed=pred*0,common=same,split=pred,swap=pred[:,:,::-1],
                horizontal=pred*[1,0],vertical=pred*[0,1],oracle=np.log1p(errors))
            for key,value in options.items():
                initial=weights(q,value)
                np.testing.assert_allclose(initial[:,:32].sum(1),.1)
                np.testing.assert_allclose(initial[:,32:].sum(1),1.)
                a0=fit_batch(a,b,initial)*DT/dt
                assert np.isfinite(a0).all()
                if key=='fixed':
                    np.testing.assert_allclose(a0,previous[name+'_fixed'],rtol=0,atol=1e-7)
                raw[name+'_'+key]=a0
                masks={'all':active,**{str(s):speed==s for s in np.unique(speed)},
                       **{'block'+n:m&active for n,m in folds.items()}}
                g['scores'][key]={s:score(a0,y0[:,0],m) for s,m in masks.items()}
            catalog[name]=g
    verify_freeze(frozen)
    out=p.parent/(stamp()+'__cadence_axis_reliability_160x48_f000648__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',dict(blocks=[b.tolist() for b in blocks],results=catalog,
         counts='both small, horizontal only large, vertical only large, both large',order='horizontal,vertical'))
    np.savez_compressed(out/'predictions.npz',**raw)
    paths=[p/'records.npz',p/'plan.json',prev/'yaw.npz',Path(__file__),ROOT/'tools/prototypes/yaw_axis_reliability_v01.py',ROOT/'docs/AIRSIM_AXIS_RELIABILITY_PROTOCOL_V01.md']
    register(out,'validation',[p.name,prev.name],{n.relative_to(ROOT).as_posix():sha(n) for n in paths},
        'Three buffered road blocks. Each response-only estimate predicted out of fold. Oracle diagnostics only.')
    print(out)

if __name__=='__main__':main()
