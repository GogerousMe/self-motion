"""Offline diagnostics of the frozen AirSim yaw solver. No inference changes."""
from airsim_depth_common_v01 import ROOT,Path,load,dump,np,stamp,sha,register,DT
from yaw_spatial_consistency_v01 import design,fit,weights
from run_neural_relative_yaw_spatial_v01 import verify_freeze
base=ROOT/'experiments/validation'
p=next(base.glob('20261219_233522*'))
prev=next(base.glob('20261220_154104*'))
def avg(a):return float(np.mean(a))
def count(a):return int(np.count_nonzero(a))
def corr(x,y):
    if np.std(x)*np.std(y)<1e-14:return None
    return float(np.corrcoef(x,y)[0,1])

def audit(key,flow,q,ideal,depth,xy,k,dt,gt,speed,old,records):
    a=design(xy,k,depth,dt)
    zero=(speed>0)&(abs(gt)<.01)
    mix=(speed>0)&~zero
    origin=weights(q,flow*0)
    def run(v,w=origin):return fit(a,v,w,dt)[:,0]
    raw=run(flow)
    ref=run(ideal)
    np.testing.assert_allclose(ref,gt,rtol=0,atol=1e-5)
    pred=old[key+'_pred']
    r=abs(flow-pred)
    corrected=flow+.5*(1-np.maximum(.1,1/(1+r)))*(pred-flow)
    joint=weights(q,np.log1p(r))
    both=run(corrected,joint)
    for label,y in [('base',raw),('joint',run(flow,joint)),('correct',run(corrected)),('both',both)]:
        np.testing.assert_allclose(y,old[key+'_'+label],atol=1e-8,rtol=0)
    def save(n,v):records[key+'_'+n]=v
    save('raw',raw);save('both',both)
    err=flow-ideal
    bad=zero&(abs(raw)>=.3)
    ok=zero&~bad
    groups=dict(false=bad,normal=ok)
    def scores(y):
        e=abs(y-gt)
        return dict(false=count(zero&(abs(y)>=.3)),rescued=count(bad&(abs(y)<.3)),added=count(ok&(abs(y)>=.3)),
            zero=avg(e[zero]),mixed=avg(e[mix]),sign=count(y[mix]*gt[mix]>0))
    def paired(v):
        rows={}
        for s in np.unique(speed[zero]):
            b=bad&(speed==s);g=ok&(speed==s)
            if b.any() and g.any():rows[str(s)]=[avg(v[b]),avg(v[g])]
        return rows
    result={'base':scores(raw),'both':scores(both)}
    means=err.mean(1)
    save('means',means)
    def stats(m):
        e=err[m]
        same=np.maximum((e>0).sum(1),(e<0).sum(1))
        return dict(n=count(m),signed=e.mean((0,1)).tolist(),mae=abs(e).mean((0,1)).tolist(),
          abs_frame_mean=abs(e.mean(1)).mean(0).tolist(),dominant=same.mean(0).tolist(),
          strong=(same>=24).sum(0).tolist(),positive=(e>0).mean((0,1)).tolist())
    result['groups']={n:stats(m) for n,m in groups.items()}
    result['correlation']=[corr(means[zero,i],raw[zero]) for i in (0,1)]
    result['within_speed']=[paired(abs(means[:,i])) for i in (0,1)]
    result['remove_mean']={n:scores(run(flow-means[:,None]*mask)) for n,mask in [('h',[1,0]),('v',[0,1]),('all',[1,1])]}
    point=[];omit=[]
    for j in range(32):
        v=flow.copy();v[:,j]=ideal[:,j]
        point.append(run(v))
        mask=q.copy();mask[:,j]=0
        omit.append(run(flow,weights(mask,flow*0)))
    point=np.stack(point,1);omit=np.stack(omit,1)
    save('single',point);save('omit',omit)
    result['point']={}
    for n,y in [('replace',point),('omit',omit)]:
        flips=(abs(y[bad])<.3).sum(1)
        result['point'][n]=dict(any=count(flips),median=float(np.median(flips)),all_still=count(flips==0),
            fraction_change=avg(abs(y[bad])<.3),added=avg(abs(y[ok])>=.3))
    order=np.argsort(np.argsort(-np.linalg.norm(err,axis=2),axis=1),axis=1)
    for num in [1,4,8,16]:
        result['point'][str(num)]=scores(run(np.where((order<num)[:,:,None],ideal,flow)))
    left=xy[:,0]<k['cx_px'];top=xy[:,1]<k['cy_px']
    center=abs(xy[:,0]-k['cx_px'])<40
    near=np.argsort(np.argsort(depth,axis=1),axis=1)<16
    def zone(mask):
        w=weights(q*mask,flow*0)
        np.testing.assert_allclose(run(ideal,w),ref,atol=1e-5,rtol=0)
        return run(flow,w)
    regions={}
    for n,m in [('left_right',left),('top_bottom',top),('center_edge',center),('near_far',near)]:
        u,v=zone(m),zone(~m)
        save(n,np.stack([u,v],1))
        regions[n]=dict(first=scores(u),second=scores(v),within_speed=paired(abs(u-v)))
        for nm,h in groups.items():
            regions[n][nm]=dict(median_gap=float(np.median(abs(u[h]-v[h]))),opposite=count(u[h]*v[h]<0),
              both_same=count((u[h]*v[h]>0)&(abs(u[h])>=.3)&(abs(v[h])>=.3)),
              follow=count((u[h]*raw[h]>0)&(v[h]*raw[h]>0)&(abs(u[h])>=.3)&(abs(v[h])>=.3)))
    quadrants=np.stack([zone(i&j) for i in (top,~top) for j in (left,~left)],1)
    save('quadrants',quadrants)
    regions['quadrants']=dict(false_each=(abs(quadrants[zero])>=.3).sum(0).tolist(),
        follow_all=count(((quadrants[bad]*raw[bad,None]>0)&(abs(quadrants[bad])>=.3)).all(1)))
    result['regions']=regions
    # True projected translational component in px/s.
    yaw=(a[:,:,0]*gt[:,None]/dt).reshape(-1,2,32).transpose(0,2,1)
    trans=ideal-yaw
    patterns={'uniform_h':np.broadcast_to([1.,0.],flow.shape),'uniform_v':np.broadcast_to([0.,1.],flow.shape),
              'near_far':trans*np.where(near,1.,-1.)[:,:,None],
              'left_right':trans*np.where(left,1.,-1.)[:,None],
              'top_bottom':trans*np.where(top,1.,-1.)[:,None],
              'scale':trans,'yaw_shape':a[:,:,0].reshape(-1,2,32).transpose(0,2,1)}
    weights_to_mps=1/(1/depth).mean(1)/dt
    def beta(f):return fit(a,f,origin,dt)
    truth=beta(ideal)
    def effects(delta):
        b=beta(ideal+delta)-truth
        return np.array([avg(abs(b[zero,0])),avg(abs(b[zero,0])>=.3),avg(abs(b[zero,1]*weights_to_mps[zero])),avg(abs(b[zero,2]*weights_to_mps[zero]))])
    modes={}
    for n,t in patterns.items():
        norm=np.sqrt((t*t).sum(2).mean(1))
        unit=t/np.maximum(norm[:,None,None],1e-12)
        coef=(unit*err).sum(2).mean(1)
        save('coef_'+n,coef)
        residual=flow-coef[:,None,None]*unit
        modes[n]=dict(injected=((effects(unit)+effects(-unit))/2).tolist(),actual_rms=avg(abs(coef[zero])),
            removed=scores(run(residual)),correlation=corr(coef[zero],raw[zero]))
    rng=np.random.default_rng(20261220)
    trials=[]
    for _ in range(50):
        mask=np.argsort(np.argsort(rng.random(depth.shape),axis=1),axis=1)<4
        theta=rng.uniform(0,2*np.pi,depth.shape)
        u=mask[:,:,None]*np.stack([np.cos(theta),np.sin(theta)],2)*np.sqrt(8)
        trials.append((effects(u)+effects(-u))/2)
    modes['sparse']=dict(injected=np.mean(trials,0).tolist())
    result['modes']=modes
    diff=abs(raw-gt)-abs(both-gt)
    save('improvement',diff)
    def split(m):
        return dict(n=count(m),better=count(diff[m]>0),saved=avg(np.maximum(diff[m],0)),lost=avg(np.maximum(-diff[m],0)),
            before=avg(abs(raw[m]-gt[m])),after=avg(abs(both[m]-gt[m])),
            local_before=abs(err[m]).mean((0,1)).tolist(),local_after=abs(corrected[m]-ideal[m]).mean((0,1)).tolist(),
            same_sign=count((raw[m]-gt[m])*(both[m]-gt[m])>0))
    result['split']={str(s):split(mix&(speed==s)) for s in np.unique(speed[mix])}
    result['split']['all']=split(mix)
    # Coherent displacement in the span of the fitted model passes through leave-one-out.
    B=beta(flow)
    fitted=(a@B[:,:,None])[:,:,0].reshape(-1,2,32).transpose(0,2,1)/dt
    adjusted=fitted+.5*(1-np.maximum(.1,1/(1+r)))*(pred-fitted)
    projection=(corrected-flow)
    move=.5*(1-np.maximum(.1,1/(1+r)))*(fitted-flow)
    np.testing.assert_allclose(move+(adjusted-fitted),projection,atol=1e-10)
    stay=run(flow+move,joint)
    result['feedback']=dict(fit_target=scores(stay),pred_target=scores(both),
       predicted_vs_fit=abs(pred[mix]-fitted[mix]).mean((0,1)).tolist(),
       local_vs_fit=abs(flow[mix]-fitted[mix]).mean((0,1)).tolist(),
       raw_to_both=avg(abs(raw[mix]-both[mix])),fit_to_both=avg(abs(stay[mix]-both[mix])))
    return result

def main():
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    for folder in (p,prev):
        assert all(sha(folder/n)==v for n,v in load(folder/'checksums.json').items())
    meta=load(p/'plan.json')
    f=np.load(p/'records.npz')
    speed=np.array([c['kmh'] for c in meta['cases']])
    old=np.load(prev/'estimates.npz')
    results={};records={}
    for j,ms in enumerate(meta['intervals_ms']):
        l=f['local'][:,j]
        for i,name in enumerate(['full','half']):
            key=name+ms
            results[key]=audit(key,l[:,:,2+2*i:4+2*i],l[:,:,6+i],l[:,:,:2],f['depth'],f['xy'][:,4],
                meta['intrinsics'],int(ms)/1000,f['yaw'][:,j,0],speed,old,records)
            print(key,results[key]['both'],flush=True)
    verify_freeze(freeze)
    out=base/(stamp()+'__yaw_bias_160x48_f000648__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',dict(results=results,seed=20261220,injected=['abs_yaw_deg_s','false_fraction','abs_right_m_s','abs_forward_m_s']))
    np.savez_compressed(out/'records.npz',**records)
    paths=[p/'records.npz',p/'plan.json',prev/'estimates.npz',Path(__file__),ROOT/'tools/prototypes/yaw_spatial_consistency_v01.py',ROOT/'tools/prototypes/yaw_axis_reliability_v01.py',ROOT/'docs/AIRSIM_YAW_BIAS_PROTOCOL_V01.md']
    register(out,'validation',[p.name,prev.name],{n.relative_to(ROOT).as_posix():sha(n) for n in paths},'Offline matched attribution, no inference changes. First/second regions as named, quadrants TL TR BL BR.')
    print(out)

if __name__=='__main__':main()
