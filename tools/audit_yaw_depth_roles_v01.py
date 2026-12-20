"""Matched real AirSim image replays. Models frozen; labels scoring only except probe."""
from airsim_depth_common_v01 import ROOT,Path,load,dump,stamp,sha,register,DT,np
from yaw_depth_roles_v01 import evaluate
from yaw_axis_reliability_v01 import features
from run_neural_relative_yaw_spatial_v01 import verify_freeze,longest_run
from audit_axis_reliability_v01 import score
import cv2

base=ROOT/'experiments/validation'
p,frames,baseline,seq=[next(base.glob(i+'*')) for i in ['20261219_233522','20261219_233452','20261220_151202','20261219_141728']]
src=next((ROOT/'exports').glob('airsim_ideal__20261219_141728*/run_v01/inputs.npz'))

def texture(gray,xy):
    crops=np.array([[frame[y-4:y+5,x-4:x+5] for x,y in xy] for frame in gray],float)
    gx=np.mean(np.diff(crops,axis=3)**2,axis=(2,3))
    gy=np.mean(np.diff(crops,axis=2)**2,axis=(2,3))
    return dict(contrast=crops.std((2,3)),xgradient=gx/np.maximum(gx+gy,1e-12))

def diagnostic(true,flow,far,moving,texture,rates,center,dt):
    mask=moving[:,None]&far
    y=true[:,:,0]
    u=flow[:,:,0]
    def stats(v,m):
        if not m.any(): return None
        good=m&(abs(y)>=1)
        e=v[m]-y[m]
        return dict(n=int(m.sum()),mae=float(abs(e).mean()),bias=float(e.mean()),
            abs_ref=float(abs(y[m]).mean()),abs_pred=float(abs(v[m]).mean()),
            direction_n=int(good.sum()),sign=float((v[good]*y[good]>0).mean()) if good.any() else None)
    result=dict(far=stats(u,mask),near=stats(u,moving[:,None]&~far))
    for j in range(4):
        result['bin'+str(j)]=stats(u,mask&(np.digitize(abs(y)*dt,[.1,.5,1])==j))
    for name,value in texture.items():
        cut=np.median(value[mask])
        result[name]=[float(cut),stats(u,mask&(value<cut)),stats(u,mask&(value>=cut))]
    x=features(rates)
    estimate=np.full_like(y,np.nan)
    for block in np.split(np.unique(center),3):
        test=np.isin(center,block)
        train=far&((center<block.min()-6)|(center>block.max()+6))[:,None]
        mu=x[train].mean(0)
        z=(x-mu)/np.maximum(x[train].std(0),1e-8)
        a=z[train]
        b=y[train]
        coeff=np.linalg.solve(a.T@a+len(a)*.01*np.eye(a.shape[1]),a.T@(b-b.mean()))
        estimate[test]=z[test]@coeff+b.mean()
    assert np.isfinite(estimate).all()
    result['ridge']=stats(estimate,mask)
    return result,estimate

def main():
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    for folder in [p,frames,baseline,seq]:
        assert all(sha(folder/k)==v for k,v in load(folder/'checksums.json').items())
    meta=load(p/'plan.json')
    f=np.load(p/'records.npz')
    prev=np.load(baseline/'yaw.npz')
    raw={};summary={}
    def test(key,flow,q,xy,k,d,dt,gt,sp,alt=None,translation=None):
        outputs=evaluate(flow,q,xy,k,d,dt,alt)
        np.testing.assert_allclose(outputs['base'][:,0],prev[key+'_fixed'],atol=1e-7,rtol=0)
        methods={}
        for name,beta in outputs.items():
            assert np.isfinite(beta).all()
            raw[key+'_'+name]=beta
            masks={'all':sp>0,**{str(s):sp==s for s in np.unique(sp)}}
            stats={s:score(beta[:,0],gt,m) for s,m in masks.items()}
            if translation is not None:
                right,forward=(beta[:,1:]/((1/d).mean(1,keepdims=True)*dt)).T
                err=abs(np.stack([right,forward],1)-translation)
                for s,m in masks.items():
                    stats[s]['right_forward_mae']=err[m].mean(0).tolist()
            if key.startswith('seq'):
                stats['longest']=longest_run((abs(beta[80:160,0])>=.3).tolist())
            methods[name]=stats
        summary[key]=dict(methods=methods)
    frame=np.load(frames/'samples.npz')
    center=np.array([c['center_m'] for c in meta['cases']])
    speed=np.array([c['kmh'] for c in meta['cases']])
    xy=f['xy'][:,4]
    d=f['depth']
    rates=f['rates']
    tex=texture(frame['gray'][:,8],xy)
    pos,rot=frame['pos'],frame['rot']
    for j,ms in enumerate(meta['intervals_ms']):
        dt=int(ms)/1000
        lo,mid,hi=meta['windows'][ms][3:6]
        vel=np.einsum('ni,nij->nj',(pos[:,hi]-pos[:,lo])/(2*dt),rot[:,mid])
        np.testing.assert_allclose(vel[:,0],speed/3.6,atol=.002)
        l=f['local'][:,j]
        for i,name in enumerate(['full','half']):
            flow=l[:,:,2+i*2:4+i*2]
            alt=l[:,:,4-i*2:6-i*2]
            key=name+ms
            test(key,flow,l[:,:,6+i],xy,meta['intrinsics'],d,dt,f['yaw'][:,j,0],speed,alt,vel[:,[1,0]])
            summary[key]['local'],raw[key+'_ridge']=diagnostic(l[:,:,:2],flow,d.argsort(1).argsort(1)>=16,
                speed>0,tex,rates[:,j,i],center,dt)
            print(key,flush=True)
    run=load(seq/'run.json')
    assert sha(src)==run['files']['inputs.npz']
    data=np.load(src)
    fields=data['fields']
    for label,z in [('ref',data['ref']),('pi3',fields[:,:,3])]:
        test('sequence_'+label,fields[:,:,:2]/DT,fields[:,:,2],data['xy'],run['intrinsics'],z,DT,data['gt'],
             np.repeat([0,30,0,0,30,30],80))
    verify_freeze(freeze)
    out=base/(stamp()+'__yaw_depth_roles_160x48_f001128__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',summary)
    np.savez_compressed(out/'predictions.npz',**raw)
    paths=[p/'records.npz',p/'plan.json',frames/'samples.npz',baseline/'yaw.npz',seq/'run.json',src,Path(__file__),
       ROOT/'tools/prototypes/yaw_depth_roles_v01.py',ROOT/'tools/prototypes/yaw_spatial_consistency_v01.py',
       ROOT/'tools/prototypes/yaw_axis_reliability_v01.py',ROOT/'tools/audit_axis_reliability_v01.py',ROOT/'docs/AIRSIM_FAR_HORIZONTAL_PROTOCOL_V01.md']
    register(out,'validation',[x.name for x in (p,frames,baseline,seq)],{n.relative_to(ROOT).as_posix():sha(n) for n in paths},
        'Depth roles development replay. Translation MAE m/s. Raw beta columns yaw deg/s, normalized right/forward shift. Ridge px/s.')
    print(out)
if __name__=='__main__':main()
