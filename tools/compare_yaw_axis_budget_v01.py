"""Paired development screen. No label inputs to predict."""
from airsim_depth_common_v01 import ROOT,Path,load,dump,sha,stamp,register,np,DT
from yaw_axis_budget_v01 import predict
from run_neural_relative_yaw_spatial_v01 import verify_freeze,longest_run

base=ROOT/'experiments/validation'
p=next(base.glob('20261219_233522*'))
old=next(base.glob('20261219_141728*'))
src=next((ROOT/'exports').glob('airsim_ideal__20261219_141728*/run_v01/inputs.npz'))
methods=dict(original=dict(legacy=True),fixed=dict(),shared=dict(shared=True))
raw={}
scores={}

def evaluate(name,flow,q,xy,k,d,dt,gt,sp,baseline,continuous=False):
    scores[name]={}
    for method,opts in methods.items():
        a=np.array([predict(v,w,xy,k,z,dt,**opts) for v,w,z in zip(flow,q,d)],float)
        if not np.isfinite(a).all(): raise ValueError('missing endpoint')
        if method=='original': np.testing.assert_allclose(a,baseline,atol=1e-7,rtol=0)
        raw[name+'_'+method]=a
        result={}
        for speed in [-1,*sorted(set(sp.tolist()))]:
            mask=sp>0 if speed==-1 else sp==speed
            zero=mask&(abs(gt)<.01)
            turn=mask&~zero
            false=abs(a[zero])>=.3
            e=a[turn]-gt[turn]
            result[str(speed)]=dict(n=int(turn.sum()),zero=int(zero.sum()),false=int(false.sum()),
                longest=longest_run(false.tolist()) if continuous else None,
                mae=float(abs(e).mean()),p95=float(np.percentile(abs(e),95)),bias=float(e.mean()),
                maximum=float(abs(e).max()),sign=int((gt[turn]*a[turn]>0).sum()),
                zero_mae=float(abs(a[zero]-gt[zero]).mean()))
        scores[name][method]=result
        b=result['-1']
        print(name,method,round(b['mae'],3),round(b['p95'],3),b['false'],b['sign'],b['longest'],result['0']['false'],round(result['0']['mae'],3))

def main():
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    for folder in (p,old):
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    m=load(p/'plan.json')
    f=np.load(p/'records.npz')
    speed=np.array([c['kmh'] for c in m['cases']])
    y,l=f['yaw'],f['local']
    for j,ms in enumerate(m['intervals_ms']):
        for i,label in enumerate(['full','half']):
            evaluate(label+ms,l[:,j,:,2+2*i:4+2*i],l[:,j,:,6+i],f['xy'][:,4],m['intrinsics'],f['depth'],
                int(ms)/1000,y[:,j,0],speed,y[:,j,2 if i==0 else 5])
    run=load(old/'run.json')
    assert sha(src)==run['files']['inputs.npz']
    prev=np.load(src)
    field=prev['fields']
    for i,z in enumerate([prev['ref'],field[:,:,3]]):
        evaluate(['sequence_ref','sequence_pi3'][i],field[:,:,:2]/DT,field[:,:,2],prev['xy'],run['intrinsics'],z,DT,
            prev['gt'],np.repeat([0,30,0,0,30,30],80),prev['baseline'][:,i],True)
    verify_freeze(freeze)
    out=base/(stamp()+'__yaw_axis_budget_160x48_f001128__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',scores)
    np.savez_compressed(out/'yaw.npz',**raw)
    files=[p/'records.npz',p/'plan.json',old/'run.json',src,Path(__file__),ROOT/'tools/prototypes/yaw_axis_budget_v01.py']
    register(out,'validation',[p.name,old.name],{n.relative_to(ROOT).as_posix():sha(n) for n in files},
        'Fixed 0.1 initial H/V ratio. -1 pooled moving speed, 0 static and pure rotation. Old 480 windows at full scale only.')
    print(out)

if __name__=='__main__':main()
