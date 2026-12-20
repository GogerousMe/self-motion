"""Paired AirSim stage and readout diagnostics, offline only."""
from replay_airsim_vertical_v01 import BASE,REF,GEO,ROOT,checked,sha,np,register,load,dump,Path,stamp
from airsim_depth_common_v01 import fit
from mstd.v1 import ORIENTATIONS
from mstd.v1_tensor_probe import EXPONENTS
from neural_yaw_analytic_repair_v01 import RateConstraints,local_measurement

def solve(t,weights):
    t=t/np.maximum(np.linalg.norm(t,axis=-1,keepdims=True),1e-30)
    orders=[(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
    blocks=[t[...,[EXPONENTS.index(tuple(x+int(j==axis) for j,x in enumerate(order))) for order in orders]] for axis in range(3)]
    x,y,c=blocks
    def moment(a,b):
        return ((a*b*weights).sum(-1)).mean(-1)
    aa,bb,ab,ac,bc=moment(x,x),moment(y,y),moment(x,y),-moment(x,c),-moment(y,c)
    ridge=1e-6*np.maximum(aa+bb,1e-12)
    det=np.maximum((aa+ridge)*(bb+ridge)-ab*ab,1e-30)
    return np.stack([((bb+ridge)*ac-ab*bc)/det,((aa+ridge)*bc-ab*ac)/det],-1)

def main(replay):
    files=[checked(replay/'patches.npz'),checked(REF/'local_fields.npz'),checked(REF/'local_v1_rates.npz'),
        checked(GEO/'geometry.npz'),checked(GEO/'endpoints.csv'),checked(REF/'plan.json'),checked(replay/'metadata.json')]
    patches,local,orig,geom=[np.load(p) for p in files[:4]]
    old=np.loadtxt(files[4],delimiter=',',skiprows=1)
    k=load(files[5])['intrinsics']
    xy=local['positions']
    np.testing.assert_array_equal(xy,patches['xy'][:,4])
    np.testing.assert_array_equal(xy,geom['xy'])
    base=next((ROOT/'exports').glob('airsim_ideal__20261219_141728*/run_v01'))/'inputs.npz'
    assert sha(base)==load(GEO/'run.json')['files']['inputs.npz']
    files.extend([base,Path(__file__),ROOT/'tools/prototypes/neural_yaw_analytic_repair_v01.py',ROOT/'src/mstd/constraint_direction_readout.py',ROOT/'tools/airsim_depth_common_v01.py'])
    fields=local['values']
    d=np.load(base)['ref']
    q=fields[:,:,2]
    current=fields[:,:,:2]
    ideal=geom['flow_px_frame'][:,0]
    gt=old[:,3]
    rates=orig['rates'].reshape(480,32,9,28)
    solver=RateConstraints()
    signed=solver.probe.linear(patches['linear'])
    w=[1,2,1,2,2,1]
    flows=dict(current=current,signed=solve(signed,w))
    recovered=[]
    half=[]
    for f,h in zip(rates,patches['half_rates']):
        recovered.append(solver.recover(f.reshape(-1,28))[0].reshape(32,9,10))
        half.append(2*local_measurement(h,solver)[0])
    recovered=np.array(recovered)
    np.testing.assert_allclose(solve(recovered,w),current,atol=1e-7,rtol=0)
    flows['spatial']=solve(recovered,[1,2,1,0,0,0])
    flows['temporal']=solve(recovered,[0,0,0,2,2,1])
    flows['equal']=solve(recovered,[1]*6)
    flows['half']=np.array(half)
    i=np.arange(480)
    moving=np.isin(i//80,[1,4,5])
    active=(q>0)&moving[:,None]
    speed=np.linalg.norm(ideal,axis=-1)
    v=ideal[:,:,1]
    def stats(y,m):
        m=m&active
        ok=m&(abs(v)>=.1)
        return dict(n=int(m.sum()),direction_n=int(ok.sum()),sign=float((v[ok]*y[ok]>0).mean()),
            mae=float(abs(y[m]-v[m]).mean()),median_abs_v=float(np.median(abs(y[m]))),
            median_abs_gt=float(np.median(abs(v[m]))),bias=float((y[m]-v[m]).mean()))
    groups={'all':active,'low':speed<2,'high':speed>=4,'large_vertical':abs(v)>=1,'small_vertical_fast_horizontal':(abs(v)<.5)&(abs(ideal[:,:,0])>=4)}
    for a,b in zip([0,1,2,4,8],[1,2,4,8,100]):
        groups[f'{a}_{b}']=(speed>=a)&(speed<b)
    def yaw(y,depth):
        return np.array([fit(np.column_stack((u,j)),weight,xy,k,1/z) for u,j,weight,z in zip(current[:,:,0],y,q,depth)])
    def scores(a):
        err=abs(a-gt)
        return dict(static=int((abs(a[:80])>=.3).sum()),false=int((abs(a[80:160])>=.3).sum()),
            translation=float(err[80:160].mean()),pure=float(err[160:320].mean()),mixed=float(err[320:].mean()),
            sign=int((a[320:]*gt[320:]>0).sum()))
    result={}
    ys={}
    for name,flow in flows.items():
        y=flow[:,:,1]
        ys[name]=y
        ref=yaw(y,d)
        if name=='current':
            np.testing.assert_allclose(ref,old[:,4],atol=1e-8)
        result[name]=dict(local={key:stats(y,mask) for key,mask in groups.items()},ref=scores(ref),pi3=scores(yaw(y,fields[:,:,3])),
            difference=float(abs(y-current[:,:,1])[active].mean()))
        print(name,result[name]['local']['all'],result[name]['ref'],result[name]['difference'],flush=True)
    # Predict signed v from local rates alone. Train and test on disjoint road blocks,
    # leaving 16 frames unused in between. Same time split in all six conditions.
    response=rates.astype(float)
    response/=np.maximum(response.sum(-1,keepdims=True),1e-30)
    order=np.argsort(abs(np.asarray(ORIENTATIONS)[1]))
    feature=response.mean(2)
    probe={}
    blocks=[(i%80)<32,(i%80)>=48]
    for key,channels in [('weak_y',order[:14]),('strong_y',order[14:]),('all',order)]:
        x=feature[:,:,channels]
        y=np.zeros_like(v)
        for tr,te in (blocks,blocks[::-1]):
            mask=active&tr[:,None]
            mean=x[mask].mean(0)
            a=x[mask]-mean
            target=v[mask]
            beta=np.linalg.solve(a.T@a+.01*np.eye(len(channels)),a.T@(target-target.mean()))
            y[te]=(x[te]-mean)@beta+target.mean()
        ys['ridge_'+key]=y
        probe[key]=dict(channels=channels.tolist(),local={name:stats(y,m&(blocks[0]|blocks[1])[:,None]) for name,m in groups.items()})
    for name in ('current','half'):
        probe[name]=dict(local={key:stats(ys[name],m&(blocks[0]|blocks[1])[:,None]) for key,m in groups.items()})
    out=BASE/(stamp()+'__airsim_vertical_stages_160x48_f000480__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',dict(replay=load(files[6]),methods=result,probe=probe,sign_min_abs_v=.1,
        speed_units='px per 104 ms on 160x48',probe_response_frames=[[20,51],[68,99]],probe_training='other block only, weight-positive moving points, no location inputs'))
    np.savez_compressed(out/'vertical.npz',**ys,active=active,ideal=ideal,xy=xy)
    register(out,'validation',[REF.name,GEO.name,replay.name],{p.relative_to(ROOT).as_posix():sha(p) for p in files},
        'Frozen AirSim vertical component only. Fixed original horizontal and quality. Ridge probe scores held out blocks only.')
    print(out)

if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]).resolve())
