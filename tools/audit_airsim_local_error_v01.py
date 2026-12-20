from airsim_depth_common_v01 import ROOT,Path,np,sha,load,dump,register,stamp
srv=ROOT/'exports/airsim_ideal_v01/results_v01'
old=next((ROOT/'experiments/validation').glob('20261219_141728_900259*'))
pkg=next((ROOT/'exports').glob('airsim_ideal__20261219_141728*/run_v01'))
from airsim_depth_common_v01 import fit
import zipfile

def main():
    run=load(srv/'run.json')
    assert run['manifest_sha256']==sha(pkg/'manifest.json')==load(old/'run.json')['manifest_sha256']
    assert all(sha(pkg/k)==v for k,v in run['files'].items())
    assert all(sha(old/k)==v for k,v in load(old/'checksums.json').items())
    files=['geometry.npz','endpoints.csv','summary.json','run.json']
    with zipfile.ZipFile(srv/'ideal_results.zip') as z:
        for n in files:
            assert z.read(n)==(srv/n).read_bytes()
    def compare(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a: compare(a[k],b[k])
        elif a is None: assert b is None
        else: np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
    compare(load(srv/'summary.json'),load(old/'summary.json'))
    a,b=[np.loadtxt(p/'endpoints.csv',delimiter=',',skiprows=1) for p in (srv,old)]
    assert a.shape==(480,10)
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
    g=np.load(srv/'geometry.npz')
    np.testing.assert_allclose(g['flow_px_frame'],np.load(old/'geometry.npz')['flow_px_frame'],atol=1e-9,rtol=0)
    data=np.load(pkg/'inputs.npz')
    xy=data['xy']
    np.testing.assert_array_equal(xy,g['xy'])
    i=np.r_[80:160,320:480]
    v=data['fields'][i,:,:2]
    q=data['fields'][i,:,2]
    depth=data['ref'][i]
    gt=data['gt'][i]
    ideal=g['flow_px_frame'][i,0]
    repro=g['flow_px_frame'][i,1]
    active=q>0
    err=np.linalg.norm(v-ideal,axis=2)
    speed=np.linalg.norm(ideal,axis=2)
    est=np.linalg.norm(v,axis=2)
    coord=np.arange(32)
    def describe(mask):
        m=active&mask
        return dict(n=int(m.sum()),u=float(abs(v-ideal)[:,:,0][m].mean()),
            v=float(abs(v-ideal)[:,:,1][m].mean()),mean_vector_error=float(err[m].mean()),
            true_median=float(np.median(speed[m])),estimated_median=float(np.median(est[m])),
            reversed=float(((v*ideal).sum(2)[m]<0).mean()))
    groups={'near':depth<10,'mid':(depth>=10)&(depth<30),'far':(depth>=30)&(depth<100),'remote':depth>=100}
    for lo,hi in zip([0,1,2,4,8],[1,2,4,8,100]):
        groups[f'speed_{lo}_{hi}']=(speed>=lo)&(speed<hi)
    for j in range(4):
        groups[f'row_{j}']=coord//8==j
        groups[f'edge_inward_{j}']=np.minimum(coord%8,7-coord%8)==j
    stats={k:describe(m) for k,m in groups.items()}
    stats['all']=describe(True)
    scores={}
    pred={}
    def score(name,flow):
        y=np.array([fit(f,w,xy,run['intrinsics'],1/d) for f,w,d in zip(flow,q,depth)])
        assert np.isfinite(y).all()
        pred[name]=y
        scores[name]=dict(false=int((abs(y[:80])>=.3).sum()),zero=float(abs(y[:80]).mean()),
            mixed=float(abs(y[80:]-gt[80:]).mean()),sign=int((y[80:]*gt[80:]>0).sum()))
    for label,ref in [('ideal',ideal),('projected',repro)]:
        score(label,ref)
        for j,name in enumerate(['horizontal','vertical']):
            flow=v.copy()
            flow[:,:,j]=ref[:,:,j]
            score(label+'_'+name,flow)
    score('original',v)
    for k,col in [('original',4),('ideal',5),('projected',8)]:
        np.testing.assert_allclose(pred[k],a[i,col],atol=1e-8,rtol=0)
    for k,m in groups.items():
        score(k,np.where(np.asarray(m)[...,None],ideal,v))
    for j in coord:
        score('point_'+str(j),np.where((coord==j)[:,None],ideal,v))
    for k,rank in [('error',err),('speed',speed)]:
        order=np.argsort(np.argsort(-np.where(active,rank,-1),axis=1),axis=1)
        for n in (1,2,4,8,12,16,24,32):
            mask=(order<n)&active
            score(k+'_top_'+str(n),np.where(mask[:,:,None],ideal,v))
    np.testing.assert_allclose(pred['error_top_32'],pred['ideal'],atol=1e-9)
    tag=stamp()
    out=old.parent/(tag+'__airsim_local_error_160x48_f000240__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',dict(max_server_delta=float(abs(a-b).max()),server_numpy=run['numpy'],
        local_numpy=np.__version__,cases=[1,4,5],positions=xy.tolist(),stats=stats,replaced=scores))
    np.savez_compressed(out/'paired.npz',indices=i,gt=gt,**pred)
    paths=[srv/n for n in files]+[srv/'ideal_results.zip',pkg/'inputs.npz',pkg/'manifest.json',
        old/'checksums.json',Path(__file__),ROOT/'tools/airsim_depth_common_v01.py']
    register(out,'validation',[old.name],{p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        'Offline diagnostic. 30 km/h. Fixed weights and AirSim depth. Speed bins px/frame, depth m. Point indices zero-based. No inference change.')
    print(out)

if __name__=='__main__':
    main()
