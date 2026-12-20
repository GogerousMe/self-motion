"""Frozen paired motion and depth diagnostics."""
from airsim_depth_common_v01 import ROOT,Path,np,sha,load,dump,stamp,register,DT
from audit_axis_reliability_v01 import score,order,relation,verify_freeze
from yaw_spatial_consistency_v01 import evaluate
from run_neural_relative_yaw_spatial_v01 import longest_run

root=ROOT/'experiments/validation'
p,baseline,probe,seq=[next(root.glob(k+'*')) for k in ('20261219_233522','20261220_151202','20261220_152452','20261219_141728')]
src=next((ROOT/'exports').glob('airsim_ideal__20261219_141728*/run_v01/inputs.npz'))

def local_metrics(e,g,r,q,joint,previous):
    def stat(m):
        return [int(m.sum()),float(e[m].mean()),float(g[m].mean()),float((g[m]<e[m]).mean())]
    result={'axis':[dict(all=stat_axis(e[:,:,i],g[:,:,i])) for i in range(2)]}
    for i in range(2):
        mask=np.zeros_like(e,bool)
        mask[:,:,i]=True
        result['axis'][i].update(bad=stat(mask&(e>1)),good=stat(mask&(e<=1)))
    result['relation']={str(h):relation(e,r,h) for h in (.5,1,2)}
    result['orders']={n:order(e,v) for n,v in [('q',-np.repeat(q[:,:,None],2,axis=2)),('spatial',r),('joint',-joint)]}
    if previous is not None:
        result['orders']['probe']=order(e,previous)
        result['prior_relation']=relation(e,previous,1)
    bad=e[:,:,1]>1
    flag=r[:,:,1]>1
    result['vertical_flags']=dict(true=int(bad.sum()),flag=int(flag.sum()),hit=int((flag&bad).sum()),false=int((flag&~bad).sum()),negative=int((~bad).sum()))
    return result

def stat_axis(e,g):
    return [e.size,float(e.mean()),float(g.mean()),float((g<e).mean())]

def main():
    freeze=load(ROOT/'configs/prototypes/relative_yaw_freeze_v01.json')['files_sha256']
    verify_freeze(freeze)
    for folder in [p,baseline,probe,seq]:
        assert all(sha(folder/n)==h for n,h in load(folder/'checksums.json').items())
    meta=load(p/'plan.json')
    prev=np.load(baseline/'yaw.npz')
    pr=np.load(probe/'predictions.npz')
    raw={};summary={}
    def test(key,flow,q,xy,k,depth,dt,gt,speed,ideal,continuous=False):
        pred,joint,yaw=evaluate(flow,q,xy,k,depth,dt)
        np.testing.assert_allclose(yaw['base'],prev[key+'_fixed'],rtol=0,atol=1e-7)
        m=(speed>0)[:,None]&(q>0)
        idx=speed>0
        if continuous:
            local=None
        else:
            assert m.sum()==idx.sum()*32
            local=local_metrics(abs(flow-ideal)[idx],abs(pred-ideal)[idx],abs(flow-pred)[idx],q[idx],joint[idx],pr[key+'_pred'][idx])
        raw[key+'_pred']=pred
        result={}
        for n,y in yaw.items():
            assert np.isfinite(y).all()
            raw[key+'_'+n]=y
            masks={'all':idx,**{str(s):speed==s for s in np.unique(speed)}}
            result[n]={k0:score(y,gt,a) for k0,a in masks.items()}
            if continuous:
                result[n]['longest']=longest_run((abs(y[80:160])>=.3).tolist())
        summary[key]=dict(local=local,scores=result)
    f=np.load(p/'records.npz')
    speed=np.array([c['kmh'] for c in meta['cases']])
    l=f['local']
    for j,ms in enumerate(meta['intervals_ms']):
        for i,scale in enumerate(['full','half']):
            test(scale+ms,l[:,j,:,2+2*i:4+2*i],l[:,j,:,6+i],f['xy'][:,4],meta['intrinsics'],f['depth'],int(ms)/1000,
                 f['yaw'][:,j,0],speed,l[:,j,:,:2])
    run=load(seq/'run.json')
    assert sha(src)==run['files']['inputs.npz']
    a=np.load(src)
    fields=a['fields']
    for name,d in [('ref',a['ref']),('pi3',fields[:,:,3])]:
        test('sequence_'+name,fields[:,:,:2]/DT,fields[:,:,2],a['xy'],run['intrinsics'],d,DT,a['gt'],
             np.repeat([0,30,0,0,30,30],80),None,True)
    verify_freeze(freeze)
    out=root/(stamp()+'__spatial_consistency_160x48_f001128__numpy_cpu__r01')
    out.mkdir()
    dump(out/'summary.json',dict(results=summary,axis_order=['horizontal','vertical'],axis_fields=['count','local_mae','predicted_mae','fraction_improved']))
    np.savez_compressed(out/'estimates.npz',**raw)
    paths=[p/'records.npz',p/'plan.json',baseline/'yaw.npz',probe/'predictions.npz',seq/'run.json',src,Path(__file__),
        ROOT/'tools/audit_axis_reliability_v01.py',ROOT/'tools/prototypes/yaw_axis_reliability_v01.py',
        ROOT/'tools/prototypes/yaw_spatial_consistency_v01.py',ROOT/'docs/AIRSIM_SPATIAL_CONSISTENCY_PROTOCOL_V01.md']
    register(out,'validation',[v.name for v in [p,baseline,probe,seq]],{n.relative_to(ROOT).as_posix():sha(n) for n in paths},
        'Leave one location out, assigned cadence. Old continuous sequences evaluated for yaw only.')
    print(out)
if __name__=='__main__':main()
