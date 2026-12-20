"""Read-only audit for the first server return. Oracle labels only for diagnosis."""
from check_yaw_depth_bridge_v01 import ROOT, PARENT, SAMPLE_XY, np, digest, load, sample, evaluate, bins

# Best scalar threshold independently per frame using labels for diagnosis only.
def oracle(x,n):
 order=np.argsort(x)
 s=x[order]; y=n[order]
 hits=(~n).sum()+np.r_[0,np.cumsum(2*y.astype(int)-1)]
 valid=np.r_[True,s[:-1]<s[1:],True]
 return max(hits[valid])/len(n)


def main():
    src=ROOT/'cache/yaw_pi3_probe_ioEaB1Q1'
    sc=PARENT.parent/'20261219_123508__yaw_depth_scores_160x48_f000864__numpy_cpu__r01'
    assert all(digest(sc/k)==h for k,h in load(sc/'checksums.json').items())
    assert all(digest(ROOT/k)==h for k,h in load(sc/'artifact.json')['input_sha256'].items())
    rows=[r for r in load(PARENT/'predictions.json') if not r['old']]
    f=np.load(src/'pi3_full.npz')
    sm=np.load(src/'pi3_smoke.npz')
    xy=np.array(SAMPLE_XY).reshape(32,9,2)[:,4]
    assert digest(src/'images.npz')==str(f['input_sha256'])
    np.testing.assert_array_equal(f['xy'],xy)
    np.testing.assert_array_equal(f['frame'],np.tile(np.arange(20,28),108))
    np.testing.assert_array_equal(f['sequence'],np.repeat(np.arange(108),8))
    maps=f['depths']
    print(maps.shape,np.isfinite(maps).mean(),(maps>0).mean(),np.max(abs(maps[:8]-sm['depths'])))
    d=sample(maps,xy)
    out,values=evaluate(d,rows)
    for k,v in out.items(): assert v==load(sc/'summary.json')[k]
    inv=np.array([r['reference_scale'] for r in rows])
    near=inv>1
    ratio=lambda a:np.array([np.median(x[~n])/np.median(x[n]) for x,n in zip(a,near)])
    ratio_d=ratio(d)
    auc=np.array([(x[n,None]<x[~n]).mean() for x,n in zip(d,near)])
    acc=bins(d)==near
    print('near share',near.mean(),'ratio gt pred',np.median(ratio(1/inv)),np.percentile(ratio_d,[10,50,90]),(ratio_d>1).sum(),auc.mean())
    for g in ['all','difference_noise','soft_dots','crossed_grid','forward_only','forward_mixed','diagonal_only','diagonal_mixed']:
     m=np.array([g in ('all',r['family'],r['mode']) for r in rows])
     y=values['gt'][m]
     print(g,m.sum(),round(acc[m].mean(),4),np.round(np.percentile(ratio_d[m],[10,50,90]),4),round(auc[m].mean(),4))
     for k in ['uniform','raw','two_levels']:
      a=values[k][m]
      print(k,((abs(a)>=.3)&(y==0)).sum(),round(abs(a-y)[y!=0].mean(),4) if (y!=0).any() else '-')
    for k in ['raw','two_levels']:
     a=values[k];b=values['uniform'];z=values['gt']==0
     print(k,'rescued introduced',((abs(a)<.3)&(abs(b)>=.3)&z).sum(),((abs(a)>=.3)&(abs(b)<.3)&z).sum())
    u=np.array([oracle(x,n) for x,n in zip(d,near)])
    print('best',u.mean(),np.percentile(u,[10,50,90]),(u>=.95).sum())
    for g in ['difference_noise','soft_dots','crossed_grid']:
     m=np.array([r['family']==g for r in rows])
     print(g,u[m].mean())
    print('depth range',np.percentile(d.max(1)/d.min(1),[10,50,90]))
    print('motion',[(s,round(acc[[r['speed']==s for r in rows]].mean(),4)) for s in (.045,.14)])
    print('times',np.percentile(f['seconds'],[10,50,90]),f['peak_allocated_bytes']/2**30)


if __name__=='__main__':
    main()
