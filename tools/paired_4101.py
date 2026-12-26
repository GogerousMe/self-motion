"""Pair B6.6 midpoints and frozen V1 decoder centers; report branch support and transfer."""
from airsim_depth_common_v01 import ROOT,Path,sha,stamp,register,np,csv,dump
from localize_4101 import write,load,CASES
import os
a=ROOT/'outputs/comparisons/airsim/20261226_164356_418446__road090__localize4101__v01'
b=ROOT/'experiments/validation/20261226_163726_078506__road090_320x97_f002685__b66_cpu__r01'

def main():
    for p in (a,b):
        if load(p/'artifact.json')['status']!='completed':raise ValueError(p)
        for name,h in load(p/'checksums.json').items():
            if sha(p/name)!=h:raise ValueError(name)
    with (b/'layers.csv').open() as f:
        rows=list(csv.DictReader(f))
    ix={(r['sequence'],int(r['frame'])):r for r in rows}
    if len(ix)!=len(rows):raise ValueError('duplicate')
    with np.load(a/'samples.npz') as f:
        d=dict(f)
    keys=[(CASES[i],int(j)) for i,j in d['frame']]
    mask=np.array([k in ix for k in keys])
    paired=[ix[k] for k in keys if k in ix]
    if len(paired)!=2087:raise ValueError(len(paired))
    col=lambda name:np.array([float(r[name]) for r in paired])
    seq=d['frame'][mask,0]
    gt=d['omega_gt'][mask]
    models={m:col(m) for m in ['yaw','no_static','scale1','scale2','scale4','scale8']}
    models.update({m:d['yaw_'+m][mask] for m in ['metric','reference','metric_ideal','reference_ideal']})
    groups=dict(all=seq>=0,straight=np.isin(seq,[1,2,3,4]),mixed=np.isin(seq,[7,8,9,10]),
                pure=np.isin(seq,[5,6]),near33=np.isin(seq,[3,4,11])&(abs(d['offset'][mask]-33)<=1))
    groups.update({n:seq==i for i,n in enumerate(CASES)})
    results=[]
    gains=[]
    for name,w in models.items():
        if not np.isfinite(w).all():raise ValueError(name)
        for label,m in groups.items():
            zero=m&(abs(gt)<.01)
            turn=m&~zero
            results.append(dict(model=name,group=label,n=m.sum(),mean=w[m].mean(),std=w[m].std(),
                mae=abs(w[m]-gt[m]).mean(),p95=np.percentile(abs(w[m]-gt[m]),95),
                zero=zero.sum(),alarms=(abs(w[zero])>=.3).sum(),turn=turn.sum(),
                direction=(w[turn]*gt[turn]>0).sum(),hits=(w[turn]*np.sign(gt[turn])>=.3).sum()))
    for name,w in {**models,**{k:col(k) for k in ('v1_mean','drive_x','current_x','spike_x','static_share')}}.items():
        for speed,i in [(0,5),(10,7),(30,9)]:
            l,r=w[seq==i].mean(),w[seq==i+1].mean()
            gains.append(dict(source=name,speed=speed,left=l,right=r,half_diff=(r-l)/2,mean=(r+l)/2))
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__paired4101__v01')
    out.mkdir(parents=True)
    write(out,'summary.csv',results)
    write(out,'layers.csv',gains)
    write(out,'paired.csv',[dict(sequence=r['sequence'],frame=r['frame'],phase=r['phase'],offset=d['offset'][mask][j],
        omega_gt=gt[j],**{name:w[j] for name,w in models.items()}) for j,r in enumerate(paired)])
    os.environ['MPLCONFIGDIR']=str(ROOT/'cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    fig,axes=plt.subplots(3,1,figsize=(11,8),layout='constrained')
    for ax,case,title in zip(axes,['straight_30','turn_30_right','switch'],['30 km/h 直行','30 km/h 右转','20 km/h 左右切换']):
        m=groups[case]
        t=d['frame'][mask,1][m]*.026
        if case=='straight_30':
            region=t[groups['near33'][m]]
            ax.axvspan(region.min(),region.max(),color='#ffe2ac')
        for name,label,color in [('metric','MSTD + Metric3D','#2370a0'),('yaw','B6.6','#cd5231')]:
            ax.plot(t,models[name][m],color=color,label=label,lw=1.3)
        ax.plot(t,gt[m],'k--',label='中心真值')
        ax.axhspan(-.3,.3,color='#d4ebdc',alpha=.5)
        ax.set_title(title+'  ·  偏航 (°/s)',loc='left')
        ax.set_xlim(t.min(),t.max())
        ax.grid(alpha=.2)
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel('测量中心 (s)   |   B6.6 四相位独立回放交错显示，非单次实时输出')
    fig.savefig(out/'traces.png',dpi=140)
    dump(out/'visualization.json',dict(file='traces.png',source='paired.csv',time='frame*0.026',band=.3,highlight_m=[32,34]))
    files=[a/'checksums.json',b/'checksums.json',a/'samples.npz',b/'layers.csv',Path(__file__)]
    register(out,'comparison',[a.name,b.name],{p.relative_to(ROOT).as_posix():sha(p) for p in files},'python -B tools/paired_4101.py, 104ms B6.6 midpoints paired to center ground truth')
    print(out)
if __name__=='__main__':
    main()
