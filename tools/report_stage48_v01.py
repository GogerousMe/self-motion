"""Paired comparisons of the stage 4.8 scored continuous outputs."""
from airsim_depth_common_v01 import ROOT,Path,np,load,dump,sha,register,stamp
import csv,os,sys
os.environ['MPLCONFIGDIR']=str(ROOT/'cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def report(src):
    src=src.resolve()
    paths=[src/key for key in ('continuous.csv','summary.csv','artifact.json')]
    for p in paths:
        if sha(p)!=load(src/'checksums.json')[p.name]:
            raise ValueError(p)
    series={}
    with paths[0].open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            series.setdefault(r['model'],{}).setdefault(r['sequence'],[]).append(r)
    ref=series['airsim']
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__stage48_dynamics__v01')
    out.mkdir(parents=True)
    def write(key,rows):
        with (out/(key+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    def col(rows,key):
        return np.array([float(r[key]) for r in rows])
    pairs=[]
    timings=[]
    for name,seqs in series.items():
        for case,rows in seqs.items():
            np.testing.assert_array_equal(col(rows,'frame'),col(ref[case],'frame'))
            ok=np.array([r['paired']=='True' for r in rows])
            w=col(rows,'omega')
            base=col(ref[case],'omega')
            zero=ok & (abs(col(rows,'omega_gt'))<.01)
            a=zero & (abs(base)>=.3)
            b=zero & (abs(w)>=.3)
            pos=col(rows,'offset_m')
            for region,mask in [('all',ok),('32-34m',ok & (pos>=32)&(pos<=34))]:
                if not mask.any():
                    continue
                i=np.where(mask,w,np.inf).argmin()
                pairs.append(dict(model=name,sequence=case,region=region,n=mask.sum(),zero=(zero&mask).sum(),
                    retained=(a&b&mask).sum(),new=(~a&b&mask).sum(),removed=(a&~b&mask).sum(),
                    min_omega=w[i],min_at_m=pos[i],omega_mae=abs(w-col(rows,'omega_gt'))[mask].mean(),
                    vz_mae=abs(col(rows,'vz')-col(rows,'vz_gt'))[mask].mean()))
        for case,key,edges in [('switch','omega',[(40,0,-1),(100,-1,0),(140,0,1),(200,1,0)]),
                               ('start_stop','vz',[(90,0,30/3.6),(230,30/3.6,0)])]:
            rows=seqs[case]
            for edge,x,y in edges:
                delta=(col(rows,key)-(x+y)/2)*np.sign(y-x)
                hits=[j for i,j in enumerate(col(rows,'frame').astype(int)) if abs(j-edge)<=20 and i>0
                      and delta[i-1]<0 and i+3<=len(rows) and min(delta[i:i+3])>=0 and np.isfinite(delta[i-1:i+3]).all()]
                j=min(hits,key=lambda t:abs(t-edge)) if hits else None
                timings.append(dict(model=name,sequence=case,edge=edge,threshold=(x+y)/2,crossings=len(hits),
                                    center_ms=None if j is None else (j-edge)*26,
                                    arrival_ms=None if j is None else (j-edge)*26+416))
    write('paired_events',pairs)
    write('transitions',timings)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    fig,axes=plt.subplots(3,1,figsize=(11,8),layout='constrained')
    for ax,(case,key,title) in zip(axes,[('start_stop','vz','启停 · 前进速度 (m/s)'),
        ('switch','omega','20 km/h 切换 · 偏航 (°/s)'),('straight_30','omega','30 km/h 直行 · 偏航 (°/s)')]):
        x=col(ref[case],'offset_m') if case=='straight_30' else col(ref[case],'center_ms')/1000
        if key=='omega':
            ax.axhspan(-.3,.3,color='#e1f0e8')
        if case=='straight_30':
            ax.axvspan(32,34,color='#f7dfbe',alpha=.6)
        for name,seqs in series.items():
            if name!='split':
                ax.plot(x,col(seqs[case],key),lw=1.4,label={'airsim':'AirSim 参考深度','metric3d':'Metric3D'}.get(name,name))
        ax.plot(x,col(ref[case],key+'_gt'),'k--',lw=1.4,label='位姿真值')
        ax.set_title(title,loc='left')
        ax.set_xlabel('道路坐标 (m)' if case=='straight_30' else '中心时间 (s)')
        ax.set_xlim(x[0],x[-1])
        ax.grid(alpha=.18)
        ax.spines[['right','top']].set_visible(False)
    axes[0].legend(ncol=3,fontsize=9)
    fig.savefig(out/'motion.png',dpi=145)
    plt.close(fig)
    dump(out/'visualization.json',dict(file='motion.png',source='continuous.csv',models=list(series),
        band_deg_s=.3,offset_m=[32,34],time='center_ms / 1000',split='components already shown'))
    inputs={p.relative_to(ROOT).as_posix():sha(p) for p in [*paths,Path(__file__).resolve()]}
    register(out,'comparison',[src.name],inputs,'python -B tools/report_stage48_v01.py '+src.relative_to(ROOT).as_posix())
    print(out)

if __name__=='__main__':
    report(Path(sys.argv[1]))
