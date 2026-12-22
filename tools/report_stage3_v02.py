"""Paired cadence tables with ideal-motion controls and leave-one-position-out sensitivity."""
import csv
import os
from score_cadence_depth_v01 import ROOT,base,prior,p,load,sha,np,Path,estimate,register,stamp,dump



def main():
    folders=[next(base.glob('20261221_'+x+'_*')) for x in ('192854','192855','192856','194934')]
    parents=[p,prior]+folders
    files=[Path(__file__).resolve(),ROOT/'tools/score_cadence_depth_v01.py',
           ROOT/'tools/prototypes/planar_motion_v01.py',ROOT/'tools/audit_airsim_planar_v01.py']
    for folder in parents:
        for n,h in load(folder/'checksums.json').items():
            if n in ('predictions.npz','records.npz','summary.json','plan.json'):
                assert sha(folder/n)==h
                files.append(folder/n)
    truth=np.load(prior/'predictions.npz')
    f=np.load(p/'records.npz')
    meta=load(p/'plan.json')
    sp=truth['speed_kmh']
    turn=truth['turn']!=0
    np.testing.assert_array_equal(truth['case'],[c['name'] for c in meta['cases']])
    rows=[]
    centers=truth['center_m']
    assert len(np.unique(centers))==12
    raw=dict(center_m=centers,case=truth['case'],speed=sp,turn=truth['turn'])
    for name,folder in zip(('airsim','da3','depthpro','pi3','metric3d','pi3_matched'),[prior,*folders,folders[2]]):
        a=np.load(folder/'predictions.npz')
        if name!='airsim':
            np.testing.assert_array_equal(a['case'],truth['case'])
            report=load(folder/'summary.json')['matched' if name=='pi3_matched' else 'primary']
        prefix='matched_' if name=='pi3_matched' else ''
        for j,ms in enumerate(meta['intervals_ms']):
            z=f['depth'] if name=='airsim' else a[prefix+'depth_'+ms]
            l=f['local'][:,j]
            ratio=z/f['depth']
            for i,scale in enumerate(('full','half')):
                key=prefix+scale+ms
                ideal=estimate(l[:,:,:2],l[:,:,6+i],f['xy'][:,4],meta['intrinsics'],z,int(ms)/1000,meters_per_unit=1.)
                assert ideal['valid'].all() and a[key+'_valid'].all()
                gt=truth['omega_gt_'+ms]
                vz=truth['vz_gt_'+ms]
                for mode,e in [('v1',a),('ideal',ideal)]:
                    k=key+'_' if mode=='v1' else ''
                    w=e[k+'omega_deg_s']
                    v=e[k+'vz_m_s']
                    raw[name+'_'+scale+ms+'_'+mode]=np.column_stack([w,v,gt,vz])
                    for speed in [None,1,5,10,20,30]:
                        m=sp>0 if speed is None else sp==speed
                        mix=m&turn
                        straight=m&~turn
                        r=ratio[m][f['depth'][m]<=80]
                        ve=v[m]-vz[m]
                        we=abs(w[mix]-gt[mix])
                        row=dict(model=name,config=scale+ms,flow=mode,kmh=speed or 'moving',
                            n=int(m.sum()),depth_absrel=abs(r-1).mean(),depth_ratio=np.median(r),
                            vz_mae=abs(ve).mean(),vz_bias=ve.mean(),vz_p95=np.percentile(abs(ve),95),
                            omega_mae=we.mean(),omega_p95=np.percentile(we,95),
                            correct=int((w[mix]*gt[mix]>0).sum()),alarms=int((abs(w[straight])>=.3).sum()))
                        if speed is None and mode=='v1' and name!='airsim':
                            orig=report[scale+ms]
                            np.testing.assert_allclose([row['omega_mae'],row['vz_mae']],
                                [orig['mixed']['omega']['mae'],orig['moving']['vz']['mae']])
                        rows.append(row)
    names=['airsim','metric3d','depthpro','pi3','da3']
    keys=['full26','half26','full52','half52','full104','half104']
    sensitivity={}
    matrices=[]
    for col,mask in [(1,sp>0),(0,(sp>0)&turn)]:
        errors=np.array([[abs(raw[n+'_'+k+'_v1'][:,col]-raw[n+'_'+k+'_v1'][:,col+2]) for k in keys] for n in names])
        means=errors[:,:,mask].mean(2)
        matrices.append(means)
        loo=np.array([errors[:,:,mask&(centers!=c)].mean(2) for c in np.unique(centers)])
        pick=0 if col else 5
        e=errors[:,pick]
        delta=e[1]-e[2]
        sensitivity['vz' if col else 'omega']=dict(
            best_config={n:keys[j] for n,j in zip(names,means.argmin(1))},
            retained_best={n:int(v) for n,v in zip(names,(loo.argmin(2)==pick).sum(0))},
            metric_minus_depthpro_by_position={str(c):float(delta[mask&(centers==c)].mean()) for c in np.unique(centers)},
            metric_better_windows=int((delta[mask]<0).sum()),
            metric_minus_depthpro_loo_range=[float(op(loo[:,1,pick]-loo[:,2,pick])) for op in (np.min,np.max)])
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for ax,mat,title in zip(axes,matrices,['前进速度平均绝对误差  (m/s)  ·  180 组','偏航角速度平均绝对误差  (°/s)  ·  120 组']):
        ax.imshow(mat,cmap='Blues',aspect='auto',vmin=0,vmax=mat.max()*1.08)
        ax.set_xticks(range(6),['160×48\n26 ms','80×24\n26 ms','160×48\n52 ms','80×24\n52 ms','160×48\n104 ms','80×24\n104 ms'])
        ax.set_yticks(range(5),['AirSim','Metric3D','Depth Pro','π³mos','DA3'])
        ax.tick_params(length=0,pad=7)
        ax.set_title(title,fontproperties=font,fontsize=14,pad=15)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i,j in np.ndindex(mat.shape):
            ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='white' if mat[i,j]>.64*mat.max() else '#09274b',
                    fontweight='bold' if mat[i].argmin()==j else 'normal')
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__stage3_cadence__v02')
    out.mkdir()
    fig.savefig(out/'mae.png',dpi=160)
    dump(out/'sensitivity.json',sensitivity)
    dump(out/'visualization.json',dict(models=names,configs=keys,vmin=0,vmax=[float(x.max()*1.08) for x in matrices],
         center_index=8,units=['m/s','deg/s'],groups=['moving','mixed'],colormap='Blues',bold='row minimum'))
    np.savez_compressed(out/'predictions.npz',**raw)
    with (out/'cadence.csv').open('w',encoding='utf-8-sig',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    register(out,'comparison',[x.name for x in parents],{x.relative_to(ROOT).as_posix():sha(x) for x in files},
        'python tools/report_stage3_v02.py. Same 216 centers, 160x48 coordinates, two V1 scales. Pi3 matched supplementary. Columns omega,Vz,omega_gt,Vz_gt.')
    print(out)

if __name__=='__main__':
    main()
