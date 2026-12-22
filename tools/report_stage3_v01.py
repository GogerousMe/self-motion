"""Paired cadence tables and continuous Metric3D ideal-motion control."""
import csv
from itertools import groupby
from score_cadence_depth_v01 import ROOT,base,prior,p,load,sha,np,Path,estimate,register,stamp,dump
from audit_airsim_planar_v01 import src,seq,geometry,DT,summarize


def main():
    folders=[next(base.glob('20261221_19285'+x+'_*')) for x in ('3','4','5','6')]
    parents=[p,prior,seq]+folders
    files=[Path(__file__).resolve(),src,seq/'run.json',ROOT/'tools/run_airsim_ideal_v01.py',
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
    raw=dict(case=truth['case'],speed=sp,turn=truth['turn'])
    for name,folder in zip(('airsim','da3','depthpro','pi3','pi3_matched'),[prior,*folders[1:],folders[-1]]):
        a=np.load(folder/'predictions.npz')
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
                        rows.append(row)
    data=np.load(src)
    t=np.arange(16,96)[:,None]+np.arange(-1,2)
    pos,rot=[data[n][:,t].reshape((480,3)+data[n].shape[2:]) for n in ('pos','rot')]
    k=load(seq/'run.json')['intrinsics']
    flow=np.array([geometry(data['xy'],k,d,x,r)[0]/DT for d,x,r in zip(data['ref'],pos,rot)])
    m3=np.load(folders[0]/'predictions.npz')
    ideal=estimate(flow,data['fields'][:,:,2],data['xy'],k,m3['depth_m'],DT,meters_per_unit=1.)
    i=np.arange(480)
    groups=dict(static=i<80,straight=(i>=120)&(i<160),pure_yaw=(i>=160)&(i<320),mixed=i>=320)
    stats={}
    for mode,e in [('ideal',ideal),('v1',m3)]:
        w=e['omega_deg_s']
        s=summarize(e,data['gt'],truth['seq_vz_gt'],groups)
        s['straight']['longest']=max((len(list(g)) for alarm,g in groupby(abs(w[120:160])>=.3) if alarm),default=0)
        s['mixed']['correct']=int((w[320:]*data['gt'][320:]>0).sum())
        stats[mode]=s
        raw['continuous_metric3d_'+mode]=np.column_stack([w,e['vz_m_s'],data['gt'],truth['seq_vz_gt']])
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__stage3_partial__v01')
    out.mkdir()
    dump(out/'continuous_metric3d.json',stats)
    np.savez_compressed(out/'predictions.npz',**raw)
    with (out/'cadence.csv').open('w',encoding='utf-8-sig',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    register(out,'comparison',[x.name for x in parents],{x.relative_to(ROOT).as_posix():sha(x) for x in files},
        'python tools/report_stage3_v01.py. Same 216 centers, 160x48 coordinates, two V1 scales. Metric3D continuous only. Prediction columns omega,Vz,omega_gt,Vz_gt.')
    print(out)


if __name__=='__main__':
    main()
