"""Compare matched stage 4 replays and localize split-branch errors by condition."""
import csv
from airsim_depth_common_v01 import ROOT, Path, np, load, dump, register, sha, stamp


def main():
    root = ROOT/'outputs/comparisons/airsim'
    win, linux, ref = [next(root.glob(prefix+'*')) for prefix in
                       ('20261221_200556_', '20261222_160138_', '20261221_195039_')]
    bundle = ROOT/'exports/airsim_stage4__20261221_200418_869756__v01'
    smoke = next((bundle/'returns').glob('20261222_155209*'))
    full = next((bundle/'returns').glob('20261222_155224*'))
    paths = [Path(__file__).resolve(),ref/'predictions.npz']
    for folder in (win, linux, smoke, full):
        for name,h in load(folder/'checksums.json').items():
            assert sha(folder/name)==h
            paths.append(folder/name)
        for k in ('input_sha256','runner_sha256'):
            assert load(folder/'run.json')[k]==load(win/'run.json')[k]
    for n in ('dual.csv','branches.csv','run.json','v1.npz'):
        assert sha(linux/n)==sha(full/n)
    labels=np.load(ref/'predictions.npz')
    assert sha(ref/'predictions.npz')==load(ref/'checksums.json')['predictions.npz']
    cases=labels['case'].tolist()
    speeds=labels['speed']
    turns=labels['turn']
    metrics={}
    def table(folder,name):
        keys=['sequence','config'] if name=='dual' else ['sequence','dt_ms','source']
        with (folder/(name+'.csv')).open(newline='',encoding='utf-8') as f:
            rows=list(csv.DictReader(f))
        result={tuple(r[k] for k in keys):r for r in rows}
        assert len(rows)==len(result)
        return result
    subset=[0,1,3,4,213,215]
    for name,size in [('branches',10),('dual',6)]:
        a,b,c=[table(f,name) for f in (win,linux,smoke)]
        assert a.keys()==b.keys() and len(a)==216*size
        assert len(c)==6*size and {k[0] for k in c}=={cases[i] for i in subset}
        for k in c:
            assert all(c[k][f]==b[k][f] for f in c[k] if f!='elapsed_s')
        for k in a:
            assert all(a[k][f]==b[k][f] for f in a[k] if f not in ('elapsed_s','omega_deg_s','vz_m_s'))
        diff={}
        for field in ('omega_deg_s','vz_m_s'):
            x,y=[np.array([float(values[k][field]) for k in a]) for values in (a,b)]
            diff[field]=float(abs(x-y).max())
            if field=='omega_deg_s':
                diff['sign_changes']=int((np.sign(x)!=np.sign(y)).sum())
                diff['threshold_changes']=int(((abs(x)>=.3)!=(abs(y)>=.3)).sum())
        metrics[name]=diff
    w,l,s=[np.load(f/'v1.npz') for f in (win,linux,smoke)]
    metrics['v1_max_abs']={}
    for key in w.files:
        if key.endswith('_s') or key=='case_seconds':
            continue
        np.testing.assert_array_equal(l[key][subset],s[key])
        metrics['v1_max_abs'][key]=float(abs(w[key]-l[key]).max())
    metrics['cpu_ms_p50_p95']={name:(np.percentile(data['case_seconds'],[50,95])*1000).tolist()
                               for name,data in [('windows',w),('linux',l)]}
    def column(config,field='omega_deg_s'):
        return np.array([float(b[k,config][field]) for k in cases])
    straight=(speeds>0)&(turns==0)
    mixed=(speeds>0)&(turns!=0)
    alarm=abs(column('split'))>=.3
    metrics['straight_overlap']={}
    for name in ('airsim','metric3d','pi3','da3'):
        other=abs(column(name))>=.3
        metrics['straight_overlap'][name]=dict(both=int((straight&alarm&other).sum()),
            split_only=int((straight&alarm&~other).sum()),other_only=int((straight&~alarm&other).sum()))
    omega=column('split')
    gt=labels['airsim_half104_v1'][:,2]
    vz=column('split','vz_m_s')
    target=labels['airsim_full26_v1'][:,3]
    metrics['direction_errors']=[cases[i] for i in np.flatnonzero(mixed&(omega*gt<=0))]
    metrics['speed_groups']={}
    for label,mask in [('1_10',(speeds>0)&(speeds<=10)),('20_30',speeds>=20)]:
        sel=mixed&mask
        metrics['speed_groups'][label]=dict(mixed_n=int(sel.sum()),mae=float(abs(omega-gt)[sel].mean()),
            above_0p8=int((abs(omega-gt)[sel]>.8).sum()),alarms=int((straight&mask&alarm).sum()),
            straight_n=int((straight&mask).sum()),vz_mae=float(abs(vz-target)[mask].mean()))
    out=root/(stamp()+'__road090__stage4_platform__v01')
    out.mkdir()
    dump(out/'audit.json',metrics)
    with (out/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['case','center_m','speed_kmh','yaw_gt','vz_gt','split_yaw','split_vz',
                         'airsim_yaw','metric3d_yaw','straight_alarm','wrong_direction'])
        writer.writerows(zip(cases,labels['center_m'],speeds,gt,target,omega,vz,column('airsim'),
                             column('metric3d'),straight&alarm,mixed&(omega*gt<=0)))
    register(out,'comparison',[f.name for f in (win,linux,ref,bundle)],
             {p.relative_to(ROOT).as_posix():sha(p) for p in paths},
             'python tools/audit_stage4_platform_v01.py. Same 216 cases. Windows and Linux CPU. 26/104 ms.')
    print(out,metrics)


if __name__=='__main__':
    main()
