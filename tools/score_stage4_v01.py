"""Verify a complete stage four replay, archive signal files and score against held-out labels."""
import argparse, csv, shutil
from airsim_depth_common_v01 import ROOT,Path,load,sha,np,stamp,dump,register
from dual_planar_v01 import SOURCES,PAIRS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('result',type=Path)
    folder=parser.parse_args().result.resolve()
    bundle=ROOT/'exports/airsim_stage4__20261221_200418_869756__v01'
    ref=next((ROOT/'outputs/comparisons/airsim').glob('20261221_195039_*'))
    cadence=next((ROOT/'experiments/validation').glob('20261219_233522_*'))
    files=[Path(__file__).resolve(),ROOT/'tools/prototypes/dual_planar_v01.py']
    def checked(parent,n):
        path=parent/n
        if sha(path)!=load(parent/'checksums.json')[n]:
            raise ValueError('hash mismatch '+n)
        if parent!=folder:
            files.append(path)
        return path
    inp=checked(bundle,'inputs.npz')
    zipfile=checked(bundle,'stage4_v01.zip')
    run=load(checked(folder,'run.json'))
    if run['input_sha256']!=sha(inp) or run['runner_sha256']!=sha(ROOT/'tools/run_stage4_v01.py'):
        raise ValueError('input or runner mismatch')
    truth=np.load(checked(ref,'predictions.npz'))
    before=np.load(checked(cadence,'records.npz'))
    values=np.load(checked(folder,'v1.npz'))
    data=np.load(inp)
    cases=truth['case']
    np.testing.assert_array_equal(cases,data['case'])
    def read(n,keys,count):
        with checked(folder,n+'.csv').open(encoding='utf-8',newline='') as h:
            rows=list(csv.DictReader(h))
        result={tuple(r[k] for k in keys):r for r in rows}
        if len(rows)!=count or len(result)!=count:
            raise ValueError(n+' missing/duplicate rows')
        return result
    branches=read('branches',['sequence','dt_ms','source'],2160)
    pairs=read('dual',['sequence','config'],1296)
    delta={}
    outputs={}
    for label,ms,j,i,scale in [('short',26,0,0,'full26'),('long',104,2,1,'half104')]:
        ids=values[label+'_indices']
        assert ids.shape==(216,9) and (ids>=0).all()
        np.testing.assert_array_equal(np.take_along_axis(data['times_ms'],ids,axis=1),
                                      data['center_ms'][:,None]+np.arange(-4,5)*ms)
        local=before['local'][:,j]
        for suffix,base in [('rates',before['rates'][:,j,i]),('flow',local[:,:,2+2*i:4+2*i]),('q',local[:,:,6+i])]:
            delta[label+'_'+suffix]=float(abs(values[label+'_'+suffix]-base).max())
        for source in SOURCES:
            rows=[branches[c,str(ms),source] for c in cases]
            for r,t in zip(rows,data['center_ms']):
                assert int(r['center_ms'])==t and int(r['ready_ms'])==t+4*ms and r['valid']=='True'
            pred=np.array([[float(r['omega_deg_s']),float(r['vz_m_s'])] for r in rows])
            baseline=truth[source+'_'+scale+'_v1'][:,:2]
            delta[label+'_'+source]=float(abs(pred-baseline).max())
            outputs[label+'_'+source]=pred
    for name,(s,l) in PAIRS.items():
        rows=[pairs[c,name] for c in cases]
        for r,t in zip(rows,data['center_ms']):
            assert r['valid']==r['omega_valid']==r['vz_valid']=='True'
            assert (r['vz_source'],r['omega_source'])==(s,l)
            assert [int(r[k]) for k in ('center_ms','short_ready_ms','long_ready_ms','ready_ms')]==[t,t+104,t+416,t+416]
        pred=np.array([[float(r['omega_deg_s']),float(r['vz_m_s'])] for r in rows])
        np.testing.assert_array_equal(pred[:,0],outputs['long_'+l][:,0])
        np.testing.assert_array_equal(pred[:,1],outputs['short_'+s][:,1])
        outputs['dual_'+name]=pred
    if not np.isfinite(list(delta.values())).all():
        raise ValueError('nonfinite replay')
    speed=truth['speed']
    turn=truth['turn']!=0
    results=[]
    for key,pred in outputs.items():
        gt=truth['airsim_'+('full26' if key.startswith('short') else 'half104')+'_v1'][:,2:].copy()
        if key.startswith('dual'):
            gt[:,1]=truth['airsim_full26_v1'][:,3]
        w,v=pred.T
        for s in [None,1,5,10,20,30]:
            m=speed>0 if s is None else speed==s
            y=m&turn
            ev=v[m]-gt[m,1]
            ew=abs(w[y]-gt[y,0])
            stats=dict(method=key,kmh=s or 'moving',vz_mae=abs(ev).mean(),vz_bias=ev.mean(),
                vz_p95=np.percentile(abs(ev),95),omega_mae=ew.mean(),omega_p95=np.percentile(ew,95),
                correct=int((w[y]*gt[y,0]>0).sum()),alarms=int((abs(w[m&~turn])>=.3).sum()))
            if s is None:
                pure=(speed==0)&turn
                still=(speed==0)&~turn
                stats.update(pure_turn_vz=abs(v[pure]).mean(),pure_turn_omega=abs(w[pure]-gt[pure,0]).mean(),
                    static_vz=abs(v[still]).mean(),static_alarms=int((abs(w[still])>=.3).sum()))
            results.append(stats)
    target=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__dual_planar__v01')
    target.mkdir()
    for n in ('dual.csv','branches.csv','v1.npz','run.json'):
        shutil.copyfile(folder/n,target/n)
    with (target/'summary.csv').open('w',encoding='utf-8-sig',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    dump(target/'verification.json',dict(max_absolute_difference=delta,rows_checked=len(pairs),
        branches_checked=len(branches),exact_match=all(x==0 for x in delta.values()),
        verified_input_zip=sha(zipfile),source_checksums=load(folder/'checksums.json')))
    register(target,'comparison',[bundle.name,ref.name,cadence.name],
             {f.relative_to(ROOT).as_posix():sha(f) for f in files},
             'python tools/score_stage4_v01.py <full replay>. Same 216 cases; short full26 Vz and long half104 omega. Assigned times.')
    print(target,delta)


if __name__=='__main__':
    main()
