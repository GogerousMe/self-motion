"""Local pairing, using frozen 4.7 flow and q. No motion labels enter the solver."""
import csv,sys,io,zipfile,json,itertools
from airsim_depth_common_v01 import ROOT,np,Path,load,sha,stamp,dump,register
from stage48_v01 import CAP,RUN,DATA,HASH,RESULT,FX,MODELS,ROWS,CASES,SMOKE,SCALE
from dual_planar_v01 import centers
from planar_motion_v01 import estimate


def require(ok,what):
    if not ok:
        raise ValueError(what)


def read_return(folder,runner):
    meta=load(folder/'artifact.json')
    checks=load(folder/'checksums.json')
    require(meta['id']==folder.name and meta['status']=='completed' and meta['parent_run_ids']==[CAP,RUN],folder)
    paths=[folder/n for n in ('artifact.json','smoke.npz','full.npz')]
    for p in paths:
        require(sha(p)==checks[p.name],p)
    with np.load(paths[1]) as a,np.load(paths[2]) as b:
        name=next(k for k,v in MODELS.items() if v==str(b['state_sha256']))
        for f,rows in [(a,SMOKE),(b,ROWS)]:
            np.testing.assert_array_equal(f['rows'],rows)
            np.testing.assert_array_equal(f['cases'],CASES)
            for k,v in dict(state_sha256=MODELS[name],capture_sha256=HASH,runner_sha256=runner,
                            fx_px=FX,unit='relative' if name=='pi3' else 'm',history_ms=104 if name=='pi3' else 0).items():
                require(f[k].item()==v,k)
        z=b['depth']
        require(z.shape==(len(ROWS),48,160) and np.isfinite(z).all() and z.min()>0,'bad depth')
        np.testing.assert_allclose(a['depth'],z[[ROWS.index(r) for r in SMOKE]],rtol=1e-4,atol=1e-5)
        seconds=b['seconds']
        require(seconds.shape==(len(ROWS),) and np.isfinite(seconds).all() and seconds.min()>0,'timing')
        return name,z[:,centers[:,1],centers[:,0]].astype(float)*(SCALE if name=='pi3' else 1.),seconds*1000


def baseline(folder):
    require(sha(folder/'results.zip')==RESULT and sha(folder/'capture.zip')==HASH,'4.7 archive mismatch')
    arrays={k:[] for k in ('short_flow','short_q','long_flow','long_q','depth','offset')}
    with zipfile.ZipFile(folder/'results.zip') as z,zipfile.ZipFile(folder/'capture.zip') as c:
        def get(n):
            return z.read(RUN+'/'+n)
        k=json.loads(get('config.json'))['intrinsics']
        require(k['fx_px']*4==FX,'intrinsics')
        records=list(csv.DictReader(io.StringIO(get('continuous.csv').decode())))
        require([(r['sequence'],int(r['center_index'])) for r in records]==[(CASES[i],j) for i,j in ROWS],'alignment')
        for i,case in enumerate(CASES):
            raw=json.loads(c.read(CAP+'/'+case+'/rows.json'))
            ix=[j for ci,j in ROWS if ci==i]
            with np.load(io.BytesIO(get(case+'.npz'))) as signals,np.load(io.BytesIO(get(case+'_input.npz'))) as inp:
                np.testing.assert_array_equal(signals['center_index'],ix)
                np.testing.assert_array_equal(inp['times_ms'][ix],np.array(ix)*26)
                for key in ('short_flow','short_q','long_flow','long_q'):
                    arrays[key].append(signals[key])
                arrays['depth'].append(inp['depth_m'][ix][:,centers[:,1],centers[:,0]])
                arrays['offset'].append([raw[j]['offset_m'] for j in ix])
    return k,records,{key:np.concatenate(v) for key,v in arrays.items()}


def solve(k,data,z):
    result={}
    for label,dt in [('short',.026),('long',.104)]:
        e=estimate(data[label+'_flow'],data[label+'_q'],centers,k,z,dt,meters_per_unit=1.)
        for key,field in [('vz','vz_m_s'),('omega','omega_deg_s')]:
            result[label+'_'+key]=np.where(e['valid'],e[field],np.nan)
    return result


def stats(name,group,mask,v,w,vgt,wgt,ms):
    valid=mask & np.isfinite(v) & np.isfinite(w)
    zero=valid & (abs(wgt)<.01)
    moving=valid & ~zero
    alarm=zero & (abs(w)>=.3)
    longest=0
    for i in range(len(CASES)):
        run=alarm[CASE_INDEX==i]
        longest=max(longest,max((len(list(g)) for active,g in itertools.groupby(run) if active),default=0))
    row=dict(model=name,group=group,n=int(mask.sum()),valid=int(valid.sum()),zero_n=int(zero.sum()),
        alarms=int(alarm.sum()),longest_ms=longest*26,turn_n=int(moving.sum()),
        correct=int((moving & (w*wgt>0)).sum()))
    for label,err in [('vz',v-vgt),('omega',w-wgt)]:
        if valid.any():
            row.update({label+'_mae':abs(err[valid]).mean(),label+'_p95':np.percentile(abs(err[valid]),95),
                        label+'_bias':err[valid].mean()})
    if ms is not None and mask.any():
        row.update(infer_p50_ms=np.median(ms[mask]),infer_p95_ms=np.percentile(ms[mask],95))
    return row


CASE_INDEX=np.array([i for i,j in ROWS])


def main(args):
    folder=ROOT/'exports'/DATA
    k,records,data=baseline(folder)
    def col(key):
        return np.array([float(r[key]) for r in records])
    predictions={'airsim':solve(k,data,data['depth'])}
    for key,x in predictions['airsim'].items():
        print('4.7',key,'max absolute difference',max(abs(x-col(key))))
        np.testing.assert_allclose(x,col(key),atol=1e-7,rtol=1e-7)
    if args==['--reference']:
        print('REFERENCE_OK',len(records))
        return
    if len(args)<2:
        raise SystemExit('Pass the uploaded package file and one or more full return folders')
    app=Path(args[0]).resolve()
    runner=sha(app)
    require(load(app.parent/'checksums.json')[app.name]==runner,'package')
    parents=[CAP,RUN]
    files=[app,folder/'capture.zip',folder/'results.zip',Path(__file__),ROOT/'tools/prototypes/planar_motion_v01.py',
           ROOT/'tools/stage48_v01.py']
    times={'airsim':None}
    errors={'airsim':np.zeros(len(ROWS))}
    for p in args[1:]:
        path=Path(p).resolve()
        name,z,ms=read_return(path,runner)
        require(name not in predictions,'duplicate model')
        parents.append(path.name)
        files.extend(path/n for n in ('checksums.json','artifact.json','smoke.npz','full.npz'))
        predictions[name]=solve(k,data,z)
        times[name]=ms
        errors[name]=np.mean(abs(z/data['depth']-1),axis=1)
    if 'metric3d' in predictions and 'depthpro' in predictions:
        predictions['split']={key:predictions['metric3d' if key.startswith('short') else 'depthpro'][key]
                              for key in predictions['airsim']}
        times['split']=times['metric3d']+times['depthpro']
    vgt,wgt=col('vz_gt'),col('omega_gt')
    offset=data['offset']
    masks={case:CASE_INDEX==i for i,case in enumerate(CASES)}
    masks.update(all=CASE_INDEX>=0,straight=np.isin(CASE_INDEX,[1,2,3,4]),mixed=np.isin(CASE_INDEX,[7,8,9,10]),
                 pure=np.isin(CASE_INDEX,[5,6]),near33=np.isin(CASE_INDEX,[3,4,11]) & (abs(offset-33)<=1))
    summary=[]
    detail=[]
    common=np.logical_and.reduce([np.isfinite(p['short_vz']) & np.isfinite(p['long_omega']) for p in predictions.values()])
    for name,p in predictions.items():
        v,w=p['short_vz'],p['long_omega']
        for label,mask in masks.items():
            for suffix,subset in [('',mask),('_paired',mask & common)]:
                row=stats(name,label+suffix,subset,v,w,vgt,wgt,times[name])
                if name in errors and subset.any():
                    row['absrel32']=errors[name][subset].mean()
                summary.append(row)
        for t,(i,j) in enumerate(ROWS):
            detail.append(dict(model=name,sequence=CASES[i],frame=j,center_ms=j*26,ready_ms=j*26+416,
                offset_m=offset[t],vz_gt=vgt[t],omega_gt=wgt[t],valid=np.isfinite(v[t]) and np.isfinite(w[t]),
                paired=common[t],vz=v[t],omega=w[t],**{key:x[t] for key,x in p.items()},
                infer_ms=None if times[name] is None else times[name][t]))
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__stage48__v01')
    out.mkdir(parents=True)
    for label,rows in [('summary',summary),('continuous',detail)]:
        with (out/(label+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
    dump(out/'config.json',dict(pi3_m_per_unit=SCALE,alarm=.3,near33_m=[32,34],split_ms='sum of separately timed inference, not wall time',
         paired='valid across all supplied models',ready_ms='assigned window arrival excluding compute'))
    register(out,'comparison',parents,{f.relative_to(ROOT).as_posix():sha(f) for f in files},
             'python -B tools/score_stage48_v01.py, same frames and flow, 26/104 ms')
    print(out)

if __name__=='__main__':
    main(sys.argv[1:])
