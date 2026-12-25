import csv,json,hashlib,itertools,os,zipfile,io
from airsim_depth_common_v01 import ROOT,load,dump,sha,stamp,register,np,Path
d=ROOT/'exports/20261223_174555_116936__road090_continuous__v01'

def archive(name):
    z=zipfile.ZipFile(d/(name+'.zip'))
    base=z.namelist()[0].split('/')[0]+'/'
    return z,base

def check():
    files=load(d/'checksums.json')
    for key,val in files.items():
        assert sha(d/key)==val,key
    for name in ('capture','results'):
        z,b=archive(name)
        hashes=json.loads(z.read(b+'checksums.json'))
        assert len(z.namelist())==len(hashes)+1
        for k,h in hashes.items():
            assert hashlib.sha256(z.read(b+k)).hexdigest()==h,k
        print(name,len(hashes),'OK')
    return files
z,b=archive('results')
c,a=archive('capture')
rows=list(csv.DictReader(io.StringIO(z.read(b+'continuous.csv').decode())))
groups={k:list(g) for k,g in itertools.groupby(rows,key=lambda x:x['sequence'])}
summary=json.loads(z.read(b+'summary.json'))

from replay_continuous_v01 import truth

def col(rs,k):
    return np.array([float(r[k]) for r in rs])

def score(name,rs):
    result=dict(sequence=name,n=len(rs))
    for key in ('vz','long_vz','omega','short_omega'):
        err=col(rs,key)-col(rs,key.split('_')[-1]+'_gt')
        result.update({key+'_mae':abs(err).mean(),key+'_p95':np.percentile(abs(err),95),key+'_bias':err.mean()})
    gt=col(rs,'omega_gt')
    w=col(rs,'omega')
    straight=abs(gt)<.01
    result.update(zero_n=straight.sum(),alarms=(straight & (abs(w)>=.3)).sum(),
                  short_alarms=(straight & (abs(col(rs,'short_omega'))>=.3)).sum(),
                  turning_n=(~straight).sum(),correct=((~straight)&(gt*w>0)).sum(),
                  cpu_p50=np.median(col(rs,'compute_ms')),cpu_p95=np.percentile(col(rs,'compute_ms'),95),
                  delay_p95=np.percentile(col(rs,'serial_ready_delay_ms'),95))
    return result

def save(name,records):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def plot():
    os.environ['MPLCONFIGDIR']=str(ROOT/'cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    fig,axes=plt.subplots(4,1,figsize=(11,9),layout='constrained')
    for ax,name,key,title in zip(axes,['start_stop','start_stop','switch','straight_30'],
            ['vz','omega','omega','omega'],['启停 · 前进速度 (m/s)','启停 · 偏航 (°/s)','20 km/h 转向切换 · 偏航 (°/s)','30 km/h 直行 · 偏航 (°/s)']):
        rs=groups[name]
        x=col(rs,'center_ms')/1000
        if key=='omega':
            ax.axhspan(-.3,.3,color='#e0ede8')
        ax.plot(x,col(rs,key),color='#126598',lw=1.6,label='双尺度估计')
        ax.plot(x,col(rs,key+'_gt'),'--',color='#ce561e',lw=1.8,label='位姿真值')
        ax.set_title(title,loc='left')
        ax.set_xlim(0,x[-1]+.416)
        ax.grid(alpha=.2)
        ax.spines[['right','top']].set_visible(False)
    axes[0].legend(ncol=2)
    axes[-1].set_xlabel('窗口中心时间 (s)     |     绿色区域为 ±0.3°/s，联合输出还需等待 416 ms 到帧')
    fig.savefig(out/'traces.png',dpi=155)
    plt.close(fig)

def validate():
    assert json.loads(c.read(a+'restore.json'))['ok']
    assert json.loads(z.read(b+'config.json'))['source']==a[:-1]
    assert len(groups)==13 and len(rows)==2269
    for k,rs in groups.items():
        raw=json.loads(c.read(a+k+'/rows.json'))
        n=len(raw)
        assert len(rs)==n-32
        with np.load(io.BytesIO(z.read(b+k+'.npz'))) as signals:
            np.testing.assert_array_equal(signals['center_index'],np.arange(16,n-16))
            for key in signals.files:
                assert np.isfinite(signals[key]).all()
        for j,r in enumerate(rs,16):
            assert r['valid']==r['vz_valid']==r['omega_valid']=='True'
            assert r['vz_source']==r['omega_source']=='airsim'
            assert r['vz']==r['short_vz'] and r['omega']==r['long_omega']
            assert (r['verified']=='True')==(j in (16,n//2,n-17))
            assert [int(r[t]) for t in ('center_index','received_index','center_ms','short_ready_ms','long_ready_ms','ready_ms')]==[j,j+16,j*26,j*26+104,j*26+416,j*26+416]
            for t in ('depth_timestamp_raw','scene_timestamp_raw'):
                assert int(r[t])==int(raw[j][t])
            np.testing.assert_allclose(truth(raw,j),[float(r['omega_gt']),float(r['vz_gt'])],atol=1e-8)
            assert (r['alarm']=='True')==(abs(float(r['omega_gt']))<.01 and abs(float(r['omega']))>=.3)
        m=score(k,rs)
        assert m['alarms']==summary[k]['alarms']
        for t in ('vz','omega'):
            assert np.isclose(m[t+'_mae'],summary[k][t]['mae'])
    events=[json.loads(line) for line in c.read(a+'rpc_events.jsonl').splitlines()]
    return dict(requests=sum(e['event']=='image_ok' for e in events),max_attempt=max(e['attempt'] for e in events),
                checked_centers=len(rows),server_control_checks=sum(r['verified']=='True' for r in rows),
                raw_gap_ms=np.percentile([abs(int(r['scene_timestamp_raw'])-int(r['depth_timestamp_raw']))/1e6 for r in rows],[50,95,100]).tolist())

def analyze():
    metrics=[]
    alarms=[]
    for k,rs in groups.items():
        m=score(k,rs)
        for active,run in itertools.groupby(rs,key=lambda r:r['alarm']=='True'):
            if active:
                run=list(run)
                alarms.append(dict(sequence=k,start_ms=run[0]['center_ms'],last_ms=run[-1]['center_ms'],
                    duration_ms=26*len(run),peak_abs=max(abs(col(run,'omega')))))
        m['longest_ms']=max((e['duration_ms'] for e in alarms if e['sequence']==k),default=0)
        assert m['longest_ms']==summary[k]['longest_alarm_ms']
        metrics.append(m)
    save('sequences',metrics)
    save('alarms',alarms)
    save('pooled',[score(label,[r for r in rows if r['sequence'].startswith(prefix)]) for label,prefix in
        [('straight','straight_'),('pure','turn_0'),('mixed',('turn_10','turn_30')),('mixed10','turn_10'),('mixed30','turn_30'),('all','')]])
    transitions=[]
    for k,key,edges in [('switch','omega',[(40,0,-1),(100,-1,0),(140,0,1),(200,1,0)]),
                        ('start_stop','vz',[(90,0,30/3.6),(230,30/3.6,0)])]:
        rs=groups[k]
        for edge,before,after in edges:
            delta=(col(rs,key)-(before+after)/2)*np.sign(after-before)
            idx=col(rs,'center_index').astype(int)
            hits=[j for i,j in enumerate(idx) if abs(j-edge)<=20 and i>0 and delta[i-1]<0 and i+3<=len(rs) and min(delta[i:i+3])>=0]
            j=min(hits,key=lambda j:abs(j-edge)) if hits else None
            transitions.append(dict(sequence=k,reference_ms=edge*26,threshold=(before+after)/2,
                crossings=len(hits),center_offset_ms=None if j is None else (j-edge)*26,
                ready_offset_ms=None if j is None else (j-edge)*26+416))
    save('transitions',transitions)
    plot()

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    files=check()
    audit=validate()
    print(audit,flush=True)
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__continuous_analysis__v01')
    out.mkdir(parents=True)
    print(out,flush=True)
    dump(out/'audit.json',audit)
    analyze()
    dump(out/'visualization.json',dict(file='traces.png',source=b+'continuous.csv',time='center_ms / 1000',band_deg_s=.3,script=Path(__file__).name))
    inputs={(d/k).relative_to(ROOT).as_posix():v for k,v in files.items()}
    for p in [Path(__file__),ROOT/'tools/replay_continuous_v01.py',d/'checksums.json']:
        inputs[p.relative_to(ROOT).as_posix()]=sha(p)
    register(out,'comparison',[a[:-1],b[:-1]],inputs,'python -B tools/analyze_continuous_v01.py | AirSim DepthPlanar CPU replay, 26/104 ms, visualization.json')
