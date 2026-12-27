"""Independent 4.9 LK system control, with the same road180 Metric3D maps."""
from transfer_4106 import (NEW,DEPTH,verify,depth,ROOT,Path,sha,stamp,dump,write,register,
    np,CASES,CASE_INDEX,ROWS,groups,delays,STARTS,zipfile,csv,io)
from stage49_v01 import predict,cv

def main():
    hashes = {}
    a = verify(NEW,hashes)
    b = verify(DEPTH,hashes)
    if a['parent_run_ids']!=b['parent_run_ids']:
        raise ValueError('metric parents')
    cap,run = a['parent_run_ids']
    depth(DEPTH,hashes[(NEW/'capture.zip').relative_to(ROOT).as_posix()])
    cv.setNumThreads(1)
    outputs = []
    with np.load(DEPTH/'full.npz') as f,zipfile.ZipFile(NEW/'capture.zip') as z:
        maps = f['depth']
        for i,case in enumerate(CASES):
            ids = np.flatnonzero(CASE_INDEX==i)
            def frame(t):
                path = f'{cap}/{case}/frames/f{t:06d}/scene.png'
                im = cv.imdecode(np.frombuffer(z.read(path),np.uint8),cv.IMREAD_COLOR)
                if im.shape!=(192,640,3):
                    raise ValueError(path)
                return im
            images = {t:frame(t) for t in range(14,ROWS[ids[-1]][1]+3)}
            for n in ids:
                t = ROWS[n][1]
                outputs.append(predict('lk',[images[t+j] for j in (-2,0,2)],maps[n],None))
            print(case,flush=True)
    with zipfile.ZipFile(NEW/'results.zip') as z:
        log = list(csv.DictReader(io.StringIO(z.read(run+'/continuous.csv').decode('utf-8-sig'))))
    if [(row['sequence'],int(row['center_ms'])) for row in log]!=[(CASES[i],26*t) for i,t in ROWS]:
        raise ValueError('center alignment')
    v,w = np.array(outputs).T
    if not np.isfinite(outputs).all():
        raise ValueError('missing centers')
    gt,vgt = np.array([(float(r['omega_gt']),float(r['vz_gt'])) for r in log]).T
    table,events = [],[]
    for key,m in groups().items():
        row = dict(group=key,n=m.sum(),alarms=(m&(abs(gt)<.01)&(abs(w)>=.3)).sum(),
            turn_n=(m&(abs(gt)>=.01)).sum(),hits=(m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)).sum())
        for k,err in [('yaw',(w-gt)[m]),('metric',(v-vgt)[m])]:
            row[k+'_mae'],row[k+'_bias'],row[k+'_p95'] = abs(err).mean(),err.mean(),np.percentile(abs(err),95)
        table.append(row)
    for start,end,target in zip(STARTS,[100,140,200,225],[-1,0,1,0]):
        i = ROWS.index((12,start))
        first,stable,hits = delays(w[i:i+end-start],target)
        events.append(dict(start=start,n=end-start,first=first,stable=stable,hits=hits))
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road180__lk4106__v01')
    out.mkdir()
    write(out,'summary.csv',table)
    write(out,'events.csv',events)
    np.savez_compressed(out/'traces.npz',frame=ROWS,vz=v,yaw=w,omega_gt=gt,vz_gt=vgt)
    dump(out/'config.json',dict(backend='CPU OpenCV '+cv.__version__,numpy=np.__version__,seed=None,
         cases=CASES,system='4.9 LK, 640x192, Metric3D, 1200 corners max',future_ms=52,
         interval_ms=104,step_ms=26,units='deg/s, m/s, ms'))
    for name in ['stage49_v01.py','transfer_4106.py','lk_4106.py','stage48_v01.py','diagnose_4106.py','run_separate_4105.py']:
        hashes['tools/'+name] = sha(ROOT/'tools'/name)
    register(out,'comparison',[NEW.name,DEPTH.name],hashes,'python -B tools/lk_4106.py | full 4.9 system control')
    print(out)

if __name__=='__main__':
    main()
