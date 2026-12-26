"""Road090 MSTd factorial controls. Pose used exclusively by scoring."""
import json, zipfile
from airsim_depth_common_v01 import ROOT, Path, np, csv, load, sha, stamp, dump, register
from run_radial_4102 import source, CASES, ROWS, CASE_INDEX, stats, write
from stage48_v01 import CAP, DATA, HASH
from validate_airsim_capture import rotation
from mstd_radial_4102 import populations, HEAD, YAW, decode, SIGMA
from mstd_support_4102 import balance, integrate

parent = ROOT/'outputs/comparisons/airsim/20261226_170440_924937__road090__radial4102__v01'

def heading_truth(path):
    result = []
    with zipfile.ZipFile(path) as z:
        for i, case in enumerate(CASES):
            poses = [r['scene_pose'] for r in json.loads(z.read(f'{CAP}/{case}/rows.json'))]
            p = np.array([r['position_ned_m'] for r in poses])
            for j in range(16,len(p)-16):
                v = (p[j+1]-p[j-1]) @ rotation(poses[j]['orientation_xyzw']) / .052
                result.append(np.degrees(np.arctan2(v[1],v[0])) if v[0]>.1 else np.nan)
    return np.array(result)

def main(slow=False, paired=False):
    if slow:
        from mstd_speed_4102 import slow_support, bilateral
    files = [source/'samples.npz', parent/'populations.npz', parent/'centers.csv', parent/'config.json']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    files.append(ROOT/'exports'/DATA/'capture.zip')
    if sha(files[-1])!=HASH:
        raise ValueError('capture')
    ht = heading_truth(files[-1])
    config = load(files[3])
    k = config['k']
    assert config['sigma_px_s']==SIGMA
    with np.load(files[0]) as f:
        d = dict(f)
    with files[2].open(encoding='utf-8-sig') as f:
        ref = [r for r in csv.DictReader(f) if r['model']=='flow_fixed']
    if [(r['sequence'],int(r['frame'])) for r in ref]!=[(CASES[i],j) for i,j in ROWS]:
        raise ValueError('pairing')
    v = np.array([float(r['vz_frozen']) for r in ref])
    gt = d['omega_gt']
    q = balance(d['long_q'], d['centers'], k)
    groups = dict(all=CASE_INDEX>=0,straight=np.isin(CASE_INDEX,[1,2,3,4]),
                  fast=np.isin(CASE_INDEX,[3,4]), mixed=np.isin(CASE_INDEX,[7,8,9,10]),
                  pure=np.isin(CASE_INDEX,[5,6]),near33=np.isin(CASE_INDEX,[3,4,11])&(abs(d['offset']-33)<=1))
    groups.update({case:CASE_INDEX==i for i,case in enumerate(CASES)})
    table, gains, detail, events = [], [], [], []
    arrays = dict(frame=d['frame'],head=HEAD,yaw=YAW)
    if not slow:
        arrays['q_balanced'] = q
    with np.load(files[1]) as old:
        for field in ('frame','head','yaw'):
            np.testing.assert_array_equal(old[field],arrays[field])
        np.testing.assert_array_equal(d['frame'],ROWS)
        for key in ('flow','ideal'):
            raw = old[key+'_TR'].astype(float)
            variant = 'paired' if paired else ('slow' if slow else 'balanced')
            for spatial in ('original',variant):
                if spatial in ('slow','paired'):
                    q = slow_support(d['long_q'],d['long_'+key])
                    if paired:
                        q = bilateral(q,d['centers'],k['cx_px'])
                    arrays[key+'_q_'+spatial] = q
                if spatial!='original':
                    raw = np.concatenate([populations(d['long_'+key][j:j+64],q[j:j+64],d['centers'],k)[1]
                                          for j in range(0,len(gt),64)])
                    arrays[key+'_'+spatial+'_TR'] = raw.astype('f4')
                for temporal in ('instant','leaky'):
                    tr = raw if temporal=='instant' else integrate(raw,ROWS)
                    for mode in ('fixed','joint'):
                        name = '_'.join((key,spatial,temporal,mode))
                        curve = tr.max(1) if mode=='joint' else tr[:,len(HEAD)//2]
                        w = decode(curve)
                        if name=='flow_original_instant_fixed':
                            np.testing.assert_allclose(w,[float(r['yaw']) for r in ref],atol=1e-4)
                        t = np.arange(len(gt))
                        a = curve.argmax(1)
                        h = HEAD[tr[t,:,a].argmax(1)] if mode=='joint' else np.zeros(len(gt))
                        peak = curve[t,a]
                        rival = np.where(abs(np.arange(len(YAW))-a[:,None])>=3,curve,-np.inf).max(1)
                        gap = (peak-rival)/peak
                        for group,m in groups.items():
                            r = stats(name,group,m,v,w,d['vz_gt'],gt,None)
                            valid = m & np.isfinite(ht)
                            r.update(hits=int((m & (abs(gt)>=.01) & (w*np.sign(gt)>=.3)).sum()),
                                     head_n=int(valid.sum()), head_mae=abs(h[valid]-ht[valid]).mean() if valid.any() else '',
                                     gap50=np.median(gap[m]), head_edges=int((valid & (abs(h)==8)).sum()))
                            table.append(r)
                        for speed,i in [(0,5),(10,7),(30,9)]:
                            l,r = [w[CASE_INDEX==j].mean() for j in (i,i+1)]
                            gains.append(dict(model=name,kmh=speed,left=l,right=r,gain=(r-l)/2))
                        for n,(i,j) in enumerate(ROWS):
                            detail.append(dict(model=name,sequence=CASES[i],frame=j,center_ms=j*26,ready_ms=j*26+416,
                                               yaw=w[n],gt=gt[n],heading=h[n],heading_gt=ht[n],peak=peak[n],gap03=gap[n],
                                               vz=v[n],vz_gt=d['vz_gt'][n],offset=d['offset'][n]))
                        # First matching output in each stable switch plateau, excluding transition frames.
                        mask = np.flatnonzero(CASE_INDEX==12)
                        target = np.rint(gt[mask]).astype(int)
                        target[abs(gt[mask]-target)>.1] = 9
                        pred = np.where(abs(w[mask])>=.3,np.sign(w[mask]),0)
                        for seg in np.split(np.arange(len(mask)),np.flatnonzero(np.diff(target))+1):
                            state = target[seg[0]]
                            if state==9 or seg[0]==0:
                                continue
                            hits = seg[pred[seg]==state]
                            events.append(dict(model=name,frame=ROWS[mask[seg[0]]][1],target=state,
                                               first_ms=int(hits[0]-seg[0])*26 if len(hits) else 'miss',
                                               correct=len(hits),n=len(seg)))
    tag = 'pairedsupport4102' if paired else ('speed4102' if slow else 'support4102')
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__'+tag+'__v01')
    out.mkdir(parents=True)
    for fname,rows in [('summary',table),('gains',gains),('centers',detail),('switch',events)]:
        write(out,fname+'.csv',rows)
    np.savez_compressed(out/'responses.npz',**arrays)
    dump(out/'config.json',dict(k=k,sigma=SIGMA,backend='numpy CPU',numpy=np.__version__,tau_ms=104,
         step_ms=26,wait_ms=416,heading_min_forward_m_s=.1,groups=CASES,
         paired_geometric_mean=paired,
         support='native or slow half at .5 native px/104ms' if slow else 'native or 4 equal quadrants',
         speed='frozen Metric3D',ideal='projection diagnostic only'))
    if slow:
        files.append(ROOT/'tools/prototypes/mstd_speed_4102.py')
    files.extend([Path(__file__),ROOT/'tools/prototypes/mstd_support_4102.py',ROOT/'tools/prototypes/mstd_radial_4102.py',
                  ROOT/'tools/run_radial_4102.py',ROOT/'tools/validate_airsim_capture.py',ROOT/'tools/score_stage48_v01.py',
                  ROOT/'tools/stage48_v01.py',ROOT/'tools/localize_4101.py'])
    register(out,'comparison',[source.name,parent.name,CAP],{p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/run_support_4102.py'+(' --paired' if paired else (' --slow' if slow else ''))+' | paired MSTd ablations')
    print(out)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--slow',action='store_true')
    parser.add_argument('--paired',action='store_true',help='slow pool with bilateral normalization')
    args = parser.parse_args()
    main(args.slow or args.paired,args.paired)
