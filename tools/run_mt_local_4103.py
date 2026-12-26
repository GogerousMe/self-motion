"""4.10.3 same 32 fields. No motion labels used by MT or MSTd."""
from airsim_depth_common_v01 import ROOT,Path,np,csv,sha,load,stamp,dump,register
from run_radial_4102 import source,CASES,ROWS,CASE_INDEX,stats,write
from run_compete_4102 import switches
from prototypes.mt_local_4103 import signals,variants,SEED,SPEED,THETA,GRID
from prototypes.intervene_4103 import fixed_parts,integrate,decode,slow_support
from prototypes.mstd_radial_4102 import normalize
from prototypes.mstd_compete_4102 import regions,pool,competition,profile,HEAD

inputs = ROOT/'experiments/validation/20261226_195357_173904__road090__mtinputs4103__v01'
parent = ROOT/'outputs/comparisons/airsim/20261226_175555_947176__road090__intervene4103__v01'
reference = ROOT/'outputs/comparisons/airsim/20261226_174333_963417__road090__compete4102__v01'

def fixed(flow,q,points,k):
    mass = normalize(slow_support(q,flow))
    drive = np.concatenate([fixed_parts(flow[j:j+64],mass[j:j+64],points,k)
                            for j in range(0,len(flow),64)])
    return decode(integrate(drive,ROWS)),mass

def select(flow,q,points,k):
    yaw,head = [],[]
    for i in range(len(CASES)):
        m = CASE_INDEX==i
        rows = np.asarray(ROWS)[m]
        mass,r,tr = regions(flow[m],q[m],points,k)
        rot,x = pool(mass,r,tr,False)
        suppress = competition(mass,rot,tr,x)
        curve,h = profile(integrate(x,rows),'select',integrate(suppress,rows))
        yaw.append(decode(curve))
        head.append(HEAD[h[np.arange(len(rows)),curve.argmax(1)]])
    return np.concatenate(yaw),np.concatenate(head)

def main():
    files = [inputs/'fields.npz',source/'samples.npz',parent/'centers.csv',
             parent/'config.json',reference/'centers.csv']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(files[0]) as f:
        j = f['moments']
        xy = f['coordinates']
        np.testing.assert_array_equal(f['frame'],ROWS)
        np.testing.assert_array_equal(xy-xy[:,4:5],np.broadcast_to(2*GRID,xy.shape))
    with np.load(files[1]) as f:
        d = dict(f)
    points = d['centers']
    np.testing.assert_array_equal(points,xy[:,4])
    np.testing.assert_array_equal(d['frame'],ROWS)
    with files[2].open() as f:
        ref = list(csv.DictReader(f))
    with files[4].open() as f:
        hr = [r for r in csv.DictReader(f) if r['model']=='flow_select']
    for rows in (ref,hr):
        if [(r['sequence'],int(r['frame'])) for r in rows]!=[(CASES[i],j) for i,j in ROWS]:
            raise ValueError('alignment')
    v,w0,ws = [np.array([float(r[col]) for r in ref]) for col in ('vz','fixed_native','select_native')]
    ht = np.array([float(r['heading_gt']) for r in hr])
    k = load(files[3])['k']
    gt = d['omega_gt']
    fast = np.isin(CASE_INDEX,[3,4])
    groups = dict(all=CASE_INDEX>=0,fast=fast,old79=fast&(abs(w0)>=.3),
                  straight=np.isin(CASE_INDEX,[1,2,3,4]),pure=np.isin(CASE_INDEX,[5,6]),
                  mixed=np.isin(CASE_INDEX,[7,8,9,10]))
    groups.update({case:CASE_INDEX==i for i,case in enumerate(CASES)})
    for lo,hi in ((31,34),(36,41)):
        groups[f'fast_{lo}_{hi}'] = fast&(d['offset']>=lo)&(d['offset']<=hi)
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__mtlocal4103__v01')
    print(out,flush=True)
    s = signals(j)
    arrays = dict(frame=d['frame'],points=points,**{key:x.astype('f4') for key,x in s.items()})
    table,gains,local,detail,events = [],[],[],[],[]
    def evaluate(name,w,h=None):
        if not np.isfinite(w).all():
            raise ValueError(name)
        prev = w0 if h is None else ws
        if name.endswith('_base'):
            np.testing.assert_allclose(w,prev,atol=1e-7,rtol=0)
        for g,m in groups.items():
            row = stats(name,g,m,v,w,d['vz_gt'],gt,None)
            zero = m&(abs(gt)<.01)
            old = zero&(abs(prev)>=.3)
            alarm = zero&(abs(w)>=.3)
            valid = m&np.isfinite(ht)
            row.update(hits=int((m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)).sum()),
                       left=int((alarm&(w<0)).sum()),removed=int((old&~alarm).sum()),
                       added=int((~old&alarm).sum()),std=np.std((w-gt)[m]),
                       head_mae=abs(h[valid]-ht[valid]).mean() if h is not None and valid.any() else '')
            table.append(row)
        for speed,i in [(0,5),(10,7),(30,9)]:
            l,r = [w[CASE_INDEX==j].mean() for j in (i,i+1)]
            gains.append(dict(model=name,kmh=speed,left=l,right=r,gain=(r-l)/2))
        for event in switches(name,w,gt):
            start = ROWS.index((12,event['frame']))
            b = w[start:start+event['n']]
            match = np.where(abs(b)>=.3,np.sign(b),0)==event['target']
            starts = np.flatnonzero(np.convolve(match.astype(int),np.ones(5),'valid')==5)
            event['five_ms'] = int(starts[0])*26 if len(starts) else 'miss'
            events.append(event)
        for n,(i,frame) in enumerate(ROWS):
            detail.append(dict(model=name,sequence=CASES[i],frame=frame,center_ms=frame*26,ready_ms=frame*26+416,
                               valid=1,reason='',yaw=w[n],heading=h[n] if h is not None else 0,
                               heading_gt=ht[n],gt=gt[n],offset=d['offset'][n],vz=v[n],vz_gt=d['vz_gt'][n]))
    for tag,(flow,q,weights) in variants(j,s):
        if tag=='base':
            np.testing.assert_allclose(flow,d['long_flow'],atol=1e-7)
            np.testing.assert_allclose(q,d['long_q'],atol=1e-7)
        w,mass = fixed(flow,q,points,k)
        evaluate('fixed_'+tag,w)
        for field,x in dict(flow=flow,q=q,weights=weights,mass=mass).items():
            arrays[tag+'_'+field]=x
        error = np.linalg.norm(flow-d['long_ideal'],axis=-1)*.104/2
        valid = d['long_valid']
        bins = np.quantile(q[valid],[.25,.5,.75])
        for group in ('all','fast','old79','mixed','switch'):
            m = groups[group][:,None]
            masks = dict(clean=valid,edge=d['edge']&d['long_visible'],hidden=~d['long_visible'],
                         site4=np.broadcast_to(np.arange(32)==4,valid.shape))
            for b in range(4):
                masks['clean_q'+str(b+1)] = valid&(np.searchsorted(bins,q,side='left')==b)
            for key,mask in masks.items():
                sel = m&mask
                if not sel.any():
                    continue
                local.append(dict(model=tag,group=group,subset=key,n=sel.sum(),active=(q[sel]>0).sum(),
                                  q_mean=q[sel].mean(),mass50=np.median(mass[sel]),epe=error[sel].mean(),
                                  p95=np.percentile(error[sel],95),over_p1=(error[sel]>.1).mean(),
                                  effective_sites=np.mean(1/(mass[groups[group]]**2).sum(1))))
        print(tag,'fixed',flush=True)
    for tag in ('base','pon'):
        evaluate('select_'+tag,*select(arrays[tag+'_flow'],arrays[tag+'_q'],points,k))
        print(tag,'select',flush=True)
    out.mkdir(parents=True)
    for name,data in [('summary',table),('centers',detail),('switch',events),('gains',gains),('local',local)]:
        write(out,name+'.csv',data)
    np.savez_compressed(out/'mt.npz',**arrays)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,seed=SEED,cases=CASES,
        step_ms=26,wait_ms=416,interval_ms=104,tau_ms=104,grid=[80,24],offsets=GRID.tolist(),
        speed=SPEED.tolist(),directions_rad=THETA.tolist(),output='160 grid px/s; yaw deg/s; vz frozen m/s',
        channels='stationary then speed-major direction-minor',population='normalized dimensionless rates',
        scope='no labels in inference, 32 fixed sites, 9 samples each, local epe native pixels/step',
        variants='p agreement, o opponent, n normalization; center, random, winner are local anchors'))
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in (
        'prototypes/mt_local_4103.py','recover_mt_4103.py','prototypes/intervene_4103.py',
        'prototypes/mstd_compete_4102.py','prototypes/mstd_radial_4102.py','prototypes/mstd_speed_4102.py',
        'prototypes/mstd_support_4102.py','run_compete_4102.py','run_radial_4102.py','score_stage48_v01.py',
        'localize_4101.py','stage48_v01.py','airsim_depth_common_v01.py',
        'prototypes/neural_yaw_reliability_filter_audit_v01.py')])
    register(out,'comparison',[inputs.name,source.name,parent.name,reference.name],
             {p.relative_to(ROOT).as_posix():sha(p) for p in files},'python -B tools/run_mt_local_4103.py')
    print('registered',out.name)

if __name__=='__main__':
    main()
