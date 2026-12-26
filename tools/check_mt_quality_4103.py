"""Tie audit and independent replay of quality-based local anchor selection."""
from run_mt_local_4103 import (ROOT,Path,np,csv,sha,load,stamp,dump,register,inputs,source,parent,reference,
                               CASES,ROWS,CASE_INDEX,stats,write,fixed,select,switches)
from prototypes.mt_local_4103 import readout,solve,GRID
from validate_mt_local_4103 import study

audit = ROOT/'experiments/validation/20261226_195959_631921__road090__mtlocal4103__v01'

def quality_pool(j):
    # Uniform baseline for no evidence or no unique valid winner.
    _,q,valid = solve(j)
    score = np.where(valid,q,0.)
    top = score.max(-1,keepdims=True)
    unique = (score==top).sum(-1)==1
    active = unique & (top[...,0]>.05)
    anchor = score.argmax(-1)
    weights = .05+np.exp(-.5*((GRID[anchor][...,None,:]-GRID)**2).sum(-1))
    weights[~active] = 1.
    weights /= weights.sum(-1,keepdims=True)
    u,r,mask = solve((j*weights[...,None]).sum(-2))
    return u*2/.104,r*mask,np.where(active,anchor,-1),weights

def main():
    paths = [inputs/'fields.npz',source/'samples.npz',parent/'centers.csv',study/'config.json',
             study/'centers.csv',audit/'checks.npz']
    for p in paths:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(paths[0]) as f:
        j = f['moments']
        np.testing.assert_array_equal(f['frame'],ROWS)
    with np.load(paths[1]) as f:
        d = dict(f)
    np.testing.assert_array_equal(d['frame'],ROWS)
    with paths[2].open() as f:
        ref = list(csv.DictReader(f))
    with paths[4].open() as f:
        hr = [r for r in csv.DictReader(f) if r['model']=='select_base']
    for rows in [ref,hr]:
        if [(r['sequence'],int(r['frame'])) for r in rows]!=[(CASES[i],j) for i,j in ROWS]:
            raise ValueError('order')
    v,w0,ws = [np.array([float(r[c]) for r in ref]) for c in ('vz','fixed_native','select_native')]
    ht = np.array([float(r['heading_gt']) for r in hr])
    k = load(paths[3])['k']
    gt,points = d['omega_gt'],d['centers']
    fast = np.isin(CASE_INDEX,[3,4])
    groups = dict(all=CASE_INDEX>=0,fast=fast,old79=fast&(abs(w0)>=.3),straight=np.isin(CASE_INDEX,[1,2,3,4]),
                  pure=np.isin(CASE_INDEX,[5,6]),mixed=np.isin(CASE_INDEX,[7,8,9,10]))
    groups.update({name:CASE_INDEX==i for i,name in enumerate(CASES)})
    for lo,hi in ((31,34),(36,41)):
        groups[f'fast_{lo}_{hi}'] = fast&(d['offset']>=lo)&(d['offset']<=hi)
    flow,q,a,weights = quality_pool(j)
    if not (q>0).all():
        raise ValueError('coverage')
    sub = solve(j)[1]
    raw,r,_ = readout(j,dict(agreement=sub),anchor=sub.argmax(-1))
    prior = fixed(raw,r,points,k)[0]
    with np.load(paths[5]) as f:
        np.testing.assert_array_equal(prior,f['q_yaw'])
    # Check order invariance of the tie handling by flipping both axes.
    u2,q2,a2,_ = quality_pool(j[:,:,::-1])
    np.testing.assert_allclose(u2,flow,atol=1e-8)
    np.testing.assert_allclose(q2,q,atol=1e-8)
    np.testing.assert_array_equal(np.where(a2<0,-1,8-a2),a)
    w,mass = fixed(flow,q,points,k)
    print('verified fixed',flush=True)
    ww,hh = select(flow,q,points,k)
    table,detail,quality,gains,events = [],[],[],[],[]
    for name,yaw,h in [('raw',prior,None),('fixed',w,None),('select',ww,hh)]:
        prev = w0 if h is None else ws
        if not np.isfinite(yaw).all():
            raise ValueError(name)
        for g,m in groups.items():
            row = stats(name,g,m,v,yaw,d['vz_gt'],gt,None)
            old = m&(abs(gt)<.01)&(abs(prev)>=.3)
            alarm = m&(abs(gt)<.01)&(abs(yaw)>=.3)
            valid = m&np.isfinite(ht)
            row.update(hits=int((m&(abs(gt)>=.01)&(yaw*np.sign(gt)>=.3)).sum()),
                       left=(alarm&(yaw<0)).sum(),removed=(old&~alarm).sum(),added=(~old&alarm).sum(),
                       head_mae=abs(h[valid]-ht[valid]).mean() if h is not None and valid.any() else '')
            table.append(row)
        for speed,i in [(0,5),(10,7),(30,9)]:
            l,r = [yaw[CASE_INDEX==j].mean() for j in (i,i+1)]
            gains.append(dict(model=name,kmh=speed,left=l,right=r,gain=(r-l)/2))
        for event in switches(name,yaw,gt):
            start = ROWS.index((12,event['frame']))
            b = yaw[start:start+event['n']]
            match = np.where(abs(b)>=.3,np.sign(b),0)==event['target']
            starts = np.flatnonzero(np.convolve(match.astype(int),np.ones(5),'valid')==5)
            event['five_ms'] = int(starts[0])*26 if len(starts) else 'miss'
            events.append(event)
        for n,(i,t) in enumerate(ROWS):
            detail.append(dict(model=name,sequence=CASES[i],frame=t,center_ms=t*26,ready_ms=t*26+416,
                               valid=1,reason='',yaw=yaw[n],heading=h[n] if h is not None else 0,
                               heading_gt=ht[n],gt=gt[n],offset=d['offset'][n],vz=v[n],vz_gt=d['vz_gt'][n]))
    error = np.linalg.norm(flow-d['long_ideal'],axis=-1)*.052
    valid = d['long_valid']
    bins = np.quantile(q[valid],[.25,.5,.75])
    for g,m in groups.items():
        masks = dict(clean=valid,edge=d['edge']&d['long_visible'],hidden=~d['long_visible'],
                     site4=np.broadcast_to(np.arange(32)==4,valid.shape))
        for b in range(4):
            masks['clean_q'+str(b+1)] = valid&(np.searchsorted(bins,q,side='left')==b)
        for subset,mask in masks.items():
            z = m[:,None]&mask
            if z.any():
                quality.append(dict(group=g,subset=subset,n=z.sum(),fallback=(a[z]<0).sum(),
                                    q_mean=q[z].mean(),mass50=np.median(mass[z]),epe=error[z].mean(),
                                    p95=np.percentile(error[z],95),over_p1=(error[z]>.1).mean()))
    out = ROOT/'experiments/validation'/(stamp()+'__road090__mtquality4103__v01')
    out.mkdir(parents=True)
    for name,data in [('summary',table),('centers',detail),('local',quality),('gains',gains),('switch',events)]:
        write(out,name+'.csv',data)
    np.savez_compressed(out/'quality.npz',frame=d['frame'],flow=flow,q=q,anchor=a,weights=weights,mass=mass)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,seed=None,cases=CASES,
        step_ms=26,wait_ms=416,tau_ms=104,units='yaw deg/s, heading deg, flow 160x48 px/s, local native pixels/step',
        policy='unique valid best q above floor else uniform, anchor -1 indicates fallback'))
    paths.extend([Path(__file__)]+[ROOT/'tools'/p for p in ('run_mt_local_4103.py','prototypes/mt_local_4103.py',
        'recover_mt_4103.py','prototypes/intervene_4103.py','prototypes/mstd_compete_4102.py',
        'prototypes/mstd_radial_4102.py','prototypes/mstd_speed_4102.py','prototypes/mstd_support_4102.py',
        'run_compete_4102.py','validate_mt_local_4103.py','score_stage48_v01.py','stage48_v01.py','localize_4101.py')])
    register(out,'validation',[inputs.name,source.name,parent.name,study.name,audit.name],
             {p.relative_to(ROOT).as_posix():sha(p) for p in paths},'python -B tools/check_mt_quality_4103.py')
    print(out)

if __name__=='__main__':
    main()
