"""4.10.3 phase 3. Paired offline diagnostics, no changes to deployment models."""
from airsim_depth_common_v01 import ROOT,Path,np,csv,sha,load,stamp,dump,register
from run_radial_4102 import source,CASES,ROWS,CASE_INDEX,stats,write
from run_compete_4102 import switches
from prototypes.intervene_4103 import fixed_parts,labels,REGIONS,slow_support,integrate,decode
from prototypes.mstd_radial_4102 import normalize,geometry,YAW,SIGMA
from prototypes.mstd_compete_4102 import regions,pool,competition,profile,HEAD

candidate = ROOT/'experiments/validation/20261226_200157_113241__road090__mtquality4103__v01'
baseline = ROOT/'outputs/comparisons/airsim/20261226_175555_947176__road090__intervene4103__v01'

def fixed(flow,mass,points,k,heading=None):
    if heading is None:
        return fixed_parts(flow,mass,points,k)
    # Offline camera-relative heading only. Undefined headings fall back to center.
    rot,radial = geometry(points,k)
    idx = np.abs(HEAD-np.nan_to_num(heading)[:,None]).argmin(1)
    unit = radial[idx]/np.linalg.norm(radial[idx],axis=-1,keepdims=True)
    x,y = unit[:,None,:,0],unit[:,None,:,1]
    delta = flow[:,None]-YAW[None,:,None,None]*rot
    u,v = delta[...,0],delta[...,1]
    loss = (x*v-y*u)**2+np.minimum(x*u+y*v,0)**2
    return (np.exp(-.5*loss/SIGMA**2)*mass[:,None]).sum(-1)

def reset_readout(curve,rows,starts):
    rows = np.asarray(rows).copy()
    rows[:,0] += (1+rows[:,0].max())*np.isin(rows[:,1],starts).cumsum()
    return decode(integrate(curve,rows))

def projected_switch(observed,ideal,rows,starts):
    # Keep actual history exactly through the last frame before each transition.
    out = observed.copy()
    for start,stop in zip(starts,starts[1:]+[rows[-1][1]+1]):
        m = (rows[:,1]>=start)&(rows[:,1]<stop)
        hybrid = np.where(m[:,None],ideal,observed)
        out[m] = integrate(hybrid,rows)[m]
    return decode(out)

def main():
    files = [source/'samples.npz',candidate/'quality.npz',candidate/'config.json',
             candidate/'centers.csv',baseline/'centers.csv']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(files[0]) as f, np.load(files[1]) as b:
        d = dict(f)
        mt = dict(b)
    for a in [d,mt]:
        np.testing.assert_array_equal(a['frame'],ROWS)
    with files[3].open() as f:
        refs = {}
        for r in csv.DictReader(f):
            refs.setdefault(r['model'],[]).append(r)
    with files[4].open() as f:
        refs['base'] = list(csv.DictReader(f))
    for rows in refs.values():
        if [(r['sequence'],int(r['frame'])) for r in rows]!=[(CASES[i],j) for i,j in ROWS]:
            raise ValueError('order')
    v,heading = [np.array([float(r[c]) for r in refs['fixed']]) for c in ('vz','heading_gt')]
    gt,points = d['omega_gt'],d['centers']
    np.testing.assert_array_equal(gt,[float(r['gt']) for r in refs['fixed']])
    k = load(files[2])['k']
    orig,ideal,flow = d['long_flow'],d['long_ideal'],mt['flow']
    oldmass = normalize(slow_support(d['long_q'],orig))
    mass = mt['mass']
    np.testing.assert_allclose(mass,normalize(slow_support(mt['q'],flow)))
    fast = np.isin(CASE_INDEX,[3,4])
    sw = CASE_INDEX==12
    frames = d['frame'][:,1]
    groups = dict(all=CASE_INDEX>=0,fast=fast,straight=np.isin(CASE_INDEX,[1,2,3,4]),
                  pure=np.isin(CASE_INDEX,[5,6]),mixed=np.isin(CASE_INDEX,[7,8,9,10]),
                  zero1=sw&(frames>=101)&(frames<=139),core=sw&(frames>=117)&(frames<=123),
                  zero2=sw&(frames>=201),left30_31_34=(CASE_INDEX==9)&(d['offset']>=31)&(d['offset']<=34),
                  left30_36_41=(CASE_INDEX==9)&(d['offset']>=36)&(d['offset']<=41))
    groups.update({case:CASE_INDEX==i for i,case in enumerate(CASES)})
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__timesplit4103__v01')
    print(out,flush=True)
    arrays = dict(frame=d['frame'],yaw_grid=YAW,gt=gt,offset=d['offset'])
    outputs,events,table,local,gains = {},[],[],[],[]
    def evaluate(name,w):
        if not np.isfinite(w).all():
            raise ValueError(name)
        outputs[name] = w
        for g,m in groups.items():
            r = stats(name,g,m,v,w,d['vz_gt'],gt,None)
            r.update(hits=int((m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)).sum()),yaw_mean=w[m].mean(),
                     left=int((m&(abs(gt)<.01)&(w<=-.3)).sum()),std=np.std((w-gt)[m]))
            table.append(r)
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
    def pair(name,x,m,ht=None):
        curve = np.concatenate([fixed(x[t:t+64],m[t:t+64],points,k,None if ht is None else ht[t:t+64])
                                for t in range(0,len(x),64)])
        arrays[name] = curve.astype('f4')
        evaluate(name+'_now',decode(curve))
        evaluate(name+'_acc',decode(integrate(curve,ROWS)))
        return curve
    pair('base',orig,oldmass)
    pair('flow_only',flow,oldmass)
    pair('mass_only',orig,mass)
    actual = pair('mt',flow,mass)
    oracle = pair('ideal',ideal,mass)
    pair('mt_pose',flow,mass,heading)
    pair('ideal_pose',ideal,mass,heading)
    valid = d['long_valid']
    mag = np.linalg.norm(ideal,axis=-1)*.052
    masks = dict(clean=valid,edge=d['edge']&d['long_visible'],hidden=~d['long_visible'],
                 clean_small=valid&(mag<=.25),clean_mid=valid&(mag>.25)&(mag<1),clean_large=valid&(mag>=1),
                 small=mag<=.25,mid=(mag>.25)&(mag<1),large=mag>=1,all=np.ones_like(valid))
    ids = labels(points,k)
    for i,label in enumerate(REGIONS):
        masks[label] = np.broadcast_to(ids==i,valid.shape)
    for label,mask in masks.items():
        if label!='all':
            pair('ideal_'+label,np.where(mask[...,None],ideal,flow),mass)
        if label in ('all','clean','edge','small'):
            for i,c in enumerate(('x','y')):
                x = flow.copy()
                x[:,:,i] = np.where(mask,ideal[:,:,i],flow[:,:,i])
                pair('ideal_'+label+'_'+c,x,mass)
        for key,x,m in [('base',orig,oldmass),('mt',flow,mass)]:
            error = (x-ideal)*.052
            for g,which in groups.items():
                z = which[:,None]&mask
                if not z.any():
                    continue
                e = error[z]
                local.append(dict(input=key,group=g,mask=label,n=len(e),mass=m[z].sum()/which.sum(),
                                  x_bias=e[:,0].mean(),y_bias=e[:,1].mean(),x_mae=abs(e[:,0]).mean(),
                                  y_mae=abs(e[:,1]).mean(),epe=np.linalg.norm(e,axis=-1).mean(),
                                  weighted_epe=np.average(np.linalg.norm(e,axis=-1),weights=m[z])))
    # Reset and replacement are time-labelled diagnostics, never deployment inputs.
    starts = [r['frame'] for r in switches('mt',outputs['mt_acc'],gt)]
    if starts!=[41,101,141,201]:
        raise ValueError(starts)
    for name,diagnostic in [('reset',reset_readout(actual[sw],d['frame'][sw],starts)),
                            ('ideal_after',projected_switch(actual[sw],oracle[sw],d['frame'][sw],starts))]:
        w = outputs['mt_acc'].copy()
        w[sw] = diagnostic
        evaluate(name,w)
    for name,x,q in [('base',orig,d['long_q']),('mt',flow,mt['q'])]:
        now,acc = [],[]
        for i in range(len(CASES)):
            m = CASE_INDEX==i
            rows = d['frame'][m]
            support,r,tr = regions(x[m],q[m],points,k)
            rotation,full = pool(support,r,tr,False)
            penalty = competition(support,rotation,tr,full)
            now.append(decode(profile(full,'select',penalty)[0]))
            acc.append(decode(profile(integrate(full,rows),'select',integrate(penalty,rows))[0]))
        evaluate(name+'_select_now',np.concatenate(now))
        evaluate(name+'_select_acc',np.concatenate(acc))
        print(name,'paired',flush=True)
    for name,key,col in [('mt_acc','fixed','yaw'),('mt_select_acc','select','yaw'),
                         ('base_acc','base','fixed_native'),('base_select_acc','base','select_native')]:
        np.testing.assert_allclose(outputs[name],[float(r[col]) for r in refs[key]],atol=1e-7,rtol=0)
    detail = [dict(sequence=CASES[i],frame=j,center_ms=j*26,ready_ms=j*26+416,valid=1,reason='',
                   gt=gt[n],heading_gt=heading[n],offset=d['offset'][n],vz=v[n],vz_gt=d['vz_gt'][n],
                   **{key:w[n] for key,w in outputs.items()}) for n,(i,j) in enumerate(ROWS)]
    out.mkdir(parents=True)
    for key,rows in [('summary',table),('centers',detail),('switch',events),('gains',gains),('local',local)]:
        write(out,key+'.csv',rows)
    np.savez_compressed(out/'curves.npz',**arrays)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,seed=None,step_ms=26,
         wait_ms=416,interval_ms=104,tau_ms=104,cases=CASES,units='yaw deg/s, vz m/s, local native px/104ms',
         reset_frames=starts,scale_bins=[.25,1],scope='diagnostics only, fixed MT mass in oracle probes',
         curves='instantaneous fixed-heading scores; heading from pose only in pose controls'))
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in ('run_radial_4102.py','run_compete_4102.py',
        'prototypes/intervene_4103.py','prototypes/mstd_compete_4102.py','prototypes/mstd_radial_4102.py',
        'prototypes/mstd_support_4102.py','prototypes/mstd_speed_4102.py','score_stage48_v01.py',
        'stage48_v01.py','localize_4101.py','airsim_depth_common_v01.py')])
    register(out,'comparison',[source.name,candidate.name,baseline.name],
             {p.relative_to(ROOT).as_posix():sha(p) for p in files},'python -B tools/run_time_split_4103.py')
    print('registered',out.name)

if __name__=='__main__':
    main()
