"""Offline audit of phase readout and motion/mass effects, no tuned fusion."""
from score_phase_4103 import (ROOT,Path,np,csv,sha,load,stamp,dump,register,source,candidate,recording,
                              CASES,ROWS,CASE_INDEX,stats,write,drive,integrate,decode,switches)
from prototypes.v1_phase_4103 import constraints
from prototypes.mstd_radial_4102 import normalize
from prototypes.mstd_speed_4102 import slow_support

study = ROOT/'outputs/comparisons/airsim/20261226_203350_186373__road090__phase4103__v01'

def main():
    files = [source/'samples.npz',candidate/'quality.npz',study/'readouts.npz',study/'config.json']
    files.extend(recording/(case+'.npz') for case in CASES)
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:
            raise ValueError(p)
    with np.load(files[0]) as f,np.load(files[1]) as b,np.load(files[2]) as h:
        d,mt,a = dict(f),dict(b),dict(h)
    for x in (d,mt,a):
        np.testing.assert_array_equal(x['frame'],ROWS)
    k = load(files[3])['k']
    audit = []
    for i,path in enumerate(files[4:]):
        with np.load(path) as f:
            for b,step in [('long',4),('short',1)]:
                # Recompute moments from recorded quadrature channels (compressed precision).
                z = f[b+'_response'].astype(complex)
                j,p,w = constraints(z,step,f['center_index'])
                err = abs(j-f[b+'_moments'])
                if not np.isfinite(err).all() or err.max()>1e-4:
                    raise ValueError((path,b,err.max()))
                audit.append(dict(case=CASES[i],branch=b,max_delta=err.max(),mean_delta=err.mean()))
    gt = d['omega_gt']
    mag = np.linalg.norm(d['long_ideal'],axis=-1)*.052
    e,p = mt['flow'],a['phase_long']
    em,pm = a['energy_mass'],a['phase_mass']
    fast = np.isin(CASE_INDEX,[3,4])
    groups = dict(all=CASE_INDEX>=0,fast=fast,mixed=np.isin(CASE_INDEX,[7,8,9,10]),pure=np.isin(CASE_INDEX,[5,6]),
                  zero1=(CASE_INDEX==12)&(d['frame'][:,1]>=101)&(d['frame'][:,1]<=139))
    groups.update({name:CASE_INDEX==i for i,name in enumerate(CASES)})
    masks = dict(small=mag<=.25,mid=(mag>.25)&(mag<1),large=mag>=1,
                 edge_small=d['edge']&d['long_visible']&(mag<=.25),clean_small=d['long_valid']&(mag<=.25))
    masses = []
    for key,weight,obs in [('energy',em,e),('phase',pm,p)]:
        err = np.linalg.norm(obs-d['long_ideal'],axis=-1)*.052
        for g,m in groups.items():
            for label,mask in masks.items():
                z = m[:,None]&mask
                if not z.any() or weight[z].sum()==0:
                    continue
                masses.append(dict(model=key,group=g,subset=label,sites=z.sum(),
                                   mass=weight[z].sum()/m.sum(),weighted_epe=np.average(err[z],weights=weight[z])))
    variants = dict(energy=(e,em),phase=(p,pm),locked=(p,em),mass_only=(e,pm),
                    phase_old_q=(p,normalize(slow_support(mt['q'],p))),
                    phase_old_speed=(p,normalize(slow_support(a['phase_q'],e))))
    for label,mask in masks.items():
        variants['oracle_mask_'+label] = (np.where(mask[...,None],p,e),em)
    events,table = [],[]
    outputs = dict(frame=d['frame'],gt=gt)
    for name,(flow,weight) in variants.items():
        raw = np.concatenate([drive(flow[j:j+64],weight[j:j+64],d['centers'],k) for j in range(0,len(gt),64)])
        w = decode(integrate(raw,d['frame']))
        if name in ('energy','phase','locked'):
            key = 'held_xy' if name=='locked' else name
            np.testing.assert_allclose(w,a[key+'_yaw'],atol=1e-7,rtol=0)
        outputs[name] = w
        for g,m in groups.items():
            row = stats(name,g,m,a['energy_vz'],w,d['vz_gt'],gt,None)
            row.update(hits=(m&(abs(gt)>=.01)&(w*np.sign(gt)>=.3)).sum())
            table.append(row)
        for event in switches(name,w,gt):
            start = ROWS.index((12,event['frame']))
            b = w[start:start+event['n']]
            match = np.where(abs(b)>=.3,np.sign(b),0)==event['target']
            starts = np.flatnonzero(np.convolve(match.astype(int),np.ones(5),'valid')==5)
            event['five_ms'] = int(starts[0])*26 if len(starts) else 'miss'
            events.append(event)
    out = ROOT/'experiments/validation'/(stamp()+'__road090__phasecheck4103__v01')
    out.mkdir(parents=True)
    for key,data in [('summary',table),('mass',masses),('switch',events),('replay',audit)]:
        write(out,key+'.csv',data)
    np.savez_compressed(out/'yaw.npz',**outputs)
    dump(out/'config.json',dict(k=k,backend='numpy CPU',numpy=np.__version__,seed=None,cases=CASES,
        step_ms=26,interval_ms=104,tau_ms=104,wait_ms=416,units='yaw deg/s, EPE native px/step',
        scope='yaw diagnostics only; energy Vz for all; oracle_mask uses GT magnitude and is not deployable'))
    files.extend([Path(__file__)]+[ROOT/'tools'/p for p in ('score_phase_4103.py','prototypes/v1_phase_4103.py',
        'prototypes/intervene_4103.py','prototypes/mstd_radial_4102.py','prototypes/mstd_support_4102.py',
        'prototypes/mstd_speed_4102.py','score_stage48_v01.py','stage48_v01.py','run_compete_4102.py')])
    register(out,'validation',[source.name,candidate.name,study.name,recording.name],
             {p.relative_to(ROOT).as_posix():sha(p) for p in files},'python -B tools/check_phase_4103.py')
    print(out)

if __name__=='__main__':
    main()
