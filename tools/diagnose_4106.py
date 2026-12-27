"""Offline 4.10.5 peer/energy counterfactuals. Never feed labels to deployment."""
from run_separate_4105 import (ROOT,Path,np,load,dump,sha,stamp,register,write,source,candidate,
    phase_run,BASE,CASES,ROWS,CASE_INDEX,route,xy,normalize,slow_support,fixed_parts,decode,integrate)
from run_time_split_4103 import labels,REGIONS,reset_readout,fixed
import csv
REF = ROOT/'outputs/comparisons/airsim/20261226_210554_605694__road090__separate4105__v01'
STARTS = [41,101,141,201]

def delays(y,target):
    ok = np.where(abs(y)>=.3,np.sign(y),0)==target
    def first(x):
        return int(np.argmax(x))*26 if x.any() else 'miss'
    return first(ok),first(np.convolve(ok.astype(int),np.ones(5),'valid')==5),int(ok.sum())

def hybrid(raw,probe,rows):
    """Change only the current segment, preserving all observed pre-transition drive."""
    out = integrate(raw,rows)
    for start,end in zip(STARTS,STARTS[1:]+[rows[-1,1]+1]):
        use = (rows[:,1]>=start)&(rows[:,1]<end)
        out[use] = integrate(np.where(use[:,None],probe,raw),rows)[use]
    return decode(out)

def main():
    files = [source/'samples.npz',candidate/'quality.npz',phase_run/'readouts.npz',
             BASE/'decisions.npz',REF/'readouts.npz',candidate/'config.json',candidate/'centers.csv']
    for path in files:
        if sha(path)!=load(path.parent/'checksums.json')[path.name]:
            raise ValueError(path)
    def read(path):
        with np.load(path) as f:
            np.testing.assert_array_equal(f['frame'],ROWS)
            return dict(f)
    d,e,p,b,r = map(read,files[:5])
    k = load(files[5])['k']
    with files[6].open() as stream:
        refs = [row for row in csv.DictReader(stream) if row['model']=='fixed']
    if [(row['sequence'],int(row['frame'])) for row in refs]!=[(CASES[i],t) for i,t in ROWS]:
        raise ValueError('heading order')
    heading = np.array([float(row['heading_gt']) for row in refs])
    points = xy[:,4]
    np.testing.assert_array_equal(d['centers'],points)
    flow = route((e['flow'],e['q']),(p['phase_long'],p['phase_q']),b['long_peer_pick'])[0]
    mass = normalize(slow_support(e['q'],e['flow']))
    np.testing.assert_array_equal(mass,r['long_energy_support'])
    ids = labels(points,k)
    events,stats,arrays = [],[],{}
    for i in (3,4,9,10,12):
        case = CASES[i]
        use = CASE_INDEX==i
        rows = np.asarray(ROWS)[use]
        t = rows[:,1]
        u,z,w = flow[use],d['long_ideal'][use],mass[use]
        truth,offset = d['omega_gt'][use],d['offset'][use]
        raw = fixed_parts(u,w,points,k)
        base = decode(integrate(raw,rows))
        np.testing.assert_allclose(base,r['peer_energy_yaw'][use],rtol=0,atol=1e-9)
        arrays[case+'_frame'] = rows
        arrays[case+'_gt'] = truth
        arrays[case+'_offset'] = offset
        def evaluate(name,y):
            arrays[case+'_'+name] = y
            groups = dict(all=t>=0,road31=(offset>=31)&(offset<=34),road36=(offset>=36)&(offset<=41))
            if i==12:
                for start,end,target in zip(STARTS,[100,140,200,225],[-1,0,1,0]):
                    m = (t>=start)&(t<end)
                    np.testing.assert_allclose(truth[m],target,atol=.01)
                    first,stable,hits = delays(y[m],target)
                    events.append(dict(model=name,start=start,n=m.sum(),first=first,stable=stable,
                                       correct=hits,mean=y[m].mean()))
                    groups['segment'+str(start)] = m
            for group,m in groups.items():
                if not m.any():
                    continue
                err = y[m]-truth[m]
                stats.append(dict(case=case,model=name,group=group,n=m.sum(),mae=abs(err).mean(),
                    bias=err.mean(),p95=np.percentile(abs(err),95),hits=(np.sign(truth[m])*y[m]>=.3).sum(),
                    alarms=((abs(truth[m])<.01)&(abs(y[m])>=.3)).sum()))
        evaluate('observed',base)
        evaluate('instant',decode(raw))
        if i==12:
            evaluate('reset',reset_readout(raw,rows,STARTS))
        if i in (3,4):
            continue
        for key,x in [('pose',u),('ideal_pose',z)]:
            probe = fixed(x,w,points,k,heading[use])
            evaluate(key,hybrid(raw,probe,rows) if i==12 else decode(integrate(probe,rows)))
        masks = dict(all=np.ones_like(w,bool),clean=d['long_valid'][use],
                     edge=d['edge'][use]&d['long_visible'][use],hidden=~d['long_visible'][use],
                     small=np.linalg.norm(z,axis=-1)*.052<=.25,phase=b['long_peer_pick'][use],
                     energy=~b['long_peer_pick'][use])
        masks.update({label:np.broadcast_to(ids==j,w.shape) for j,label in enumerate(REGIONS)})
        masks.update(ur_edge=masks['ur']&masks['edge'],ur_small=masks['ur']&masks['small'],
                     ur_small_edge=masks['ur']&masks['small']&masks['edge'])
        for group,mask in masks.items():
            for axis,components in [('x',[True,False]),('y',[False,True]),('xy',[True,True])]:
                probe = fixed_parts(np.where(mask[...,None]&components,z,u),w,points,k)
                evaluate(group+'_'+axis,hybrid(raw,probe,rows) if i==12 else decode(integrate(probe,rows)))
    out = ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__diagnose4106__v01')
    out.mkdir()
    write(out,'events.csv',events)
    write(out,'metrics.csv',stats)
    np.savez_compressed(out/'traces.npz',**arrays)
    dump(out/'config.json',dict(backend='numpy CPU '+np.__version__,seed=None,k=k,dt_ms=26,step_ms=104,
         future_ms=416,tau_ms=104,threshold=.3,stable_frames=5,units='deg/s; m; ms',
         starts=STARTS,mode='fixed energy mass, peer vectors, offline projected probes only'))
    parents = [p.parent.name for p in files[:5]]
    files += [Path(__file__)]+[ROOT/'tools'/x for x in ('run_separate_4105.py','run_time_split_4103.py',
        'prototypes/mt_dual_4104.py','prototypes/intervene_4103.py','prototypes/mstd_speed_4102.py',
        'prototypes/mstd_radial_4102.py','prototypes/mstd_support_4102.py','stage48_v01.py')]
    register(out,'comparison',parents,{p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/diagnose_4106.py | offline interventions, observed prehistory')
    print(out)

if __name__=='__main__':
    main()
