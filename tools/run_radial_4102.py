"""4.10.2, same local evidence for all radial tuning controls."""
from airsim_depth_common_v01 import ROOT,Path,np,csv,load,sha,stamp,dump,register
from stage48_v01 import CASES,ROWS,FX
from score_stage48_v01 import stats,CASE_INDEX
from localize_4101 import write
from mstd_radial_4102 import populations,HEAD,YAW,SIGMA,decode,forward
import os

source=ROOT/'outputs/comparisons/airsim/20261226_164356_418446__road090__localize4101__v01'
pred=ROOT/'exports/20261223_190137_905395__stage48_metric3d_full__v01'
base=ROOT/'outputs/comparisons/airsim/20261223_214059_103783__road090__stage48__v01'

def main():
    files=[source/'samples.npz',pred/'full.npz',base/'continuous.csv']
    for p in files:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:raise ValueError(p)
    with np.load(files[0]) as f:d=dict(f)
    points=d['centers']
    np.testing.assert_array_equal(d['frame'],ROWS)
    with np.load(files[1]) as f:
        np.testing.assert_array_equal(f['rows'],ROWS)
        z=f['depth'][:,points[:,1],points[:,0]]
    with files[2].open(encoding='utf-8-sig') as f:
        ref=[r for r in csv.DictReader(f) if r['model']=='metric3d']
    if [(r['sequence'],int(r['frame'])) for r in ref]!=[(CASES[i],j) for i,j in ROWS]:
        raise ValueError('order')
    v0=np.array([float(r['vz']) for r in ref])
    np.testing.assert_allclose(d['yaw_metric'],[float(r['omega']) for r in ref],atol=1e-7)
    k=dict(fx_px=FX/4,fy_px=FX/4,cx_px=79.5,cy_px=23.5)
    features=dict(frame=d['frame'],head=HEAD,yaw=YAW)
    outputs={'frozen':(v0,d['yaw_metric'])}
    detail=[]
    for key in ('flow','ideal'):
        R,TR=[np.concatenate(x) for x in zip(*(populations(d['long_'+key][j:j+64],d['long_q'][j:j+64],points,k)
                                                  for j in range(0,len(ROWS),64)))]
        features[key+'_R']=R.astype('f4')
        features[key+'_TR']=TR.astype('f4')
        features[key+'_T']=TR[:,:,len(YAW)//2].astype('f4')
        for mode,curve in [('fixed',TR[:,len(HEAD)//2]),('joint',TR.max(1))]:
            name=key+'_'+mode
            w=decode(curve)
            idx=curve.argmax(1)
            h=TR[np.arange(len(w)),:,idx].argmax(1) if mode=='joint' else np.full(len(w),len(HEAD)//2)
            v=forward(d['short_'+key],d['short_q'],z,points,k,w,h)
            if not np.isfinite(v).all():raise ValueError('nonfinite velocity')
            outputs[name]=(v,w)
            runner=np.partition(curve,-2,axis=1)[:,-2]
            for t,(i,j) in enumerate(ROWS):
                detail.append(dict(model=name,sequence=CASES[i],frame=j,center_ms=26*j,ready_ms=26*j+416,
                    yaw=w[t],heading=HEAD[h[t]],vz_projection=v[t],vz_frozen=v0[t],yaw_frozen=d['yaw_metric'][t],
                    gt=d['omega_gt'][t],vz_gt=d['vz_gt'][t],offset=d['offset'][t],peak=curve[t].max(),
                    gap=curve[t].max()-runner[t],mass=curve[t].sum(),
                    span_bins=(curve[t]>=curve[t].max()/2).sum(),yaw_edge=abs(w[t])==6,heading_edge=abs(HEAD[h[t]])==8))
    gt=d['omega_gt']
    groups=dict(all=CASE_INDEX>=0,straight=np.isin(CASE_INDEX,[1,2,3,4]),mixed=np.isin(CASE_INDEX,[7,8,9,10]),
                pure=np.isin(CASE_INDEX,[5,6]),near33=np.isin(CASE_INDEX,[3,4,11])&(abs(d['offset']-33)<=1))
    groups.update({name:CASE_INDEX==i for i,name in enumerate(CASES)})
    table=[]
    gains=[]
    for name,(v,w) in outputs.items():
        for g,m in groups.items():
            row=stats(name,g,m,v,w,d['vz_gt'],gt,None)
            zero=m&(abs(gt)<.01)
            alarm=zero&(abs(w)>=.3)
            old=zero&(abs(d['yaw_metric'])>=.3)
            row.update(hits=int(((abs(gt)>=.01)&m&(w*np.sign(gt)>=.3)).sum()),removed=int((old&~alarm).sum()),added=int((~old&alarm).sum()))
            table.append(row)
        for speed,i in [(0,5),(10,7),(30,9)]:
            l,r=[w[CASE_INDEX==j].mean() for j in (i,i+1)]
            gains.append(dict(model=name,kmh=speed,left=l,right=r,gain=(r-l)/2))
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__radial4102__v01')
    out.mkdir(parents=True)
    write(out,'summary.csv',table)
    write(out,'gains.csv',gains)
    write(out,'centers.csv',detail)
    np.savez_compressed(out/'populations.npz',**features)
    dump(out/'config.json',dict(k=k,sigma_px_s=SIGMA,step_ms=104,readout='local parabola',numpy=np.__version__,
        ideal='static projection control only',speed='metric projection from short flow, auxiliary'))
    files.extend([Path(__file__),ROOT/'tools/prototypes/mstd_radial_4102.py',ROOT/'tools/score_stage48_v01.py',ROOT/'tools/localize_4101.py',ROOT/'tools/stage48_v01.py'])
    register(out,'comparison',[source.name,pred.name,base.name],{p.relative_to(ROOT).as_posix():sha(p) for p in files},
             'python -B tools/run_radial_4102.py | frozen vs fixed and multi-heading, no truth in flow model')
    print(out)

if __name__=='__main__':
    main()
