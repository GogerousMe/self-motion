"""AirSim virtual static point projection and frozen decoder interventions."""
from score_stage48_v01 import baseline,centers,estimate,CASE_INDEX
from stage48_v01 import CAP,RUN,DATA,ROWS,CASES,FX
from validate_airsim_capture import rotation
from airsim_depth_common_v01 import ROOT,np,csv,Path,register,sha,stamp,load,dump
import zipfile,json,io,cv2

def write(out,name,rows):
    with (out/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def geometry(folder):
    uv=(centers+.5)*4-.5
    rays=np.c_[np.ones(len(uv)),(uv-[319.5,95.5])/FX]
    output=[]
    with zipfile.ZipFile(folder/'capture.zip') as c:
        for case in CASES:
            root=CAP+'/'+case+'/'
            raw=json.loads(c.read(root+'rows.json'))
            pos=np.array([r['scene_pose']['position_ned_m'] for r in raw])
            R=np.array([rotation(r['scene_pose']['orientation_xyzw']) for r in raw])
            depths=np.stack([np.load(io.BytesIO(c.read(root+r['depth_path']))) for r in raw])
            # match nearest exact resized reference depths
            z=np.stack([cv2.resize(d,(160,48),interpolation=cv2.INTER_NEAREST_EXACT)[centers[:,1],centers[:,0]] for d in depths])
            for j in range(16,len(raw)-16):
                world=(rays*z[j,:,None])@R[j].T+pos[j]
                x,y=uv.astype(int).T
                tile=depths[j][y[:,None,None]+np.arange(-1,3)[None,:,None],x[:,None,None]+np.arange(-1,3)]
                np.testing.assert_equal(tile.shape,(32,4,4))
                np.testing.assert_array_equal(tile[:,2,2],z[j])
                edge=np.ptp(tile,axis=(1,2))>np.maximum(.1,z[j]*.05)
                values=[z[j],edge]
                for step in (1,4):
                    pts=[]
                    visible=np.ones(len(uv),bool)
                    for t in (j-step,j+step):
                        cam=(world-pos[t])@R[t]
                        proj=cam[:,1:]/cam[:,:1]*FX+[319.5,95.5]
                        u,v=np.rint(proj).astype(int).T
                        visible&=(cam[:,0]>0)&(u>=0)&(u<640)&(v>=0)&(v<192)
                        visible&=abs(depths[t,v.clip(0,191),u.clip(0,639)]-cam[:,0])<=np.maximum(.1,.05*cam[:,0])
                        pts.append(proj)
                    values.extend([(pts[1]-pts[0])/(8*.026*step),visible])
                output.append(values)
    return [np.stack(a) for a in zip(*output)]

def main():
    folder=ROOT/'exports'/DATA
    k,records,data=baseline(folder)
    z,edge,fs,vs,fl,vl=geometry(folder)
    np.testing.assert_array_equal(z,data['depth'])
    f48=ROOT/'outputs/comparisons/airsim/20261223_214059_103783__road090__stage48__v01'
    pred=ROOT/'exports/20261223_190137_905395__stage48_metric3d_full__v01'
    for p in [pred/'full.npz',f48/'continuous.csv']:
        if sha(p)!=load(p.parent/'checksums.json')[p.name]:raise ValueError(p)
    with np.load(pred/'full.npz') as f:
        np.testing.assert_array_equal(f['rows'],ROWS)
        predz=f['depth'][:,centers[:,1],centers[:,0]]
    with (f48/'continuous.csv').open(encoding='utf-8-sig') as f:
        ref=[r for r in csv.DictReader(f) if r['model']=='metric3d']
    gt=np.array([float(r['omega_gt']) for r in records])
    vz=np.array([float(r['vz_gt']) for r in records])
    groups=dict(all=gt==gt,straight=np.isin(CASE_INDEX,[1,2,3,4]),pure=np.isin(CASE_INDEX,[5,6]),
        mixed=np.isin(CASE_INDEX,[7,8,9,10]),near33=np.isin(CASE_INDEX,[3,4,11])&(abs(data['offset']-33)<=1))
    groups.update({case:CASE_INDEX==i for i,case in enumerate(CASES)})
    features=dict(frame=np.array(ROWS),centers=centers,offset=data['offset'],edge=edge,omega_gt=gt,vz_gt=vz)
    local=[]
    global_rows=[]
    for label,ideal,vis,dt,scale in [('short',fs,vs,.026,1),('long',fl,vl,.104,2)]:
        flow=data[label+'_flow']
        q=data[label+'_q']
        valid=(q>0)&vis&~edge&(z<65504)
        delta=(flow-ideal)*dt/scale
        mag=np.linalg.norm(ideal,axis=-1)*dt/scale
        epe=np.linalg.norm(delta,axis=-1)
        def desc(name,mask):
            n=int(mask.sum())
            if n:
                local.append(dict(branch=label,group=name,n=n,mean_epe=epe[mask].mean(),p95=np.percentile(epe[mask],95),
                    dx=delta[:,:,0][mask].mean(),dy=delta[:,:,1][mask].mean(),mean_target=mag[mask].mean(),
                    within025=(epe[mask]<=.025).mean()))
        for key,mask in groups.items():
            desc(key,valid&mask[:,None])
        desc('edge',edge&vis&(q>0))
        desc('saturated_depth',(z>=65504)&(q>0))
        desc('inconsistent_or_out',~vis&(q>0))
        desc('zero',valid&(mag<1e-7))
        bins=[1e-7,.025,.05,.1,.25,.5,1,3,np.inf]
        for a,b in zip(bins,bins[1:]):
            desc(f'{a}-{b}',valid&(mag>=a)&(mag<b))
        for key,val in dict(flow=flow,ideal=ideal,q=q,visible=vis,valid=valid,epe=epe).items():
            features[label+'_'+key]=val
        if label=='short':continue
        def test(name,obs,weight,depth):
            fit=estimate(obs,weight,centers,k,depth,dt,meters_per_unit=1.)
            w=fit['omega_deg_s']
            if not np.isfinite(w).all():raise ValueError(name)
            features['yaw_'+name]=w
            if name=='metric':
                np.testing.assert_allclose(w,[float(r['omega']) for r in ref],atol=1e-7)
            if name=='reference':
                np.testing.assert_allclose(w,[float(r['omega']) for r in records],atol=1e-7)
            for group,mask in groups.items():
                zero=mask&(abs(gt)<.01)
                turn=mask&~zero
                global_rows.append(dict(model=name,group=group,n=int(mask.sum()),mae=abs(w[mask]-gt[mask]).mean(),
                    mean=w[mask].mean(),zero_n=zero.sum(),alarms=(abs(w[zero])>=.3).sum(),
                    turn_n=turn.sum(),hits=(w[turn]*np.sign(gt[turn])>=.3).sum()))
        for key,d in [('metric',predz),('reference',z)]:
            test(key,flow,q,d)
            test(key+'_ideal',ideal,q,d)
            test(key+'_uniform',(flow),(q>0).astype(float),d)
            for axis in (0,1):
                tmp=flow.copy()
                tmp[:,:,axis]=ideal[:,:,axis]
                test(key+'_ideal_'+'xy'[axis],tmp,q,d)
        for region,mask in [('top',centers[:,1]<24),('bottom',centers[:,1]>=24),('left',centers[:,0]<80),('right',centers[:,0]>=80)]:
            test('metric_without_'+region,flow,q*(~mask),predz)
    out=ROOT/'outputs/comparisons/airsim'/(stamp()+'__road090__localize4101__v01')
    out.mkdir(parents=True)
    write(out,'local.csv',local)
    write(out,'interventions.csv',global_rows)
    np.savez_compressed(out/'samples.npz',**features)
    dump(out/'config.json',dict(cases=CASES,units='EPE in branch pixels per step, flow and ideal in 160-grid px/s',
        visibility='both endpoint depths within max(0.1 m, 5%), center 4x4 depth range same limit',
        scope='local uses filtered sites, interventions use all original q support; ideal uses virtual static projections'))
    files=[folder/'capture.zip',folder/'results.zip',pred/'full.npz',f48/'continuous.csv',Path(__file__),
        ROOT/'tools/score_stage48_v01.py',ROOT/'tools/prototypes/planar_motion_v01.py',ROOT/'tools/validate_airsim_capture.py']
    register(out,'comparison',[CAP,RUN,pred.name,f48.name],{p.relative_to(ROOT).as_posix():sha(p) for p in files},'python -B tools/localize_4101.py')
    print(out)
if __name__=='__main__':
    main()
