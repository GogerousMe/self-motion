"""Offline diagnostic only. Pose-derived flows must never enter live inference."""
import argparse
import zipfile
from airsim_depth_common_v01 import CASES,DT,Path,sha,load,dump,fit,np,stamp

METHODS=('A_v1_ref','B_ideal_ref','C_ideal_pi3','D_v1_pi3','E_reproject_ref','F_reproject_pi3')


def geometry(xy,k,z,positions,rotations):
    # AirSim camera coordinates are forward, right, down. Row vectors.
    focal=np.array([k['fx_px'],k['fy_px']])
    origin=np.array([k['cx_px'],k['cy_px']])
    pts=z[:,None]*np.column_stack((np.ones(len(z)),(xy-origin)/focal))
    prev,cur,nxt=rotations
    step=(positions[2]-positions[0])@cur/2
    # Central difference of the 3D point in the camera frame, then differentiate projection.
    velocity=-step+pts@cur.T@(nxt-prev)/2
    flow=(velocity[:,1:]-velocity[:,:1]*pts[:,1:]/z[:,None])*focal/z[:,None]
    def projected(i):
        p=(pts@cur.T+positions[1]-positions[i])@rotations[i]
        if np.any(p[:,0]<=0):
            raise ValueError('point behind camera')
        return origin+focal*p[:,1:]/p[:,:1]
    return flow,(projected(2)-projected(0))/2


def run(root,out,check=False):
    meta=load(root/'manifest.json')
    for name,h in meta['files'].items():
        if sha(root/name)!=h:
            raise ValueError(name)
    if meta['cases']!=list(CASES) or meta['dt_s']!=DT:
        raise ValueError('case or time mismatch')
    with np.load(root/'inputs.npz',allow_pickle=False) as f:
        data=dict(f)
    xy=data['xy']
    fields=data['fields']
    if fields.shape!=(480,32,4) or not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError('incomplete inputs')
    if np.any(data['ref']<=0) or np.any(fields[:,:,3]<=0):
        raise ValueError('invalid depth')
    print('Verified six cases, 480 windows, 32 locations')
    if check:
        return
    k=meta['intrinsics']
    rows=[]
    flows=[]
    for i,field in enumerate(fields):
        c,j=divmod(i,80)
        t=j+16
        z=data['ref'][i]
        u,e=geometry(xy,k,z,data['pos'][c,t-1:t+2],data['rot'][c,t-1:t+2])
        flows.append([u,e])
        q=field[:,2]
        d=field[:,3]
        pairs=((field[:,:2],z),(u,z),(u,d),(field[:,:2],d),(e,z),(e,d))
        estimates=[fit(v,q,xy,k,1/depth) for v,depth in pairs]
        if None in estimates or not np.isfinite(estimates).all():
            raise ValueError(f'invalid fit {i}')
        rows.append([c,t+4,t,data['gt'][i],*estimates])
    arr=np.array(rows)
    np.testing.assert_allclose(arr[:,[4,7]],data['baseline'],rtol=0,atol=1e-7)
    scores={}
    for name,indices in list(zip(CASES,[[i] for i in range(6)]))+[('pure',[2,3]),('mixed',[4,5])]:
        sub=arr[np.isin(arr[:,0],indices)]
        gt=sub[:,3]
        scores[name]={}
        for j,method in enumerate(METHODS):
            y=sub[:,4+j]
            err=abs(y-gt)
            scores[name][method]=dict(n=len(gt),mae=float(err.mean()),p95=float(np.percentile(err,95)),
                false=int(((abs(gt)<.01)&(abs(y)>=.3)).sum()) if max(abs(gt))<.01 else None,
                sign=int((y*gt>0).sum()) if min(abs(gt))>.01 else None)
        print(name,[(m,round(s['mae'],5),s['false'],s['sign']) for m,s in scores[name].items()])
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'summary.json',scores)
    np.savetxt(out/'endpoints.csv',arr,delimiter=',',comments='',header='case_id,response_frame,center_frame,gt_deg_s,'+','.join(METHODS),fmt=['%d']*3+['%.12g']*7)
    np.savez_compressed(out/'geometry.npz',flow_px_frame=np.array(flows),xy=xy,methods=['ideal','reprojection'])
    dump(out/'run.json',dict(numpy=np.__version__,manifest_sha256=sha(root/'manifest.json'),**meta))
    files=['summary.json','endpoints.csv','geometry.npz','run.json']
    with zipfile.ZipFile(out/'ideal_results.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(out/name,name)
    print(out/'ideal_results.zip')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--out',type=Path,default=Path('results_'+stamp()))
    args=p.parse_args()
    run(Path(__file__).resolve().parent,args.out,args.check)
