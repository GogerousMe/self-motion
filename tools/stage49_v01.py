"""4.9 road090 system benchmark. Camera right/down/forward. No reference depth."""
import argparse, csv, io, itertools, json, os, sys, time, zipfile
from pathlib import Path
import cv2 as cv
import numpy as np
from stage48_v01 import CAP,RUN,DATA,HASH,RESULT,FX,MODELS,ROWS,CASES,SMOKE
from continuous_air_common_v01 import ROOT,artifact,stamp,sha,dump,load
from planar_motion_v01 import estimate

W=ROOT/'cache/stage49'
POINTS=np.array([[x,y] for y in (10,19,28,37) for x in (12,31,51,70,89,108,128,147)])
NAMES=['zero','mstd','lk','farneback','sea_raft_m','dpflow','waft','hybrid','color']
clock=time.perf_counter

def check(v,msg):
    if not v:
        raise ValueError(msg)

def neural(name):
    import torch
    check(torch.cuda.is_available(),'CUDA required')
    if name=='waft':
        repo=W/'WAFT'
        sys.path.insert(0,str(repo))
        from model import fetch_model
        from inference_tools import InferenceWrapper
        cfg=repo/'config/tar-c-t-kitti.json'
        args=argparse.Namespace(**load(cfg))
        args.ckpt=str(W/'tar-c-t-kitti.pth')
        args.cfg=str(cfg)
        net=fetch_model(args)
        net.load_state_dict(torch.load(args.ckpt,map_location='cpu',weights_only=True),strict=True)
        net=InferenceWrapper(net.cuda().eval(),scale=0,train_size=args.image_size,pad_to_train_size=False,tiling=False)
    else:
        import ptlflow
        path=W/(name+'.ckpt')
        check(sha(path).startswith({'sea_raft_m':'e51f7603','dpflow':'4e97eac6'}[name]),'unexpected checkpoint')
        net=ptlflow.get_model(name,ckpt_path=str(path)).cuda().eval()
    @torch.inference_mode()
    def flow(a,b):
        x=torch.from_numpy(np.stack([a,b])).permute(0,3,1,2).float().cuda()
        if name=='waft':
            x=x.flip(1)
            y=net.calc_flow(x[:1],x[1:])['flow'][-1][0]
        else:
            y=net({'images':x[None]/255.})['flows'][0,0]
        check(tuple(y.shape)==(2,192,640),'unexpected flow geometry')
        return y.permute(1,2,0).float().cpu().numpy()
    return flow

def velocity(p,f,z):
    # Image interaction matrix. Unknowns: lateral speed, forward speed, right-positive yaw.
    x,y=((p-[319.5,95.5])/FX).T
    d=1/z.astype(float)
    A=np.stack([np.stack([-d,x*d,-(1+x*x)],1),np.stack([0*d,y*d,-x*y],1)],1)
    b=f/FX
    w=np.ones((len(p),1,1))
    for _ in range(5):
        v,_,rank,_=np.linalg.lstsq((A*w).reshape(-1,3),(b*w[:,:,0]).ravel(),rcond=None)
        if rank<3:
            return np.nan,np.nan
        residual=np.linalg.norm(A@v-b,axis=1)*FX
        w=np.sqrt(np.minimum(1.,2./np.maximum(1.e-9,residual)))[:,None,None]
    return v[1],np.degrees(v[2])

def predict(name,images,z,net):
    a,m,b=images
    if net is None:
        a,m,b=[cv.cvtColor(im,cv.COLOR_BGR2GRAY) for im in images]
    if name=='lk':
        p=cv.goodFeaturesToTrack(m,1200,.005,5)
        if p is None:
            return np.nan,np.nan
        p=p.reshape(-1,2)
        def track(t):
            q,ok,_=cv.calcOpticalFlowPyrLK(m,t,p,None,winSize=(21,21),maxLevel=3)
            q[ok.ravel()==0]=np.nan
            return q
    else:
        p=np.mgrid[4:192:8,4:640:8][::-1].reshape(2,-1).T.copy()
        def track(t):
            f=net(m,t) if net else cv.calcOpticalFlowFarneback(m,t,None,.5,4,21,4,7,1.5,0)
            return p+f[p[:,1],p[:,0]]
    l,r=track(a),track(b)
    ok=((np.minimum(l,r)>=0)&(np.maximum(l,r)<[640,192])).all(1)
    if ok.sum()<12:
        return np.nan,np.nan
    q=p[ok]
    uv=((q+.5)/4-.5).astype(np.float32)
    depth=cv.remap(z,uv[:,None,:],None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).ravel()
    return velocity(q,(r[ok]-l[ok])/.104,depth)

def odometry(name,images,depths):
    import open3d as o
    od=o.pipelines.odometry
    intr=o.camera.PinholeCameraIntrinsic(640,192,FX,FX,319.5,95.5)
    def rgbd(im,z):
        return o.geometry.RGBDImage.create_from_color_and_depth(
            o.geometry.Image(cv.cvtColor(im,cv.COLOR_BGR2RGB)),
            o.geometry.Image(cv.resize(z,(640,192)).astype(np.float32)),depth_scale=1.,depth_trunc=100.)
    jac=od.RGBDOdometryJacobianFromHybridTerm() if name=='hybrid' else od.RGBDOdometryJacobianFromColorTerm()
    opt=od.OdometryOption()
    opt.depth_max=100.
    opt.depth_diff_max=1.
    ok,T,_=od.compute_rgbd_odometry(rgbd(images[0],depths[0]),rgbd(images[2],depths[1]),intr,np.eye(4),jac,opt)
    if not ok or not np.isfinite(T).all():
        return np.nan,np.nan
    R=T[:3,:3].T
    rot=cv.Rodrigues(R)[0]
    midpoint=cv.Rodrigues(-rot/2)[0]@(-R@T[:3,3])
    return midpoint[2]/.104,np.degrees(np.arctan2(R[0,2],R[2,2]))/.104

def metrics(rows):
    def col(key):
        return np.array([r[key] for r in rows])
    v,w,vt,wt=map(col,['vz','omega','vz_gt','omega_gt'])
    valid=np.isfinite(v)&np.isfinite(w)
    zero=valid&(abs(wt)<.01)
    turn=valid&~zero
    alarm=zero&(abs(w)>=.3)
    m=dict(n=len(rows),valid=int(valid.sum()),coverage=valid.mean(),straight_n=int(zero.sum()),
           alarms=int(alarm.sum()),alarm_rate=alarm.sum()/zero.sum() if zero.any() else None,
           turn_n=int(turn.sum()),direction=((w*wt)[turn]>0).mean() if turn.any() else None)
    if valid.any():
        for k,e in [('vz',v-vt),('omega',w-wt)]:
            m[k+'_mae']=abs(e[valid]).mean()
            m[k+'_p95']=np.percentile(abs(e[valid]),95)
        for k in ['compute_ms','wait_ms','service_ms','isolated_ms','queue_ms']:
            m[k+'_p50'],m[k+'_p95']=np.percentile(col(k)[valid],[50,95])
    return m

def summarize(rows):
    out={}
    for label,names in [('all',CASES),('straight',CASES[1:5]),('mixed',CASES[7:11])]+[(n,[n]) for n in CASES]:
        seq=[r for r in rows if r['sequence'] in names]
        if seq:
            out[label]=metrics(seq)
    for name,edges in [('start_stop',[(90,1,15/3.6),(230,-1,15/3.6)]),
                       ('switch',[(40,-1,-.5),(100,1,-.5),(140,1,.5),(200,-1,.5)])]:
        seq=[r for r in rows if r['sequence']==name]
        if len(seq)<40:
            continue
        key='vz' if name=='start_stop' else 'omega'
        for j,sign,threshold in edges:
            vals=[sign*(r[key]-threshold) for r in seq]
            hits=[r for i,r in enumerate(seq) if abs(r['frame']-j)<=20 and i>0 and i+3<=len(seq)
                  and vals[i-1]<0 and all(v>=0 for v in vals[i:i+3])]
            event=dict(frame=j,crossings=len(hits))
            if hits:
                h=min(hits,key=lambda r:abs(r['frame']-j))
                event.update(offset_ms=(h['frame']-j)*26,arrival_offset_ms=(h['frame']-j)*26+h['wait_ms'])
            out[name].setdefault('transitions',[]).append(event)
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','full'])
    parser.add_argument('models',nargs='+',choices=NAMES)
    parser.add_argument('--depth',type=Path)
    args=parser.parse_args()
    cv.setNumThreads(1)
    folder=ROOT/'exports'/DATA
    app=Path(sys.argv[0]).resolve()
    inputs={app.relative_to(ROOT).as_posix():sha(app)}
    for n,h in [('capture.zip',HASH),('results.zip',RESULT)]:
        check(sha(folder/n)==h,n)
        inputs[(folder/n).relative_to(ROOT).as_posix()]=h
    c=zipfile.ZipFile(folder/'capture.zip')
    r=zipfile.ZipFile(folder/'results.zip')
    gt=list(csv.DictReader(io.StringIO(r.read(RUN+'/continuous.csv').decode())))
    check([(CASES.index(row['sequence']),int(row['center_index'])) for row in gt]==ROWS,'center order')
    k=json.loads(r.read(RUN+'/config.json'))['intrinsics']
    parents=[CAP,RUN]
    if set(args.models)-{'zero'}:
        choices=[args.depth] if args.depth else [p for p in (ROOT/'exports').glob('*__stage48_metric3d_full__v01')
                if (p/'artifact.json').exists() and load(p/'artifact.json')['status']=='completed']
        check(len(choices)==1,'Need one completed 4.8 Metric3D full return. Use --depth exports/<directory>')
        p=choices[0].resolve()
        check(load(p/'artifact.json')['status']=='completed','incomplete depth')
        f=p/'full.npz'
        h=sha(f)
        check(h==load(p/'checksums.json')[f.name],'depth checksum')
        inputs[f.relative_to(ROOT).as_posix()]=h
        parents.append(p.name)
        with np.load(f) as data:
            np.testing.assert_array_equal(data['rows'],ROWS)
            np.testing.assert_array_equal(data['cases'],CASES)
            check(data['state_sha256']==MODELS['metric3d'] and data['capture_sha256']==HASH and data['unit']=='m' and data['fx_px']==FX,'Metric3D identity')
            z=data['depth']
            timing=data['seconds']*1000
            check(z.shape==(len(ROWS),48,160) and np.isfinite(z).all() and z.min()>0 and
                  timing.shape==(len(ROWS),) and np.isfinite(timing).all() and timing.min()>0,'depth values')
    indices={pair:i for i,pair in enumerate(ROWS)}
    smoke=args.mode=='smoke'
    for name in args.models:
        print('START',name,flush=True)
        net=neural(name) if name in ('sea_raft_m','dpflow','waft') else None
        isvo=name in ('hybrid','color')
        backend='cuda' if net else 'cpu'
        files=inputs.copy()
        if net:
            weight=W/('tar-c-t-kitti.pth' if name=='waft' else name+'.ckpt')
            files[weight.relative_to(ROOT).as_posix()]=sha(weight)
        out=ROOT/'exports'/(stamp()+f'__stage49_{name}_{args.mode}__v01')
        with artifact(out,'export',parents if name!='zero' else [CAP,RUN],files,'road090 '+name+' '+args.mode):
            import importlib.metadata as md
            env={x.metadata['Name']:x.version for x in md.distributions() if x.metadata['Name']}
            cfg=dict(model=name,backend=backend,depth='metric3d' if name!='zero' else None,
                     versions=env,python=sys.version,opencv=cv.__version__,dt_ms=26,pair_offsets=[-2,2],
                     timing='MSTD cached 4.7 push, depth cached 4.8, serial simulation excludes decode and startup')
            if net:
                import torch
                cfg['gpu']=torch.cuda.get_device_name()
            dump(out/'config.json',cfg)
            records=[]
            for i,case in enumerate(CASES):
                queue=0.
                cache={}
                if name=='mstd':
                    with np.load(io.BytesIO(r.read(RUN+'/'+case+'.npz'))) as s:
                        sig={key:s[key] for key in ('short_flow','short_q','long_flow','long_q')}
                def image(j):
                    if j not in cache:
                        raw=c.read(f'{CAP}/{case}/frames/f{j:06d}/scene.png')
                        im=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR)
                        check(im.shape==(192,640,3),'geometry')
                        cache[j]=im
                    return cache[j]
                for ci,j in (SMOKE if smoke else ROWS):
                    if ci!=i:
                        continue
                    t=indices[i,j]
                    row=gt[t]
                    wait=52
                    depth_ms=0. if name=='zero' else timing[t]
                    reason='ok'
                    if name=='zero':
                        v=w=cost=wait=0.
                    elif name=='mstd':
                        wait=416
                        cost=float(row['compute_ms'])
                        def solve(branch,dt):
                            return estimate(sig[branch+'_flow'][j-16:j-15],sig[branch+'_q'][j-16:j-15],
                                POINTS,k,z[t,POINTS[:,1],POINTS[:,0]][None],dt,meters_per_unit=1.)
                        v=solve('short',.026)['vz_m_s'][0]
                        w=solve('long',.104)['omega_deg_s'][0]
                    elif isvo and ((i,j-2) not in indices or (i,j+2) not in indices):
                        v=w=np.nan
                        reason='no_endpoint_depth'
                        cost=depth_ms=0.
                    else:
                        ims=[image(j+d) for d in (-2,0,2)]
                        if net and not records:
                            net(ims[1],ims[0])
                        start=clock()
                        if isvo:
                            depth_ms=timing[t+2]
                            v,w=odometry(name,ims,[z[t-2],z[t+2]])
                        else:
                            v,w=predict(name,ims,z[t],net)
                        cost=1000*(clock()-start)
                    good=bool(np.isfinite(v) and np.isfinite(w))
                    if not good and reason=='ok':
                        reason='fit_failed'
                    service=cost+depth_ms
                    queue=max(0.,queue-26)+service
                    records.append(dict(sequence=case,frame=j,center_ms=j*26,vz=float(v),omega=float(w),
                        vz_gt=float(row['vz_gt']),omega_gt=float(row['omega_gt']),valid=good,reason=reason,
                        compute_ms=cost,depth_ms=depth_ms,wait_ms=wait,service_ms=service,
                        isolated_ms=wait+service,queue_ms=wait+queue))
                print(case,len(records),flush=True)
            with (out/'continuous.csv').open('x',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            dump(out/'summary.json',summarize(records))
            check(any(x['valid'] for x in records),'no valid output')
        print('RETURN',out,flush=True)
        del net

if __name__=='__main__':
    main()
