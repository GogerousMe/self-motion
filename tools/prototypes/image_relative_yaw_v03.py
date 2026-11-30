"""Image-only relative rotation observation; production V1/MT/MSTd untouched."""
import numpy as np
import cv2

def yaw_from_relative_rotation(r21):
    # R21 maps previous optical right/down/forward coordinates into current.
    # Camera rightward turn is positive; its orientation change is R21.T.
    return float(np.degrees(np.arctan2(r21[2,0],r21[2,2])))

def camera_matrix(k):return np.array([[k['fx_px'],0,k['cx_px']],[0,k['fy_px'],k['cy_px']],[0,0,1]],dtype=float)

def refine_pose(a,b,k,r,t,iterations=10):
    inv=np.linalg.inv(k);x=np.c_[a,np.ones(len(a))]@inv.T;y=np.c_[b,np.ones(len(b))]@inv.T;t=t.ravel()/np.linalg.norm(t);rvec=cv2.Rodrigues(r)[0].ravel();focal=(k[0,0]+k[1,1])/2
    def residual(v,tt):
        rr=cv2.Rodrigues(v)[0];tx=np.array([[0,-tt[2],tt[1]],[tt[2],0,-tt[0]],[-tt[1],tt[0],0]]);e=tx@rr;ex=x@e.T;ety=y@e
        return np.sum(y*ex,axis=1)/np.sqrt(np.maximum(ex[:,0]**2+ex[:,1]**2+ety[:,0]**2+ety[:,1]**2,1e-15))*focal
    def cost(z):return float(np.mean(np.where(abs(z)<=.75,.5*z*z,.75*(abs(z)-.375))))
    initial=cost(residual(rvec,t))
    for _ in range(iterations):
        axis=np.eye(3)[np.argmin(abs(t))];b1=np.cross(t,axis);b1/=np.linalg.norm(b1);b2=np.cross(t,b1);basis=np.stack((b1,b2),axis=1);err=residual(rvec,t);jac=[];eps=1e-5
        for j in range(5):
            rv=rvec.copy();tt=t.copy()
            if j<3:rv[j]+=eps
            else:tt+=eps*basis[:,j-3];tt/=np.linalg.norm(tt)
            jac.append((residual(rv,tt)-err)/eps)
        jac=np.stack(jac,axis=1);weight=np.minimum(1.,.75/np.maximum(abs(err),1e-12));h=jac.T@(weight[:,None]*jac);g=jac.T@(weight*err)
        step=-np.linalg.solve(h+np.eye(5)*1e-5,g)
        if not np.isfinite(step).all():break
        factor=min(1.,.02/max(np.linalg.norm(step[:3]),1e-12),.2/max(np.linalg.norm(step[3:]),1e-12));accepted=False
        for scale in [factor,factor/2,factor/4,factor/8,factor/16]:
            rv=rvec+scale*step[:3];tt=t+basis@(scale*step[3:]);tt/=np.linalg.norm(tt)
            if cost(residual(rv,tt))<=cost(err):rvec,t=rv,tt;accepted=True;break
        if not accepted or np.linalg.norm(scale*step)<1e-7:break
    return cv2.Rodrigues(rvec)[0],t,dict(refine_cost_before=initial,refine_cost_after=cost(residual(rvec,t)))

def wahba(a,b,k):
    ki=np.linalg.inv(k);x=np.c_[a,np.ones(len(a))]@ki.T;y=np.c_[b,np.ones(len(b))]@ki.T;x/=np.linalg.norm(x,axis=1)[:,None];y/=np.linalg.norm(y,axis=1)[:,None]
    keep=np.ones(len(a),bool)
    for _ in range(4):
        u,_,vt=np.linalg.svd(y[keep].T@x[keep]);r=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
        p=x@r.T;p=p@k.T;p=p[:,:2]/p[:,2:];err=np.linalg.norm(p-b,axis=1)
        cutoff=max(.75,float(np.median(err)+2.5*np.median(abs(err-np.median(err)))))
        keep=err<=cutoff
        if keep.sum()<8:break
    return r,err

def essential(a,b,k,cfg):
    cv2.setRNGSeed(cfg['seed']);e,mask=cv2.findEssentialMat(a,b,k,method=cv2.RANSAC,prob=.999,threshold=cfg['essential_ransac_px'],maxIters=2000)
    if e is None or mask is None:return None
    best=None
    for block in np.asarray(e).reshape(-1,3,3):
        count,r,t,positive=cv2.recoverPose(block,a,b,k,mask=mask.copy())
        if best is None or count>best[0]:best=(int(count),r,t,int(mask.sum()),positive.ravel()!=0)
    if best is None:return None
    count,r,t,inliers,positive=best
    if count<30 or count/max(1,inliers)<cfg['essential_min_positive_fraction']:return None
    refine={}
    if cfg.get('refine_essential',True):
        selected=mask.ravel()!=0
        if selected.sum()>=30:
            refined,tt,refine=refine_pose(a[selected],b[selected],k,r,t)
            points=cv2.triangulatePoints(k@np.c_[np.eye(3),np.zeros(3)],k@np.c_[refined,tt],a[selected].T,b[selected].T);xyz=points[:3]/points[3:];z2=(refined@xyz+tt[:,None])[2];positive_after=int((np.isfinite(xyz).all(axis=0)&(xyz[2]>0)&(z2>0)).sum())
            refine['positive_after_refine']=positive_after
            if positive_after/max(1,inliers)>=cfg['essential_min_positive_fraction']:r,t=refined,tt;refine['refine_used']=True
            else:refine['refine_used']=False
    return r,dict(positive_tracks=count,essential_inliers=inliers,positive_fraction=count/max(1,inliers),**refine)

def solve_correspondences(a,b,intrinsics,shape,cfg,jackknife=True):
    a=np.asarray(a,dtype=float).reshape(-1,2);b=np.asarray(b,dtype=float).reshape(-1,2)
    result=dict(valid=False,yaw_delta_deg=None,yaw_rate_deg_s=None,method='unavailable',tracks=len(a),jackknife_span_deg=None,uncertainty_calibrated=False)
    if len(a)!=len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('finite paired image points required')
    if len(a)<cfg['min_tracks']:result['reason']='too_few_tracks';return result
    height,width=shape;cells=np.minimum((a[:,0]/width*4).astype(int),3)+4*np.minimum((a[:,1]/height*3).astype(int),2);coverage=len(np.unique(cells));result['grid_cells']=coverage
    if coverage<cfg['min_grid_cells']:result['reason']='poor_spatial_coverage';return result
    flow=np.linalg.norm(b-a,axis=1);k=camera_matrix(intrinsics)
    if np.median(flow)<=cfg['static_median_flow_px'] and np.percentile(flow,90)<=cfg['static_p90_flow_px']:
        r=np.eye(3);method='near_static';info={}
    else:
        rot,err=wahba(a,b,k);fraction=float((err<=cfg['rotation_residual_px']).mean());result.update(rotation_inlier_fraction=fraction,rotation_residual_median_px=float(np.median(err)))
        if fraction>=cfg['rotation_inlier_fraction']:r=rot;method='rotation_only';info={}
        else:
            fit=essential(a,b,k,cfg)
            if fit is None:result['reason']='essential_or_cheirality_failed';return result
            r,info=fit;method='essential'
    delta=yaw_from_relative_rotation(r);duration=cfg['window_frames']*cfg['frame_ms']/1000
    result.update(valid=True,yaw_delta_deg=delta,yaw_rate_deg_s=delta/duration,equivalent_per_frame_deg=delta/cfg['window_frames'],method=method,relative_rotation_matrix=r.tolist(),**info)
    if jackknife:
        estimates=[]
        for fold in range(4):
            select=(cells%4)!=fold
            if select.sum()<cfg['min_tracks']:continue
            if method=='near_static':estimates.append(0.)
            elif method=='rotation_only':estimates.append(yaw_from_relative_rotation(wahba(a[select],b[select],k)[0]))
            else:
                fit=essential(a[select],b[select],k,cfg)
                if fit is not None:estimates.append(yaw_from_relative_rotation(fit[0]))
        result.update(jackknife_valid=len(estimates),jackknife_span_deg=float(np.ptp(estimates)) if len(estimates)>=2 else None,jackknife_std_deg=float(np.std(estimates)) if len(estimates)>=2 else None)
    return result

def estimate(previous,current,intrinsics,cfg):
    if previous.dtype!=np.uint8 or current.dtype!=np.uint8 or previous.ndim!=2 or previous.shape!=current.shape:raise ValueError('same-size uint8 grayscale images required')
    a=balanced_features(previous,cfg)
    if a is None:return dict(valid=False,yaw_delta_deg=None,yaw_rate_deg_s=None,reason='no_features',tracks=0,method='unavailable')
    b,status,_=cv2.calcOpticalFlowPyrLK(previous,current,a,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    if b is None:return dict(valid=False,yaw_delta_deg=None,yaw_rate_deg_s=None,reason='tracking_failed',tracks=0,method='unavailable')
    back,status_back,_=cv2.calcOpticalFlowPyrLK(current,previous,b,None,winSize=(21,21),maxLevel=3)
    if back is None:return dict(valid=False,yaw_delta_deg=None,yaw_rate_deg_s=None,reason='backtracking_failed',tracks=0,method='unavailable')
    aa=a.reshape(-1,2);bb=b.reshape(-1,2);fb=np.linalg.norm(back.reshape(-1,2)-aa,axis=1);h,w=current.shape
    keep=(status.ravel()!=0)&(status_back.ravel()!=0)&(fb<=cfg['forward_backward_px'])&(bb[:,0]>=2)&(bb[:,0]<w-2)&(bb[:,1]>=2)&(bb[:,1]<h-2)
    result=solve_correspondences(aa[keep],bb[keep],intrinsics,current.shape,cfg);result.update(detected=len(a),forward_backward_kept=int(keep.sum()),window_frames=cfg['window_frames'],duration_s=cfg['window_frames']*cfg['frame_ms']/1000)
    return result

def balanced_features(image,cfg):
    height,width=image.shape;points=[];quota=max(1,cfg['max_corners']//12)
    for row in range(3):
        for col in range(4):
            x0=max(8,col*width//4);x1=min(width-8,(col+1)*width//4);y0=max(8,row*height//3);y1=min(height-8,(row+1)*height//3)
            found=cv2.goodFeaturesToTrack(image[y0:y1,x0:x1],maxCorners=quota,qualityLevel=cfg['quality_level'],minDistance=cfg['min_distance_px'])
            if found is not None:points.append(found+np.array([[[x0,y0]]],dtype='f4'))
    return np.concatenate(points) if points else None
