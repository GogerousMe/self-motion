"""Offline ground/field diagnostics. Never imported by direction inference."""
import numpy as np
import cv2
from .reliability_scenes import samples,plane_geometry

REGIONS=('image_border','legacy_core','valid_ground_boundary','valid_ground_other','undefined_boundary','undefined_other')


def partition(camera,motion,center,frame_ms=50):
    """Exhaustive regions; geometry/GT only for scoring, never selection."""
    h,w=camera.height,camera.width;center=max(1,center)
    xy,flow,_=samples(camera,'ground',motion,center,frame_ms);xy=xy.astype(int)
    valid=np.zeros((h,w),bool);gt=np.zeros((h,w,2));valid[xy[:,1],xy[:,0]]=True;gt[xy[:,1],xy[:,0]]=flow
    rendered=plane_geometry(camera,'ground',motion.pose(center*frame_ms/1000))[3]
    inside=cv2.distanceTransform(rendered.astype('u1'),cv2.DIST_L2,3)
    outside=cv2.distanceTransform((~rendered).astype('u1'),cv2.DIST_L2,3)
    distance=cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)
    y,x=np.indices((h,w));border=(x<6)|(x>=w-6)|(y<6)|(y>=h-6)
    core=valid&(distance>=4)&~border
    scene_boundary=(rendered&(inside<=4))|(~rendered&(outside<=7))
    region=np.full((h,w),5,dtype='u1');region[~border&~valid&scene_boundary]=4
    region[~border&valid]=3;region[~border&valid&scene_boundary]=2;region[core]=1;region[border]=0
    defined=valid&(np.linalg.norm(gt,axis=2)>1e-12)
    return dict(region=region,gt=gt,defined=defined,geometry_valid=valid,legacy_core=core,rendered=rendered)


def units(v):
    v=np.asarray(v,dtype=float)
    return np.divide(v,np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12))


def direction_error(pred,gt):
    den=np.linalg.norm(pred,axis=-1)*np.linalg.norm(gt,axis=-1)
    e=np.degrees(np.arccos(np.clip((pred*gt).sum(axis=-1)/np.maximum(den,1e-12),-1,1)))
    return np.where(den>1e-12,e,180.)


def direction_metrics(pred,gt,mask,amplitude):
    n=int(mask.sum())
    if not n:return dict(n=0,mae=None,weighted_mae=None,horizontal_slope=None,horizontal_intercept=None,horizontal_bias=None,left_sign_accuracy=None,right_sign_accuracy=None)
    p=units(pred[mask]);g=units(gt[mask]);e=direction_error(p,g);w=amplitude[mask]
    slope=intercept=None
    if np.var(g[:,0])>1e-8:slope,intercept=map(float,np.linalg.lstsq(np.column_stack([g[:,0],np.ones(n)]),p[:,0],rcond=None)[0])
    left=g[:,0]<-.2;right=g[:,0]>.2
    return dict(n=n,mae=float(e.mean()),weighted_mae=float(w@e/w.sum()) if w.sum()>1e-12 else None,
        horizontal_slope=slope,horizontal_intercept=intercept,horizontal_bias=float((p[:,0]-g[:,0]).mean()),
        left_sign_accuracy=float((p[left,0]<0).mean()) if left.any() else None,right_sign_accuracy=float((p[right,0]>0).mean()) if right.any() else None)


def neighbor_metrics(pred,gt,defined,region,step=2):
    """Score preservation of GT differences, NOT agreement of neighbors.

    A uniform field has zero predicted difference and fails expansion tests.
    Pair strata overlap intentionally (all, core, outside-core, cross-region).
    """
    p=units(pred);g=units(gt);result={}
    for axis,name in [(1,'horizontal'),(0,'vertical')]:
        first=[slice(None),slice(None)];second=first.copy();first[axis]=slice(None,-step);second[axis]=slice(step,None)
        a,b=tuple(first),tuple(second);ok=defined[a]&defined[b];dp=p[b]-p[a];dg=g[b]-g[a]
        strata=dict(all=ok,core=ok&(region[a]==1)&(region[b]==1),outside_core=ok&((region[a]!=1)|(region[b]!=1)),cross_region=ok&(region[a]!=region[b]))
        result[name]={}
        for key,mask in strata.items():
            n=int(mask.sum());d=dp[mask];t=dg[mask];den=float((t[:,0]**2).sum()) if n else 0.
            expand=t[:,0]>1e-6 if n else np.zeros(0,bool)
            result[name][key]=dict(n=n,vector_difference_mae=float(np.linalg.norm(d-t,axis=1).mean()) if n else None,
                horizontal_difference_slope=float(t[:,0]@d[:,0]/den) if den>1e-12 else None,
                expansion_sign_fraction=float((d[expand,0]>0).mean()) if expand.any() else None)
    return result


def audit_field(field,labels,templates,active_threshold=.02,decoded_prediction=None):
    """All-region vote decomposition plus GT-defined direction statistics."""
    field=np.asarray(field);amplitude=np.linalg.norm(field,axis=0);pred=np.moveaxis(field,0,-1)
    decoded=pred if decoded_prediction is None else np.asarray(decoded_prediction)
    if decoded.shape!=pred.shape:raise ValueError('decoded prediction must match YX2 field grid')
    total=max(float(amplitude.sum()),1e-12);region=labels['region'];defined=labels['defined'];gt=labels['gt'];published=amplitude>1e-12
    regions={};score_parts=[];uniform_parts=[]
    for j,name in enumerate(REGIONS):
        mask=region==j;truth=mask&defined
        score=np.einsum('kcyx,cyx->k',templates,field*mask[None],optimize=True)/total
        uniform=field[:,mask].sum(axis=1)/total
        regions[name]=dict(pixels=int(mask.sum()),defined_pixels=int(truth.sum()),
            amplitude_fraction=float(amplitude[mask].sum()/total),active_pixels=int((amplitude[mask]>=active_threshold).sum()),
            direction=direction_metrics(decoded,gt,truth,amplitude),
            published_direction=direction_metrics(pred,gt,truth&published,amplitude),
            published_defined_pixels=int((truth&published).sum()),
            template_contribution=score.tolist(),uniform_vector_contribution=uniform.tolist())
        score_parts.append(score);uniform_parts.append(uniform)
    rawscore=np.einsum('kcyx,cyx->k',templates,field,optimize=True)/total
    np.testing.assert_allclose(np.sum(score_parts,axis=0),rawscore,atol=1e-12)
    np.testing.assert_allclose(np.sum(uniform_parts,axis=0),field.sum(axis=(1,2))/total,atol=1e-12)
    return dict(schema='direction-field-audit-v2',regions=regions,all_defined=direction_metrics(decoded,gt,defined,amplitude),
        published_defined=direction_metrics(pred,gt,defined&published,amplitude),
        neighbors=neighbor_metrics(decoded,gt,defined,region),
        published_neighbors=neighbor_metrics(pred,gt,defined&published,region),raw_template_scores=rawscore.tolist(),
        uniform_score=float(np.linalg.norm(field.sum(axis=(1,2)))/total))
