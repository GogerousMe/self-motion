"""Development tracker: five causal images, same four-frame endpoint geometry."""
import cv2
import numpy as np
from prototypes.image_relative_yaw_v03 import balanced_features,solve_correspondences


def follow(images,points,explicit_criteria):
    output=points.copy();alive=np.ones(len(points),bool)
    for previous,current in zip(images,images[1:]):
        ids=np.flatnonzero(alive)
        if not len(ids):break
        kwargs=dict(winSize=(21,21),maxLevel=3)
        if explicit_criteria:kwargs['criteria']=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01)
        nxt,status,_=cv2.calcOpticalFlowPyrLK(previous,current,output[ids],None,**kwargs)
        if nxt is None:alive[ids]=False;break
        ok=(status.ravel()!=0)&np.isfinite(nxt.reshape(-1,2)).all(axis=1)
        alive[ids[~ok]]=False;output[ids[ok]]=nxt[ok]
    return output,alive


def estimate(images,intrinsics,cfg):
    if len(images)!=cfg['window_frames']+1:raise ValueError('Exactly five images for the unchanged four-frame window')
    if any(im.dtype!=np.uint8 or im.ndim!=2 or im.shape!=images[0].shape for im in images):raise ValueError('Matching uint8 grayscale images required')
    a=balanced_features(images[0],cfg)
    if a is None:return dict(valid=False,reason='no_features',method='unavailable',tracks=0,yaw_delta_deg=None,yaw_rate_deg_s=None)
    b,forward=follow(images,a,True);ids=np.flatnonzero(forward);back=a.copy();both=np.zeros(len(a),bool)
    if len(ids):
        returned,ok=follow(list(reversed(images)),b[ids],False);back[ids]=returned;both[ids]=ok
    aa=a.reshape(-1,2);bb=b.reshape(-1,2);fb=np.linalg.norm(back.reshape(-1,2)-aa,axis=1);h,w=images[0].shape
    kept=forward&both&(fb<=cfg['forward_backward_px'])&(bb[:,0]>=2)&(bb[:,0]<w-2)&(bb[:,1]>=2)&(bb[:,1]<h-2)
    result=solve_correspondences(aa[kept],bb[kept],intrinsics,images[0].shape,cfg)
    result.update(detected=len(a),forward_kept=int(forward.sum()),backward_kept=int(both.sum()),forward_backward_kept=int(kept.sum()),window_frames=cfg['window_frames'],duration_s=cfg['window_frames']*cfg['frame_ms']/1000,tracking='four adjacent hops each way; final full-window FB threshold unchanged; no replenishment')
    return result
