"""Direction-only translation/yaw template prototype, independent of production.

Input: calibrated 2HW dimensionless MT vectors, optional observable confidence.
No GT, motion labels, camera pose, speed or depth is accepted by inference.
"""
import numpy as np

def depth_profiles(names,x,y):
    # Fixed spatial priors; must expose domain failures rather than use GT depth.
    xx=x/max(np.max(abs(x)),1e-9);yy=y/max(np.max(abs(y)),1e-9)
    available=dict(uniform=np.ones_like(x),ground=.08+np.maximum(yy,0)*2,ground_shallow=.3+np.maximum(yy,0),vertical=1+.65*yy,sides=.2+abs(xx),left_near=np.exp(-.7*xx),right_near=np.exp(.7*xx))
    return np.stack([available[name]/np.mean(available[name]) for name in names])

class JointHeadingYaw:
    def __init__(self,width,height,intrinsics,config):
        self.width,self.height,self.k,self.cfg=width,height,intrinsics,dict(config)
        if config['schema']!='joint-heading-yaw-offline-v1':raise ValueError('Wrong schema')
        stride=config['sample_stride'];self.ys=np.arange(stride//2,height,stride);self.xs=np.arange(stride//2,width,stride)
        yy,xx=np.meshgrid(self.ys,self.xs,indexing='ij');x=(xx.ravel()-intrinsics['cx_px'])/intrinsics['fx_px'];y=(yy.ravel()-intrinsics['cy_px'])/intrinsics['fy_px'];self.x,self.y=x,y
        fx,fy=intrinsics['fx_px'],intrinsics['fy_px'];g=np.stack((-fx*(1+x*x),-fy*x*y));self.rotation=g/np.linalg.norm(g,axis=0)
        self.heads=np.array(config['heading_grid_deg']);ratios=np.linspace(config['yaw_ratio_min'],config['yaw_ratio_max'],config['yaw_ratio_steps'])
        full_y,full_x=np.indices((height,width));full_x=(full_x-intrinsics['cx_px'])/intrinsics['fx_px'];full_y=(full_y-intrinsics['cy_px'])/intrinsics['fy_px']
        full_profiles=depth_profiles(config['depth_profiles'],full_x.ravel(),full_y.ravel()).reshape(-1,height,width)
        profiles=full_profiles[:,self.ys[:,None],self.xs[None,:]].reshape(len(config['depth_profiles']),-1)
        bank=[];index=[]
        for hi,h in enumerate(self.heads):
            r=np.stack((fx*(x-np.tan(np.deg2rad(h))),fy*y))
            for pi,rho in enumerate(profiles):
                flow=rho[None,None,:]*r[None]+ratios[:,None,None]*g[None];flow/=np.maximum(np.linalg.norm(flow,axis=1),1e-12)[:,None,:]
                bank.append(flow);index.extend((hi,pi,float(k)) for k in ratios)
        self.bank=np.ascontiguousarray(np.concatenate(bank).reshape(-1,2*len(x)),dtype='f4');self.index=index
        self.rotation=np.asarray(self.rotation,dtype='f4');self.zero=np.array([i for i,t in enumerate(index) if abs(t[2])<1e-9])

    def infer(self,vectors,confidence=None):
        v=np.asarray(vectors,dtype='f4')
        if v.shape!=(2,self.height,self.width) or not np.isfinite(v).all():raise ValueError('finite 2HW vectors required')
        amplitude=np.linalg.norm(v,axis=0);evidence=float(amplitude.mean());active=float((amplitude>=self.cfg['local_evidence_threshold']).mean())
        probability=np.ones_like(amplitude) if confidence is None else np.asarray(confidence,dtype='f4')
        if probability.shape!=amplitude.shape or not np.isfinite(probability).all() or np.min(probability)<0 or np.max(probability)>1:raise ValueError('confidence must be finite HW in0..1')
        sampled=v[:,self.ys[:,None],self.xs[None,:]].reshape(2,-1);prob=probability[self.ys[:,None],self.xs[None,:]].ravel();weight=np.linalg.norm(sampled,axis=0)*prob;denom=float(weight.sum())
        if denom<=1e-12:return dict(bearing_valid=False,alpha_x_deg=None,candidate_alpha_x_deg=0.,motion_mode='insufficient',yaw_sign=0,yaw_ratio=None,score=0.,evidence=evidence,active_fraction=active)
        observed=(sampled*prob[None]).reshape(-1)/denom;scores=self.bank@observed;best=int(np.argmax(scores));bestrot=float(abs((self.rotation*sampled*prob[None]).sum())/denom);rsign=1 if (self.rotation*sampled*prob[None]).sum()>=0 else -1
        pure_index=int(self.zero[np.argmax(scores[self.zero])]);pure_score=float(scores[pure_index]);score=float(scores[best]);chosen=best;mode='mixed'
        if bestrot>=score-self.cfg['pure_rotation_penalty'] and bestrot>pure_score+self.cfg['pure_translation_penalty']:mode='rotation';score=bestrot
        elif pure_score>=score-self.cfg['pure_translation_penalty']:mode='translation';chosen=pure_index;score=pure_score
        hi,pi,ratio=self.index[chosen];candidate=float(self.heads[hi]);perheading=(scores[self.zero].reshape(len(self.heads),-1).max(axis=1) if mode=='translation' else scores.reshape(len(self.heads),-1).max(axis=1))
        # Same local three-point angular interpolation rule, not GT fitting.
        if 0<hi<len(self.heads)-1:
            l,m,r=perheading[hi-1:hi+2];curve=l-2*m+r
            if curve<-1e-12:candidate+=float(np.clip(.5*(l-r)/curve,-.5,.5)*(self.heads[1]-self.heads[0]))
        supported=evidence>=self.cfg['min_evidence'] and active>=self.cfg['min_active_fraction'] and score>=self.cfg['minimum_score']
        valid=supported and mode!='rotation'
        if not supported:mode='insufficient'
        return dict(bearing_valid=bool(valid),alpha_x_deg=candidate if valid else None,candidate_alpha_x_deg=candidate,motion_mode=mode,yaw_sign=rsign if mode=='rotation' else int(np.sign(ratio)),yaw_ratio=None if mode=='rotation' else ratio,depth_profile=self.cfg['depth_profiles'][pi],score=score,pure_translation_heading_deg=float(self.heads[self.index[pure_index][0]]),pure_translation_score=pure_score,pure_rotation_score=bestrot,evidence=evidence,active_fraction=active,heading_near_peak_span_deg=float(np.ptp(self.heads[perheading>=perheading.max()-.001])))
