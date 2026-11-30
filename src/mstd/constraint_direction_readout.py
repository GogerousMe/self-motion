"""Experimental observable-only residual direction head; no GT API."""
import numpy as np
from .v1_tensor_probe import TensorProbe,EXPONENTS
from .spatial_relation_readout import factor_features,predict as base_predict
from .spatial_direction_readout import v1_features


class RateConstraints:
    """Fast sign projection with observation-residual checked exact fallback."""
    def __init__(self):
        self.probe=TensorProbe();c=self.probe.matrix
        prototypes=list(np.eye(10))
        for g in [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),(1,0,1),(1,0,-1),(0,1,1),(0,1,-1),(1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1)]:
            prototypes.append(np.array([g[0]**x*g[1]**y*g[2]**t for x,y,t in EXPONENTS]))
        signs=np.where(np.asarray(prototypes)@c.T>=0,1.,-1.)
        signs*=signs[:,:1];self.initial_signs=np.unique(signs,axis=0).astype('f4')
        self.fallback_fraction=0.

    def recover(self,rates):
        x=np.asarray(rates,dtype=float)
        if x.shape[-1]!=28 or not np.isfinite(x).all() or (x<0).any():raise ValueError('finite nonnegative28 rates required')
        shape=x.shape[:-1];m=np.sqrt(x.reshape(-1,28));norm=np.linalg.norm(m,axis=1);m/=np.maximum(norm[:,None],1e-30)
        result=np.zeros((len(m),10));active=np.flatnonzero(norm>1e-30);c=self.probe.matrix;inv=self.probe.inverse
        # Numerical iterations only. Ground truth never enters candidate selection.
        for _ in range(8):
            if not len(active):break
            obs=m[active].astype('f4')
            if _==0:t=(obs[:,None]*self.initial_signs[None])@inv.T.astype('f4')
            pred=t@c.T.astype('f4');loss=np.sum((np.abs(pred)-obs[:,None])**2,axis=-1);best=loss.argmin(axis=1);err=loss[np.arange(len(active)),best]
            done=err<=1e-12
            if done.any():result[active[done]]=t[np.arange(len(active)),best][done]
            active=active[~done]
            if not len(active):break
            t=t[~done];pred=pred[~done];obs=obs[~done]
            t=(obs[:,None]*np.where(pred>=0,1.,-1.).astype('f4'))@inv.T.astype('f4')
        # Finish unresolved pixels exactly; refine accepted solutions in float64.
        if len(active):result[active],_=self.probe.rates(x.reshape(-1,28)[active])
        for _ in range(2):result=(m*np.where(result@c.T>=0,1.,-1.))@inv.T
        residual=np.linalg.norm(np.abs(result@c.T)-m,axis=1);bad=(residual>1e-6)&(norm>1e-30)
        if bad.any():result[bad],residual[bad]=self.probe.rates(x.reshape(-1,28)[bad])
        result[norm<=1e-30]=0;self.fallback_fraction=float(len(active)/max(len(m),1))
        return result.reshape(*shape,10),residual.reshape(shape)

    def features(self,raw):
        """40 gain-invariant temporal/constraint features from frozen V1 rates."""
        import cv2
        raw=np.asarray(raw)
        if raw.ndim!=4 or raw.shape[:2]!=(3,28):raise ValueError('3x28xHxW V1 required')
        t,phase=self.recover(np.moveaxis(raw[0],0,-1));length=np.linalg.norm(t,axis=-1,keepdims=True);t/=np.maximum(length,1e-30)
        ids={e:i for i,e in enumerate(EXPONENTS)};order=[(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
        a=np.stack([t[...,ids[(x+1,y,z)]] for x,y,z in order],axis=-1)
        b=np.stack([t[...,ids[(x,y+1,z)]] for x,y,z in order],axis=-1)
        d=-np.stack([t[...,ids[(x,y,z+1)]] for x,y,z in order],axis=-1);w=np.array([1,2,1,2,2,1])
        terms=np.stack([np.sum(w*a*a,-1),np.sum(w*a*b,-1),np.sum(w*b*b,-1),np.sum(w*a*d,-1),np.sum(w*b*d,-1),np.sum(w*d*d,-1)],axis=-1)
        output=[]
        for radius in [0,4]:
            j=terms if radius==0 else cv2.boxFilter(terms,-1,(9,9),normalize=True,borderType=cv2.BORDER_REFLECT_101)
            aa,ab,bb,ac,bc,cc=np.moveaxis(j,-1,0);trace=aa+bb;ridge=1e-6*np.maximum(trace,1e-12);det=(aa+ridge)*(bb+ridge)-ab*ab
            u=((bb+ridge)*ac-ab*bc)/np.maximum(det,1e-30);v=((aa+ridge)*bc-ab*ac)/np.maximum(det,1e-30);f=np.stack([u,v],-1);mag=np.linalg.norm(f,axis=-1)
            direction=f/np.maximum(mag[...,None],1e-12);ratio=(trace-np.sqrt(np.maximum((aa-bb)**2+4*ab*ab,0)))/2/np.maximum(trace,1e-30)
            residual=np.maximum(cc-2*u*ac-2*v*bc+u*u*aa+2*u*v*ab+v*v*bb,0)
            normalized=j/np.maximum((trace+cc)[...,None],1e-12)
            output.extend([normalized,direction,np.log1p(np.minimum(mag,20))[...,None],ratio[...,None],np.log1p(residual)[...,None]])
        # Channel-group time-order energies remain invariant to global tensor sign.
        energy=np.stack([np.sum(t[...,np.array([e[2]==order for e in EXPONENTS]) ]**2,axis=-1) for order in range(4)],axis=-1)
        mean_energy=cv2.boxFilter(energy,-1,(9,9),normalize=True,borderType=cv2.BORDER_REFLECT_101)
        output.extend([energy,mean_energy,np.log1p(phase)[...,None],(length[...,0]>1e-14)[...,None]])
        out=np.concatenate(output,axis=-1)
        if out.shape[-1]!=32 or not np.isfinite(out).all():raise ValueError('invalid constraint features')
        return out


def combine(raw,base,solver,positions=None):
    x=v1_features(raw,positions);z=factor_features(x);old=base_predict(base,x);unit=old/np.maximum(np.linalg.norm(old,axis=-1,keepdims=True),1e-12)
    physical=solver.features(raw)
    if positions is not None:physical=physical[positions[:,1],positions[:,0]]
    return np.concatenate([z,unit,physical],axis=-1),old


def predict_encoded(model,encoded,old):
    x=np.array(encoded,dtype=float,copy=True)
    if x.shape[-1]!=469:raise ValueError('469 encoded features required')
    if not model['use_constraints']:x[...,-32:]=0
    z=np.clip((x-model['mean'])/model['scale'],-6,6)
    angle=np.pi/2*np.tanh((np.tanh(z@np.asarray(model['w1'])+model['b1'])@np.asarray(model['w2'])+model['b2'])[...,0])
    c,s=np.cos(angle),np.sin(angle)
    return np.stack([old[...,0]*c-old[...,1]*s,old[...,0]*s+old[...,1]*c],axis=-1)


def head_from_v1(model,raw,solver=None,positions=None):
    solver=solver or RateConstraints();encoded,old=combine(raw,model['base'],solver,positions)
    return predict_encoded(model,encoded,old)
