"""Offline diagnostic of frozen V1 channels, not a production direction head.

Recovers the source's cubic spatiotemporal derivative coefficients from signed
linear responses, or from rate magnitudes by enumerating the finite sign choices.
No image/GT/heading is accepted by the recovery or local motion solver.
"""
from math import factorial
import numpy as np
from .v1 import ORIENTATIONS

EXPONENTS=tuple((3-oy-ot,oy,ot) for ot in range(4) for oy in range(4-ot))


def steering_matrix():
    directions=np.asarray(ORIENTATIONS,dtype=np.float32);columns=[]
    for exponents in EXPONENTS:
        powers=[]
        for row,order in zip(directions,exponents):
            value=np.ones(28,np.float32)
            for _ in range(order):value=value*row
            powers.append(value)
        multiple=6//factorial(exponents[0])//factorial(exponents[1])//factorial(exponents[2])
        columns.append(((powers[0]*powers[1])*powers[2]).astype(float)*multiple)
    return np.stack(columns,axis=1)


class TensorProbe:
    def __init__(self):
        self.matrix=steering_matrix();self.inverse=np.linalg.pinv(self.matrix)
        residual=self.matrix.copy();selected=[]
        for _ in range(10):
            index=int(np.argmax(np.sum(residual*residual,axis=1)));selected.append(index)
            unit=residual[index]/np.linalg.norm(residual[index]);residual-=np.outer(residual@unit,unit)
        self.rows=np.asarray(selected);sub=self.matrix[self.rows]
        if np.linalg.matrix_rank(sub)!=10:raise ValueError('steering basis not full rank')
        self.sub_inverse=np.linalg.inv(sub);self.project=self.matrix@self.sub_inverse
        bits=(np.arange(512)[:,None]>>np.arange(9))&1
        self.signs=np.column_stack([np.ones(512),2*bits-1])

    def linear(self,response):
        """response is (...,28), from any ONE signed linear V1 block."""
        x=np.asarray(response,dtype=float)
        if x.shape[-1]!=28 or not np.isfinite(x).all():raise ValueError('finite28-channel responses required')
        return x@self.inverse.T

    def rates(self,response,chunk_size=64):
        """Nonnegative rates (...,28). Source common normalization cancels.

        First10 independent measurements determine10 coefficients given their
        signs. Fix global sign and enumerate remaining9 signs (512 choices),
        then check all28 magnitudes. No GT-dependent start/selection is used.
        """
        x=np.asarray(response,dtype=float)
        if x.shape[-1]!=28 or not np.isfinite(x).all() or (x<0).any():raise ValueError('nonnegative finite28-channel rates required')
        shape=x.shape[:-1];flat=x.reshape(-1,28);amplitude=np.sqrt(flat)
        norm=np.linalg.norm(amplitude,axis=1);normalized=amplitude/np.maximum(norm[:,None],1e-30)
        result=np.zeros((len(flat),10));error=np.zeros(len(flat))
        for start in range(0,len(flat),chunk_size):
            stop=min(start+chunk_size,len(flat));m=normalized[start:stop]
            signed=m[:,None,self.rows]*self.signs[None]
            predicted=signed@self.project.T
            loss=np.sum((np.abs(predicted)-m[:,None])**2,axis=-1);winner=np.argmin(loss,axis=1)
            chosen=signed[np.arange(stop-start),winner];result[start:stop]=chosen@self.sub_inverse.T
            error[start:stop]=np.sqrt(loss[np.arange(stop-start),winner])
        result[norm<1e-30]=0
        return result.reshape(*shape,10),error.reshape(shape)


def motion(tensor,radius=0):
    """Local constant-flow diagnostic from six third-derivative equations.

    Unknown u,v satisfy D_ij,t +u D_ij,x +v D_ij,y=0.
    Nonuniform perspective flow need not satisfy this approximation exactly.
    Pooling normal equations is invariant to each tensor's unknown global sign.
    Returns direction-bearing pixel/frame flow and observable conditioning.
    """
    x=np.asarray(tensor,dtype=float)
    if x.ndim!=3 or x.shape[-1]!=10 or not np.isfinite(x).all():raise ValueError('finiteHxWx10 tensor required')
    if not isinstance(radius,int) or radius<0:raise ValueError('nonnegative integer radius required')
    x=x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30);lookup={e:i for i,e in enumerate(EXPONENTS)}
    order=[(2,0,0),(1,1,0),(0,2,0),(1,0,1),(0,1,1),(0,0,2)]
    a=np.stack([x[...,lookup[(ox+1,oy,ot)]] for ox,oy,ot in order],axis=-1)
    b=np.stack([x[...,lookup[(ox,oy+1,ot)]] for ox,oy,ot in order],axis=-1)
    c=-np.stack([x[...,lookup[(ox,oy,ot+1)]] for ox,oy,ot in order],axis=-1)
    w=np.array([1,2,1,2,2,1]);pool=lambda v:v
    if radius:
        import cv2
        pool=lambda v:cv2.boxFilter(v,-1,(2*radius+1,)*2,normalize=True,borderType=cv2.BORDER_REFLECT_101)
    aa=pool(np.sum(w*a*a,axis=-1));bb=pool(np.sum(w*b*b,axis=-1));ab=pool(np.sum(w*a*b,axis=-1))
    ac=pool(np.sum(w*a*c,axis=-1));bc=pool(np.sum(w*b*c,axis=-1));cc=pool(np.sum(w*c*c,axis=-1))
    trace=aa+bb;ridge=1e-6*np.maximum(trace,1e-12);det=(aa+ridge)*(bb+ridge)-ab*ab
    u=((bb+ridge)*ac-ab*bc)/np.maximum(det,1e-30);v=((aa+ridge)*bc-ab*ac)/np.maximum(det,1e-30)
    ratio=(trace-np.sqrt(np.maximum((aa-bb)**2+4*ab*ab,0)))/2/np.maximum(trace,1e-30)
    residual=np.maximum(cc-2*u*ac-2*v*bc+u*u*aa+2*u*v*ab+v*v*bb,0)
    return np.stack([u,v],axis=-1),dict(eigen_ratio=ratio,residual=residual)
