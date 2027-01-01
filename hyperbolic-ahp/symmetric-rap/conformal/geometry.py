"""Symmetric radial-angular projections. Radii are in curvature-normalized units."""
import os,sys
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import minimize
from model import shortlists,distance,spectral,Problem as DistanceProblem


def project(A,U):
    Z=U@A.T
    t=np.linalg.norm(Z,axis=1,keepdims=True)
    if t.min()<1.e-12:
        raise ValueError('zero angular image')
    return Z/t


def tangent_basis(U,r,idx,N,p):
    """Leading singular subspace of unit hyperbolic logarithms in an orthonormal polar frame."""
    u=U[idx,None];v=U[N]
    t=r[idx,None];s=r[N]
    delta=.5*((u-v)**2).sum(2)
    radial=np.sinh(s-t)-np.cosh(t)*np.sinh(s)*delta
    angular=np.sinh(s)[:,:,None]*(v-(1-delta[:,:,None])*u)
    L=np.concatenate((radial[:,:,None],angular),axis=2)
    L/=np.linalg.norm(L,axis=2,keepdims=True)
    _,sigma,V=np.linalg.svd(L,full_matrices=False)
    if np.min(sigma[:,p-1])<1.e-10:raise ValueError('lower p for rank deficient neighborhoods')
    return V[:,:p,0],V[:,:p,1:],(sigma[:,:p]**2).sum(1)/(sigma**2).sum(1)


class Differential:
    def __init__(self,U,r,idx,N,p):
        self.U=U[idx]
        self.p=p
        self.rad,self.V,self.mass=tangent_basis(U,r,idx,N,p)

    def compute(self,A,mode='free',details=False):
        Z=self.U@A.T
        t=np.linalg.norm(Z,axis=1,keepdims=True)
        y=Z/t
        B=self.V@A.T
        c=(B*y[:,None]).sum(2)
        W=(B-c[:,:,None]*y[:,None])/t[:,:,None]
        G=self.rad[:,:,None]*self.rad[:,None,:]+W@W.transpose(0,2,1)
        tr=G.trace(axis1=1,axis2=2)
        norm=(G*G).sum((1,2))
        p=self.p
        defects=1-tr**2/(p*norm)
        if details:
            return defects,tr/p,G
        I=np.eye(p)
        if mode=='free':
            val=defects.mean()
            R=(2*tr/(p*norm))[:,None,None]*((tr/norm)[:,None,None]*G-I)
        elif mode=='iso':
            val=((G-I)**2).sum()/(p*len(G))
            R=2*(G-I)/p
        else: raise ValueError(mode)
        D=2*(R@W)/len(G)
        dB=(D-(D*y[:,None]).sum(2,keepdims=True)*y[:,None])/t[:,:,None]
        dy=-((D*c[:,:,None]+B*(D*y[:,None]).sum(2,keepdims=True)).sum(1))/t
        dZ=(dy-y*((dy*y).sum(1,keepdims=True)+(D*W).sum((1,2))[:,None]))/t
        grad=dZ.T@self.U+dB.reshape(-1,len(A)).T@self.V.reshape(-1,A.shape[1])
        return val,grad


def log_dist(Y,r,q,ids):
    """Log distance and derivative multiplier for the squared Euclidean chord."""
    delta=Y[q,None]-Y[ids]
    w=np.sinh(r[q,None])*np.sinh(r[ids])
    H=np.sinh(.5*(r[q,None]-r[ids]))**2+.25*w*(delta**2).sum(2)
    if np.min(H)<=0:raise ValueError('duplicate projected points')
    d=2*np.arcsinh(np.sqrt(H))
    return np.log(d),delta,.5*w/(np.sqrt(H*(1+H))*d)


def violation(z,margin):
    # Rows sorted by original rank. Negatives are independently sorted in output.
    s,m=z.shape
    val=0.;G=np.zeros_like(z);i=np.arange(s)[:,None]
    for k in (5,10):
        a=np.argsort(-z[:,:k],axis=1)
        b=k+np.argsort(z[:,k:],axis=1)[:,:k]
        g=margin+z[i,a]-z[i,b]
        c=.4/(s*k*margin)
        val+=c*np.maximum(0,g).sum()
        v=c*(g>0)
        G[i,a]+=v;G[i,b]-=v
    a,b=np.triu_indices(10,1)
    g=margin+z[:,a]-z[:,b]
    c=.2/(s*len(a)*margin)
    v=c*(g>0)
    val+=c*np.maximum(0,g).sum()
    np.add.at(G,(i,a),v);np.add.at(G,(i,b),-v)
    return val,G


class Problem:
    def __init__(self,U,r,q,k,p=4):
        self.U=U;self.r=r;self.q=q
        self.i=np.arange(len(q))[:,None]
        D=distance(U[q],r[q],U,r)
        D[self.i[:,0],q]=np.inf
        self.N=shortlists(D,20)
        self.true=log_dist(U,r,q,self.N)[0]
        self.diff=Differential(U,r,q,self.N,min(k-1,p))
        self.s=np.sinh(r)
        self.base=np.sinh(.5*(r[q,None]-r))**2
        self.weight=.5*self.s[q,None]*self.s

    def active(self,Y):
        # Ten closest outsiders among all documents. Top 5 outsiders can
        # include true ranks 6..10, which are already stored separately.
        H=self.base+self.weight*(1-Y[self.q]@Y.T)
        H[self.i[:,0],self.q]=np.inf
        H[self.i,self.N[:,:10]]=np.inf
        return np.c_[self.N[:,:10],shortlists(H,10)]

    def objective(self,A,mode='free',rank=0.,margin=.04):
        if mode in ['balanced','balanced_fixed']:
            if not hasattr(self,'base_loss'):
                self.base_loss=DistanceProblem(self.U,self.r,self.q)
            v,g=self.base_loss.loss(A.ravel())
            z,d=self.objective(A,'free' if mode=='balanced' else 'fixed',rank,margin)
            return z+.1*v,d+.1*g.reshape(A.shape)
        if mode in ['differential','isometry']:
            return self.diff.compute(A,'iso' if mode=='isometry' else 'free')
        X=self.U@A.T;t=np.linalg.norm(X,axis=1,keepdims=True);Y=X/t
        val=0.;dY=np.zeros_like(Y)
        def push(indices,G,d,w):
            h=(w*G)[:,:,None]*d
            dY[self.q]+=h.sum(1)
            np.add.at(dY,indices,-h)
        if mode!='rank':
            z,d,w=log_dist(Y,self.r,self.q,self.N)
            e=z-self.true
            if mode=='free':e=e-e.mean(1,keepdims=True)
            elif mode!='fixed':raise ValueError(mode)
            val+=np.mean(e**2)
            push(self.N,2*e/e.size,d,w)
        if rank:
            inds=self.active(Y)
            z,d,w=log_dist(Y,self.r,self.q,inds)
            v,G=violation(z,margin)
            val+=rank*v
            push(inds,rank*G,d,w)
        return val,((dY-(dY*Y).sum(1,keepdims=True)*Y)/t).T@self.U

    def optimize(self,A0,mode='free',rank=0.,reg=.01,steps=24,margin=.04):
        coef=reg/np.sum(A0*A0)
        def fun(x):
            A=x.reshape(A0.shape)
            v,g=self.objective(A,mode,rank,margin)
            return v+coef*np.sum((A-A0)**2),(g+2*coef*(A-A0)).ravel()
        res=minimize(fun,A0.ravel(),jac=True,method='L-BFGS-B',
                     options=dict(maxiter=steps,maxcor=8,ftol=1.e-12,gtol=1.e-9))
        if not np.isfinite(res.fun):raise ValueError('nonfinite objective')
        return res.x.reshape(A0.shape),res


CONFIG={'Metric':('differential',0.,.1),'IsoMetric':('isometry',0.,.1),
        'Ratio':('free',0.,.01),'Absolute':('fixed',0.,.01),
        'RatioRank':('free',.01,.01),'AbsoluteRank':('fixed',.01,.01),
        'Rank':('rank',.01,.01),'Balanced':('balanced',.01,.01),'BalancedFixed':('balanced_fixed',.01,.01)}


def fit(U,r,k,seed=0,method='RatioRank',steps=24,anchors=96):
    q=np.random.default_rng(seed+5090).choice(len(U),min(anchors,len(U)),replace=False)
    _,W,_=spectral(U,k)
    return Problem(U,r,q,k).optimize(W,*CONFIG[method],steps=steps)[0]
