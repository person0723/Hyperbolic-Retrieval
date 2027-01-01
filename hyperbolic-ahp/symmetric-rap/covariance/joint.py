"""Comparison probabilities for a shared, length-restored Gaussian residual sketch."""
import os,sys
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'spectrum'))
sys.path.insert(1,str(Path(__file__).resolve().parents[1]))
import numpy as np
from functools import lru_cache
from scipy.special import ndtr, ndtri, gammaincinv, roots_jacobi
from scipy.stats import qmc
from spectral import spectrum, allocation, gaussian_tail, keep_head


@lru_cache(None)
def nodes(m, bits, seed):
    u = qmc.Sobol(5, scramble=True,seed=seed).random_base2(bits).T
    def chi(d,p):
        return np.sqrt(2*gammaincinv(d/2,p)) if d else np.zeros_like(p)
    return (chi(m,u[0]), ndtri(u[1]), chi(m-1,u[2]), ndtri(u[3]),
            chi(m-2,u[4]),chi(m,u[3]),chi(m-1,u[4]))


def mixed(a,b,g,m,order=48):
    """Independent check via a two-dimensional Gauss-Jacobi integral."""
    t,w = roots_jacobi(order,(m-1)/2,-.5)
    x=(t[:,None]+1)*.5
    y=x.T
    w=w*2**(-m/2)
    D=1-g*g*x*y
    J=1-a*a*x-b*b*y+(2*a*b*g-g*g)*x*y
    v=(g-a*b)+m*(a-b*g*y)*(b-a*g*x)/D
    return w@(v/J/D**(m/2))@w/(2*np.pi)


def threshold_prob(da, db, corr, ca, cb, gap, m, bits=6, seed=913, independent=False):
    """da=1-a, db=1-b, corr=correlation conditional on the query.
    gap=Z_far-Z_near>0; ca,cb multiply the respective cosine perturbations.
    One Gaussian coordinate is integrated analytically. Inputs are 1D arrays.
    """
    R, z, L, t, W, S, M = nodes(m,bits,seed)
    da,db,corr,ca,cb,gap = [np.asarray(x).reshape(-1,1) for x in (da,db,corr,ca,cb,gap)]
    if np.any((da<=0)|(db<=0)|(da>=2)|(db>=2)|(cb<=0)):
        raise ValueError('Nondegenerate residual directions and positive scales required')
    sa=np.sqrt(da*(2-da))
    sb=np.sqrt(db*(2-db))
    U=(1-da)*R+sa*z
    V=sa*L
    T=np.sqrt(U*U+V*V)
    # Stable 1-cosine in the northern hemisphere.
    deficit=np.where(U>=0,(V/T)**2/(1+np.maximum(U,0)/T),1-U/T)
    # Swap iff R_b >= 1 - cut.
    cut=db-(gap+ca*(da-deficit))/cb
    if independent:
        loc=(1-db)*S
        sd=sb
        length=M
    else:
        s=np.sqrt(np.maximum(0,1-corr*corr))
        loc=(1-db)*R+sb*corr*z
        sd=sb*s
        length=np.sqrt((corr*L+s*t)**2+(s*W)**2)
    c=cut.clip(1.e-300,2-1.e-15)
    lim=sb*length*(1-c)/np.sqrt(c*(2-c))
    x=(loc-lim)/np.maximum(sd,1.e-100)
    p=np.where(cut<=0,0.,np.where(cut>=2,1.,ndtr(x)))
    return p.mean(1)


def params(E, r, q, i, j, gap):
    norm=np.linalg.norm(E,axis=1)
    if norm.min()<1.e-13:
        raise ValueError('Handle exact protected images separately')
    X=E/norm[:,None]
    u=X[q]
    def one(ids):
        v=X[ids]
        d=.5*np.sum((u-v)**2,axis=1)
        delta=v-(1-d[:,None])*u
        delta=delta/np.linalg.norm(delta,axis=1)[:,None]
        scale=np.sinh(r[q])*np.sinh(r[ids])*norm[q]*norm[ids]
        return d,delta,scale
    da,x,ca=one(i)
    db,y,cb=one(j)
    corr=np.sum(x*y,axis=1).clip(-1,1)
    if not np.isfinite(corr).all() or np.any(abs(corr)>=1):
        raise ValueError('Degenerate comparison')
    return da,db,corr,ca,cb,gap


def triples(U,r,ids,seed,count=8):
    """For each anchor sample 8 comparisons among top 10, then 8 across 10/11..20."""
    from model import distance,shortlists
    g=np.random.default_rng(seed)
    D=distance(U[ids],r[ids],U,r)
    D[np.arange(len(ids)),ids]=np.inf
    N=shortlists(D,20)
    x,y=np.triu_indices(10,1)
    a=g.integers(len(x),size=(len(ids),count))
    shape=(len(ids),count)
    left=np.c_[x[a],g.integers(10,size=shape)]
    right=np.c_[y[a],10+g.integers(10,size=shape)]
    q=np.repeat(ids,2*count)
    i=np.take_along_axis(N,left,1).ravel()
    j=np.take_along_axis(N,right,1).ravel()
    row=np.repeat(np.arange(len(ids)),2*count)
    lo=D[row,i]
    hi=D[row,j]
    gap=2*np.sinh(.5*(hi+lo))*np.sinh(.5*(hi-lo))
    if np.any(gap<=0): raise ValueError('Tied comparisons')
    return q,i,j,gap


def fit(U,r,k,seed,bits=6,count=8):
    """Train on in-corpus anchors. Return fixed eigenbasis and per-h objective curves."""
    lam,V=spectrum(U,r)
    h0=allocation(lam,k,np.inf)[0]
    ids=np.random.default_rng(seed+5090).choice(len(U),min(96,len(U)),replace=False)
    triple=triples(U,r,ids,seed+6200,count)
    E=U.copy()
    values=[]
    for h in range(k-1):
        p=params(E,r,*triple)
        row={}
        for independent,tag in [(True,'ind'),(False,'joint')]:
            v=threshold_prob(*p,k-h,bits,seed=seed+84500,independent=independent)
            inner,outer=v.reshape(len(ids),2,count).mean(axis=(0,2))
            row[tag]=v.mean()
            row[tag+'_inner']=inner
            row[tag+'_outer']=outer
        values.append(row)
        E-=(E@V[:,h])[:,None]*V[:,h]
    return V,h0,values


def train(U,r,k,seed=0,bits=6):
    V,h0,values=fit(U,r,k,seed,bits)
    h=int(np.argmin([x['joint'] for x in values]))
    G=np.random.default_rng(seed+99200).normal(size=(k,U.shape[1]))
    return gaussian_tail(V,h,G),h
