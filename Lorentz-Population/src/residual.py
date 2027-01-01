"""Keep exact spatial coordinates and compress the orthogonal block."""
import numpy as np
from .geometry import lift, norm, unit
from .isotropic import mean_projection, fit_law


def scores(eigenvalues,k):
    """Model scores for nested leading subspaces. Exact for a uniform tail."""
    d=len(eigenvalues)
    if not 1<=k<d:
        raise ValueError('Require 1 <= k < d')
    costs=[]
    for p in range(k):
        D,K=d-p,k-p
        h=mean_projection(D,K)
        c=1/D+1/K-2*h*h/K
        costs.append(c*sum(eigenvalues[p:])**2)
    return np.array(costs)


def basis(x,k,seed,p=None,balanced=False):
    v=x[:,1:]
    d=v.shape[1]
    if balanced:
        v=v/x[:,:1]
    a,q=np.linalg.eigh(v.T@v/len(v))
    values=np.maximum(a[::-1],0)
    costs=scores(values,k)
    if p is None:
        p=int(costs.argmin())
    if not 0<=p<k:
        raise ValueError('Require 0 <= head size < k')
    head=q[:,::-1][:,:p]
    g=np.random.default_rng(seed).normal(size=(d,k))
    tail=g[:,:k-p]
    frame=np.linalg.qr(tail-head@(head.T@tail))[0]
    return head,frame,costs


def residual(x,head):
    v=x[:,1:]
    h=v@head
    e=v-h@head.T
    beta=np.hypot(1,norm(h))
    return h,e,beta


def fit_residual(x,head,frame,groups=12,balanced=False):
    """Quadrature for the radius law tilted by 1+||head||^2."""
    _,e,beta=residual(x,head)
    s=norm(e)/beta
    if balanced:
        beta=beta/x[:,0]
    ids=np.flatnonzero(s>0)
    if len(ids)==0:
        raise ValueError('Zero residuals admit the exact head map')
    order=ids[np.argsort(s[ids])]
    blocks=np.array_split(order,min(len(ids),groups))
    weights=[beta[i]@beta[i] for i in blocks]
    nodes=[np.sqrt(np.average(s[i]**2,weights=beta[i]**2)) for i in blocks]
    return fit_law(head.shape[0]-head.shape[1],frame.shape[1],nodes,weights,count=24)


def compress(x,head,frame,law=None):
    from .isotropic import profile
    h,e,beta=residual(x,head)
    z=e@frame
    length=norm(e)
    if law is not None:
        r=norm(unit(e)@frame)
        length=np.where(length>0,beta*profile(law.a,law.b,length/beta,r),0.)
    return lift(np.column_stack((h,length[:,None]*unit(z))))
