"""Relative geodesic stress on an isotropic hyperbolic shell. All radii dimensionless."""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, root
from .isotropic import mean_projection


def beta_nodes(a,b,n):
    """Probability Gauss-Jacobi quadrature on [0,1], avoiding large normalizers."""
    if min(a,b)<=0 or n<2:
        raise ValueError('Invalid beta parameters or order')
    j=np.arange(n,dtype=float)
    s=2*j+a+b-2
    diag=np.empty(n)
    diag[0]=(a-b)/(a+b)
    diag[1:]=(a-b)*(a+b-2)/(s[1:]*(s[1:]+2))
    i=j[1:]
    v=s[1:]
    ratio=(i+a+b-2).copy()
    ratio[0]=1
    ratio[1:]/=(v[1:]-1)
    off=2*np.sqrt(i*(i+a-1)*(i+b-1)*ratio/(v+1))/v
    x,Q=eigh_tridiagonal(diag,off)
    return (x+1)/2,Q[0]**2


def coefficients(r):
    b=np.arcsinh(np.sinh(r)/np.sqrt(2))
    h=np.tanh(b)
    return (1-3*h*h)/8, (1-h*h)/4+h/(2*b), (h/b)**2


def rule(r,d,k,R=None):
    """Approximate log multiplier of sinh(r). Without R, return common shift."""
    a,c,_=coefficients(r)
    p=-a*(1/k-1/d)
    if R is not None:
        m=mean_projection(d,k)
        p=p+2*c*m/k*(np.asarray(R)-m)
    return p


def predict(x,frame,adaptive=True):
    """Orthogonal shell rule. On mixtures this is a heuristic."""
    from .geometry import norm,unit,lift
    s=norm(x[:,1:])
    proj=unit(x[:,1:])@frame
    R=norm(proj) if adaptive else None
    p=rule(np.arcsinh(np.maximum(s,1e-15)),*frame.shape,R)
    return lift((s*np.exp(p))[:,None]*unit(proj))


class Shell:
    """Tensor product quadrature. Integrate the discarded angle out once."""
    def __init__(self,d,k,n=16):
        if not 2<=k<=d-2:
            raise ValueError('Need 2 <= k <= d-2')
        self.d,self.k,self.n=d,k,n
        a,self.w=beta_nodes(k/2,(d-k)/2,n)
        self.R=np.sqrt(a)
        tail=np.sqrt(1-a)
        self.T,self.tw=beta_nodes((k-1)/2,(k-1)/2,n)
        self.T=2*self.T-1
        v,vw=beta_nodes((d-k-1)/2,(d-k-1)/2,n)
        self.vw=vw
        c=np.outer(self.R,self.R)[:,:,None,None]*self.T[:,None]
        c=c+np.outer(tail,tail)[:,:,None,None]*(2*v-1)
        self.X=np.sqrt((1-c)/2)
        self.Y=np.sqrt((1-self.T)/2)
        self.weights=np.outer(self.w,self.w)[:,:,None]*self.tw

    def radius(self,r):
        self.r=r
        self.s=np.sinh(r)
        self.inv=1/(2*np.arcsinh(self.s*self.X))
        self.one=self.inv@self.vw
        self.two=(self.inv**2)@self.vw
        self.line1=np.einsum('i,j,ijt->t',self.w,self.w,self.one)
        self.line2=np.einsum('i,j,ijt->t',self.w,self.w,self.two)
        return self

    def slope(self,p=0.):
        z=np.arcsinh(np.exp(p)*self.s*self.Y)
        return 2*self.tw@((2*z*self.line2-self.line1)*np.tanh(z))

    def common(self):
        return brentq(self.slope,-2.,2.,xtol=1e-14)

    def geometry(self,p):
        s=np.broadcast_to(self.s*np.exp(p),self.R.shape)
        t=np.hypot(1,s)
        r=np.arcsinh(s)
        ss=np.outer(s,s)[:,:,None]
        sin2=np.sinh((r[:,None]-r[None,:])/2)**2
        D=2*np.arcsinh(np.sqrt(sin2[:,:,None]+ss*self.Y**2))
        Di=((s*s/t)[:,None,None]*t[None,:,None]-ss*self.T)/np.sinh(D)
        return D,Di

    def gradient(self,p):
        D,Di=self.geometry(p)
        return 4*np.einsum('ijt,j,t->i',(D*self.two-self.one)*Di,self.w,self.tw)

    def risk(self,p):
        D,_=self.geometry(p)
        return np.sum(
            self.weights*(((D[:,:,:,None]*self.inv-1)**2)@self.vw))

    def fit(self):
        sol=root(self.gradient,rule(self.r,self.d,self.k,self.R),tol=1e-11)
        if np.max(np.abs(self.gradient(sol.x)))>1e-10:
            raise ArithmeticError(sol.message)
        return sol.x


def crossing(d,k,n=16):
    sh=Shell(d,k,n)
    return brentq(lambda r:sh.radius(r).slope(),.1,3.,xtol=1e-13)


def crossing_expansion(d,k):
    """First finite-dimension correction for the local crossing of slope(0)."""
    r=np.arcsinh(1.)
    _,c,H=coefficients(r)
    gamma=d/k-1
    return r+6/np.sqrt(2)/d*(c/2+(5/3+np.sqrt(H))/12+11*gamma/72)


def leading_risk(r,d,k):
    return coefficients(r)[2]*(1/k-1/d)/4
