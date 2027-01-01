"""Two-dimensional target. Resolve very small projected angles on a log grid."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from src.geodesic import beta_nodes


def angular(order):
    nodes,w=np.polynomial.legendre.leggauss(order)
    bounds=np.r_[0.,10.**np.arange(-10,1),np.pi]
    left,right=bounds[:-1,None],bounds[1:,None]
    return ((left+right+(right-left)*nodes)/2).ravel(),((right-left)*w/(2*np.pi)).ravel()


def trial(d,r,n,order):
    u,w=beta_nodes(1,(d-2)/2,n)
    a,v=beta_nodes((d-3)/2,(d-3)/2,n)
    rho=2*a-1
    prob=np.arccos(rho)/np.pi
    weights=np.outer(w,w)[:,:,None]*v
    f=np.sqrt(np.outer(u,u))[:,:,None]
    base=(1-f-np.sqrt(np.outer(1-u,1-u))[:,:,None]*rho)/2
    angle,p=angular(order)
    y=np.sin(angle/2)
    s=np.sinh(r)
    def moments(t):
        inv=1/np.arcsinh(s*np.sqrt(base+f*t*t))
        b=weights*inv
        return b.sum(),(b*inv).sum(),(b*prob).sum(),(b*inv*prob).sum()
    A,B,C,D=np.array([moments(t) for t in y]).T
    def slope(z):
        b=np.arcsinh(np.exp(z)*y)
        return p@((B*b-A)*np.tanh(b))
    S=np.exp(brentq(slope,np.log(s)-3,np.log(s)+3))
    coeff=2*S/(1+S*S)/np.pi*moments(0.)[2]
    Y=np.longdouble(y)*S
    b=np.arcsinh(Y)
    risk=p@(B*b*b-2*A*b+1)
    for eps in [.2,.1,.05,.02,.01,.001,.0001,1e-5,1e-6,1e-7]:
        e=np.longdouble(eps)
        x1,x2=S*np.exp(e),S*np.exp(-e)
        # cosh(r1-r2)-1 = (x1-x2)^2/(t1*t2+x1*x2+1)
        m2=(2*S*np.sinh(e))**2/(2*(np.hypot(1,x1)*np.hypot(1,x2)+S*S+1))
        q=np.sqrt(Y**2+m2)
        # Stable difference asinh(q)-asinh(Y) by rationalizing sinh of it.
        delta=np.arcsinh(m2/(q*np.hypot(1,Y)+Y*np.hypot(1,q)))
        opposite=delta*(D*(2*b+delta)-2*C)
        same=0.
        for sign in [-1,1]:
            z=Y*np.exp(sign*e)
            dz=np.arcsinh(Y*Y*np.expm1(2*sign*e)/(z*np.hypot(1,Y)+Y*np.hypot(1,z)))
            same=same+.5*dz*((B-D)*(2*b+dz)-2*(A-C))
        gain=float(-p@(opposite+same))
        yield dict(d=d,r=r,n=n,order=order,eps=eps,S=S,baseline=float(risk),
                   gain=gain,predicted=coeff,scaled=gain/eps**2/np.log(1/eps))


if __name__=='__main__':
    df=pd.DataFrame(row for n,order in [(14,10),(24,16),(36,24)] for d in [8,32]
                    for r in [.5,2.,3.5] for row in trial(d,r,n,order))
    path=Path('results/geodesic')
    path.mkdir(exist_ok=True,parents=True)
    df.to_csv(path/'circle.csv',index=False,float_format='%.14g')
    print(df.query('n==36 and d==8 and r==2').to_string(index=False))
