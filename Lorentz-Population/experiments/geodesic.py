"""Deterministic quadrature and independent antithetic shell checks."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from src.geodesic import (Shell,coefficients,crossing,crossing_expansion,
                          leading_risk,rule)

OUT=Path('results/geodesic')


def curves(d,k,n):
    sh=Shell(d,k,n)
    rc=crossing(d,k,n)
    for r in [.25,.5,np.arcsinh(1.),1.,1.5,2.,3.5,6.]:
        sh.radius(r)
        v=sh.common()
        p=sh.fit()
        approx=rule(r,d,k,sh.R)
        a,c,H=coefficients(r)
        best,local=sh.risk(v),sh.risk(p)
        yield dict(d=d,k=k,n=n,r=r,crossing=rc,critical_approx=crossing_expansion(d,k),
                   common=v,prediction=rule(r,d,k),hard=sh.risk(0.),scalar=best,
                   profile=local,explicit=sh.risk(approx),leading=leading_risk(r,d,k),
                   gain=(best-local)*d**3,theory=H*c*c*(d/k-1),
                   profile_error=np.sqrt(sh.w@(p-approx)**2),
                   grad=np.max(np.abs(sh.gradient(p))))


def independent(d,k,seed,sh,size=12000):
    rng=np.random.default_rng(seed)
    x,y=rng.beta(k/2,(d-k)/2,size=(2,size))
    t=2*rng.beta((k-1)/2,(k-1)/2,size)-1
    v=2*rng.beta((d-k-1)/2,(d-k-1)/2,size)-1
    c=np.sqrt(x*y)*t+np.sqrt((1-x)*(1-y))*v
    rx,ry=np.sqrt(x),np.sqrt(y)
    # The two signs form one antithetic observation.
    X=np.sqrt((1-np.r_[c,-c])/2)
    Y=np.sqrt((1-np.r_[t,-t])/2)
    for r in [.5,2.,3.5]:
        A=np.arcsinh(np.sinh(r)*X)
        B=np.arcsinh(np.sinh(r)*Y)
        z=sh.radius(r).common()
        loss=(B/A-1)**2
        scalar=(np.arcsinh(np.exp(z)*np.sinh(r)*Y)/A-1)**2
        def risk(p,q):
            u=np.sinh(r)*np.exp(p)
            w=np.sinh(r)*np.exp(q)
            a=np.sinh(.5*(np.arcsinh(u)-np.arcsinh(w)))**2
            return (np.arcsinh(np.sqrt(np.tile(a,2)+np.tile(u*w,2)*Y*Y))/A-1)**2
        candidate=risk(rule(r,d,k,rx),rule(r,d,k,ry))
        c0=rule(r,d,k)
        adapted=risk(rule(r,d,k,rx)+z-c0,rule(r,d,k,ry)+z-c0)
        yield dict(d=d,k=k,r=r,seed=seed,n=size,hard=loss.mean(),
                   hard_minus_scalar=(loss-scalar).mean(),
                   scalar_minus_explicit=(scalar-candidate).mean(),
                   scalar_minus_centered=(scalar-adapted).mean(),
                   hard_minus_explicit=(loss-candidate).mean(),
                   slope=np.mean((B-A)*np.tanh(B)/A**2))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    dims=[(4*k,k) for k in (4,8,16,32,64,128,256,512)]+[(32,4),(32,16),(64,32),(128,16)]
    df=pd.DataFrame(row for d,k in dims for n in (12,20,32) for row in curves(d,k,n))
    df.to_csv(OUT/'curves.csv',index=False,float_format='%.15g')
    print('Curves',len(df),flush=True)
    rows=[]
    for d,k in [(16,4),(32,8),(64,16),(128,32)]:
        sh=Shell(d,k,24)
        for seed in range(11000,11032):
            rows.extend(independent(d,k,seed,sh))
    mc=pd.DataFrame(rows)
    mc.to_csv(OUT/'pairs.csv',index=False,float_format='%.14g')
    means=mc.groupby(['d','k','r']).mean().drop(columns=['seed','n'])
    half=mc.groupby(['d','k','r']).sem()[means.columns]*t.ppf(.975,31)
    means.join(half.add_suffix('_half')).to_csv(OUT/'paired.csv',float_format='%.14g')
    print(means.to_string())


if __name__=='__main__':
    main()
