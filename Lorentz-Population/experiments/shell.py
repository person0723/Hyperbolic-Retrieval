"""Common-radius population experiment with paired angular directions."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.geometry import unit, norm
from src.isotropic import shell_scales
from .isotropic import haar


def trial(k,seed,n=10000):
    d=32
    q,_=haar(d,k,seed+8000)
    u=unit(np.random.default_rng(9000+seed).normal(size=(2*n,d)))
    v=unit(u@q)
    x,y=norm(u[:n]-u[n:]), norm(v[:n]-v[n:])
    shrink,grow=shell_scales(d,k)
    for r in [.5,2.,3.5]:
        true=2*np.arcsinh(np.sinh(r)*x/2)
        for method,c in [('fixed',1.),('strain',shrink),('log',grow)]:
            pred=2*np.arcsinh(c*np.sinh(r)*y/2)
            yield dict(k=k,seed=seed,r=r,method=method,scale=c,
                       strain=np.mean((x*x-(c*y)**2)**2)/4,
                       logloss=np.mean(np.log(c*y/x)**2),
                       mre=np.mean(np.abs(pred/true-1)),
                       log_distance=np.mean(np.log(pred/true)**2))


if __name__=='__main__':
    path=Path('results/isotropic')
    path.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(row for k in [2,4,8,16] for seed in range(20) for row in trial(k,seed))
    df.to_csv(path/'shell.csv',index=False,float_format='%.13g')
    print(df.query('r==2').groupby(['k','method']).mean().round(6).to_string())
