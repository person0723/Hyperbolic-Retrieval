"""Spectral head selection under the uniform-residual model."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.residual import basis,fit_residual,compress
from src.geometry import norm,project,angular_map,gram
from src.chords import neighbors,recall
from .chords import split,CASES_NEW


def trial(case,seed,cache='../data'):
    x,_,q,k=split(case,seed,cache)
    src=gram(q,x)
    real=np.arccosh(np.maximum(1,src))
    truth=neighbors(src,10)
    denom=np.mean(norm(q[:,1:])**2)*np.mean(norm(x[:,1:])**2)
    def evaluate(method,p,f,risk=np.nan):
        low=gram(f(q),f(x))
        return dict(case=case,seed=seed,method=method,p=p,
                    predicted=risk/denom,strain=np.mean((low-src)**2)/denom,
                    mre=np.mean(abs(np.arccosh(np.maximum(low,1))/real-1)),
                    r10=recall(truth,neighbors(low,10)).mean())
    pc=angular_map(x,k)
    yield evaluate('PCA',k,lambda v: project(v,pc))
    for name,p in [('Haar',0),('Half',k//2),('Spectral',None),('Balanced',None)]:
        bal=name=='Balanced'
        h,t,cost=basis(x,k,seed+10000,p=p,balanced=bal)
        j=h.shape[1]
        yield evaluate(name,j,lambda v:compress(v,h,t),cost[j] if not bal else np.nan)
        if name in ['Spectral','Balanced']:
            law=fit_residual(x,h,t,balanced=bal)
            yield evaluate(name+'-law',j,lambda v:compress(v,h,t,law))


if __name__=='__main__':
    df=pd.DataFrame(row for case in CASES_NEW for seed in [*range(4000,4020),*range(5000,5020)]
                    for row in trial(case,seed))
    path=Path('results/isotropic')
    path.mkdir(parents=True,exist_ok=True)
    df.to_csv(path/'residual.csv',index=False,float_format='%.13g')
    print(df.groupby(['case','method'])[['p','strain','mre','r10']].mean().round(5).to_string())
