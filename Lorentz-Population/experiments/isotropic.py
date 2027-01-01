"""Population brackets, independent-pair checks and off-model transfer."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from .chords import CASES_NEW, split
from src.geometry import gram, unit, norm, project, lift, angular_map, polar
from src.chords import neighbors, recall
from src.isotropic import fit_law, profile, mean_projection


def brackets():
    for d,k in [(32,1),(32,2),(32,4),(32,8),(32,16),(10,5),(50,12)]:
        for label,r in [('small',[.5]),('middle',[2.]),('large',[3.5]),
                        ('mix',[.5,2.,3.5])]:
            s = np.sinh(r)
            M = np.mean(s*s)
            h = mean_projection(d,k)
            lam = (1+1/d+np.hypot(1-1/d,2*h/np.sqrt(k)))/2
            alpha=np.sqrt((k+h*h)/(k+1))
            A=np.mean(np.hypot(1,s)*np.hypot(1,alpha*s))
            penalty=2*((1+M)*(1+alpha*alpha*M)-A*A)/M**2
            for n in (64,1024,8192):
                lo = fit_law(d,k,s,count=n,mode='rms')
                hi = fit_law(d,k,s,count=n,mode='mean')
                base = hi.fixed/M**2
                yield dict(d=d,k=k,law=label,n=n,fixed=base,
                           scale=base-(1-h*h)**2/(k*(k+1))+penalty,
                           lo=lo.lower/M**2,hi=hi.cost/M**2,
                           relative_gap=(hi.cost-lo.lower)/hi.cost,
                           a=hi.a,b=hi.b,residual=max(lo.residual,hi.residual),
                           boundary=1+1/d-lam**2/(1+1/k))


def haar(d,k,seed):
    g=np.random.default_rng(seed).normal(size=(d,k))
    return np.linalg.qr(g)[0],g/np.sqrt(k)


def trial(case,seed,cache):
    x,_,q,k=split(case,seed,cache)
    s=norm(x[:,1:])
    d=x.shape[1]-1
    p,g=haar(d,k,seed+4000)
    tic=time.perf_counter()
    # Approximate the empirical law by equal-count groups preserving mean s^2.
    nodes=np.array_split(np.sort(s),min(12,len(s)))
    law=fit_law(d,k,[np.sqrt(np.mean(v*v)) for v in nodes],
                [len(v) for v in nodes],count=24)
    fit_ms=(time.perf_counter()-tic)*1e3
    tic=time.perf_counter()
    pc=angular_map(x,k)
    pca_ms=(time.perf_counter()-tic)*1e3
    factor=np.sqrt((k+mean_projection(d,k)**2)/(k+1))
    orig=gram(q,x)
    target=neighbors(orig,10)
    dist=np.arccosh(np.maximum(orig,1.))
    for label,f in [('Gaussian',lambda v:project(v,g)),
                    ('Haar',lambda v:project(v,p)),
                    ('Haar-scale',lambda v:lift(factor*project(v,p)[:,1:])),
                    ('Haar-law',lambda v:law.transform(v,p)),
                    ('PCA',lambda v:project(v,pc)),
                    ('PCA-scale',lambda v:lift(factor*project(v,pc)[:,1:])),
                    ('PCA-law',lambda v:law.transform(v,pc))]:
        y=f(x)
        tic=time.perf_counter()
        low=f(q)
        us=(time.perf_counter()-tic)*1e6/len(q)
        pred=gram(low,y)
        est=neighbors(pred,10)
        rel=np.abs(np.arccosh(np.maximum(pred,1.))-dist)/dist
        yield dict(case=case,seed=seed,d=d,k=k,method=label,
                   strain=np.mean((orig-pred)**2)/(np.mean(s*s)*np.mean(norm(q[:,1:])**2)),
                   mre=rel.mean(),worst=rel.max(),
                   local10=np.take_along_axis(rel,target,axis=1).mean(),
                   radial=np.mean(abs(np.arccosh(q[:,0])-np.arccosh(low[:,0]))),
                   r5=recall(target[:,:5],est[:,:5]).mean(),r10=recall(target,est).mean(),
                   query_us=us,law_ms=fit_ms,pca_ms=pca_ms)


def independent():
    # No empirical refit, no repeated pairs. One frame per repetition.
    for k in [2,8,16]:
        d=32
        for r in [np.array([2.]),np.array([.5,2.,3.5])]:
            law=fit_law(d,k,np.sinh(r),count=1024,mode='mean')
            M=np.mean(np.sinh(r)**2)
            scale=np.sqrt((k+mean_projection(d,k)**2)/(k+1))
            for seed in range(20):
                rng=np.random.default_rng(5000+seed)
                p,g=haar(d,k,6000+seed)
                x=polar(rng.choice(r,20000),rng.normal(size=(20000,d)))
                def paired(y):
                    a,b=np.split(y,2)
                    return a[:,0]*b[:,0]-np.sum(a[:,1:]*b[:,1:],axis=1)
                source=paired(x)
                y=project(x,p)
                for method,z in [('Gaussian',project(x,g)),('Haar',y),
                                 ('scale',lift(scale*y[:,1:])),('law',law.transform(x,p))]:
                    yield dict(k=k,law='mix' if len(r)>1 else 'middle',
                               seed=seed,method=method,
                               cost=np.mean(((source-paired(z))/M)**2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='results/isotropic')
    ap.add_argument('--cache',default='../data')
    ap.add_argument('--parts',nargs='+',default=['transfer','brackets','independent'])
    ap.add_argument('--cases',nargs='+',default=CASES_NEW)
    ap.add_argument('--count',type=int,default=20)
    args=ap.parse_args()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    for name in args.parts:
        if name=='transfer':
            rows=(row for case in args.cases for seed in range(3000,3000+args.count)
                  for row in trial(case,seed,args.cache))
        else:
            rows={'brackets':brackets,'independent':independent}[name]()
        df=pd.DataFrame(rows)
        df.to_csv(out/(name+'.csv'),index=False,float_format='%.13g')
        print(name,len(df),flush=True)


if __name__=='__main__':
    main()
