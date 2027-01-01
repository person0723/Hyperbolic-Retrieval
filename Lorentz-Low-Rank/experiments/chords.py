"""Paired frozen-index comparison. All fitted coefficients use calibration only."""
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import t as student
from .real import HASHES, frozen
from .data import CASES, sample
from src.strain import insertion
from src.geometry import angular_map, project, unit, norm
from src.chords import (fit_segment, exposure, regression, klein, blend, scores,
                        neighbors, recall)

CASES_NEW = list(HASHES)+['varied','fixed','clusters','anisotropic','bimodal',
                          'flat','curved','balanced','unbalanced']


def split(name, seed, cache):
    if name in HASHES:
        xx = np.random.default_rng(seed).permutation(frozen(name, cache))
        n = int(.6*len(xx))
        m = min(128, int(.2*len(xx)))
        return xx[:n], xx[n:n+m], xx[n+m:], 5 if name=='mammal' else 12
    # Randomize after generation to allocate the same 128/64/64 rows
    # for all simulated generators, including the two finite trees.
    _, d, k, c, kind = CASES[name]
    x, q, _ = sample((224,d,k,c,kind), seed)
    xx = np.random.default_rng(seed+7000).permutation(np.vstack((x,q)))
    return xx[:128], xx[128:192], xx[192:], k


def measures(truth, guess):
    out = {}
    for h in (5, 10):
        out['r'+str(h)] = recall(neighbors(truth,h), neighbors(guess,h)).mean()
    return out


def trial(name, seed, cache, selfcal=True):
    x, cal, q, k = split(name, seed, cache)
    p = angular_map(x, k)
    y = project(x, p)
    y[:, 0] = x[:, 0]
    f = regression(x, y, exposure(x, 10))
    fixed = regression(x, y, x[:, 0]**-4)
    def endpoints(w):
        base = unit(w[:, 1:] @ p)*norm(klein(w))[:, None]
        return base, {'exposure': f(w), 'power2':fixed(w), 'ray':base*1e-5}
    target = scores(x, klein(q))
    u, ends = endpoints(q)
    g = np.random.default_rng(seed+4000).normal(size=p.shape)/np.sqrt(k)
    rap = scores(project(x,g),klein(project(q,g)))
    K = np.linalg.svd(klein(x), full_matrices=False)[2][:k-1].T
    ahp = x[:, 0] - (klein(q)@K) @ (x[:, 1:]@K).T
    p2 = insertion(x,y,True,x[:, 0]**-2)
    base = scores(y,u)
    rows = []
    def save(method, guess, **extra):
        rows.append(dict(case=name, seed=seed, n=len(x), m=len(cal), test=len(q),
                         d=x.shape[1]-1, k=k, method=method,
                         **measures(target,guess), **extra))
    save('RAP',rap)
    save('PCA',base)
    save('AHP',ahp)
    save('sphere-p2',scores(y,klein(p2(q))))
    save('raw-exposure',scores(y,ends['exposure']))
    save('raw-power2',scores(y,ends['power2']))
    for label, anchors in [('cal',cal),('self',x[:len(cal)])]:
        if label=='self' and not selfcal:
            continue
        start, directions = endpoints(anchors)
        orig = scores(x,klein(anchors))
        left = scores(y,start)
        if label=='self':
            # A finite sentinel always above every candidate, on both endpoints.
            np.fill_diagonal(orig,1e12)
            np.fill_diagonal(left,1e12)
        good = neighbors(orig,10)
        choices=[]
        for key, direction in directions.items():
            right = scores(y,direction)
            if label=='self':
                np.fill_diagonal(right,1e12)
            tic = time.perf_counter()
            opt = fit_segment(left,right,good)
            elapsed = time.perf_counter()-tic
            measured = recall(good,neighbors(blend(left,right,opt.alpha),10)).mean()
            test = scores(y, blend(u,ends[key],opt.alpha))
            res = dict(alpha=opt.alpha, cal10=opt.value, replay=measured,
                       isolated=int(opt.isolated), events=opt.events, seconds=elapsed)
            choices.append((opt.value,key,test,res))
            save(label+'-'+key,test,**res)
        _, key, test, res = max(choices,key=lambda item:item[0])
        save(label+'-best',test,chosen=key,**res)
    return rows


def summarize(df):
    rows=[]
    for case, group in df.groupby('case'):
        table=group.pivot(index='seed',columns='method',values='r10')
        for method in table:
            z=group[group.method==method]
            row=dict(case=case,method=method,r5=z.r5.mean(),r10=z.r10.mean(),
                     alpha=z.alpha.mean(),cal10=z.cal10.mean())
            for ref in ['PCA','AHP','sphere-p2','cal-power2','cal-ray']:
                d=table[method]-table[ref]
                row['vs_'+ref]=d.mean()
                row['half_'+ref]=student.ppf(.975,len(d)-1)*d.sem() if len(d)>1 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--cases',nargs='+',default=CASES_NEW)
    ap.add_argument('--start',type=int,default=1000)
    ap.add_argument('--count',type=int,default=20)
    ap.add_argument('--cache',default='../data')
    ap.add_argument('--out',default='results/query')
    args=ap.parse_args()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    for case in args.cases:
        rows=[]
        for s in range(args.start,args.start+args.count):
            rows.extend(trial(case,s,args.cache))
        df=pd.DataFrame(rows)
        df.to_csv(out/(case+'.csv'),index=False,float_format='%.12g')
        print(case,df.groupby('method').r10.mean().round(3).to_dict(),
              'max replay gap', (df.cal10-df.replay).abs().max(),flush=True)
    df=pd.concat([pd.read_csv(out/(key+'.csv')) for key in args.cases])
    summarize(df).to_csv(out/'summary.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    main()
