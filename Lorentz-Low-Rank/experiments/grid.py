"""Nine-point grid on the same affine segment, with no test feedback."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .chords import split, measures, CASES_NEW
from src.geometry import angular_map, norm, unit, project
from src.chords import klein, scores, neighbors, recall, exposure, regression, blend


def grid_trial(case, seed, cache):
    x, cal, q, k = split(case, seed, cache)
    p = angular_map(x,k)
    y = project(x,p)
    y[:,0] = x[:,0]
    fun = regression(x,y,exposure(x,10))
    def base(w):
        return unit(w[:,1:]@p)*norm(klein(w))[:,None]
    a,b=scores(y,base(cal)),scores(y,fun(cal))
    good=neighbors(scores(x,klein(cal)),10)
    grid=np.linspace(0,1,9)
    vals=[recall(good,neighbors(blend(a,b,t),10)).mean() for t in grid]
    j=np.argmax(vals)
    guess=scores(y,blend(base(q),fun(q),grid[j]))
    return dict(case=case,seed=seed,alpha=grid[j],cal10=vals[j],
                **measures(scores(x,klein(q)),guess))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',default='../data')
    ap.add_argument('--out',default='results/query')
    ap.add_argument('--count',type=int,default=20)
    ap.add_argument('--cases',nargs='+',default=CASES_NEW)
    args=ap.parse_args()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    rows=[grid_trial(name,seed,args.cache) for name in args.cases
          for seed in range(1000,1000+args.count)]
    pd.DataFrame(rows).to_csv(out/'grid.csv',index=False,float_format='%.12g')
