"""Compare a common affine coefficient to a common arc-length fraction."""
from pathlib import Path
import numpy as np
import pandas as pd
from .chords import split, measures, CASES_NEW
from src.geometry import angular_map, norm, unit
from src.chords import (klein, scores, geodesic, geodesic_data, neighbors,
                        recall, exposure, regression, fit_segment)
from src.geometry import project


def arc_trial(case, seed, cache):
    x, cal, q, k = split(case, seed, cache)
    p = angular_map(x, k)
    y = project(x, p)
    y[:, 0] = x[:, 0]
    fun = regression(x, y, exposure(x, 10))
    def base(w):
        return unit(w[:, 1:] @ p)*norm(klein(w))[:, None]
    u, v = base(cal), fun(cal)
    target = neighbors(scores(x, klein(cal)),10)
    opt = fit_segment(scores(y,u),scores(y,v),target,geodesic_data(u,v))
    replay = recall(target,neighbors(scores(y,geodesic(u,v,opt.alpha)),10)).mean()
    guess = geodesic(base(q),fun(q),opt.alpha)
    return dict(case=case,seed=seed,fraction=opt.alpha,cal10=opt.value,replay=replay,
                **measures(scores(x,klein(q)),scores(y,guess)))


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',default='../data')
    ap.add_argument('--out',default='results/query')
    ap.add_argument('--count',type=int,default=20)
    ap.add_argument('--cases',nargs='+',default=CASES_NEW)
    args=ap.parse_args()
    rows=[]
    for case in args.cases:
        for seed in range(1000,1000+args.count):
            rows.append(arc_trial(case,seed,args.cache))
        print(case,flush=True)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'arc.csv',index=False,float_format='%.12g')


if __name__=='__main__':
    main()
