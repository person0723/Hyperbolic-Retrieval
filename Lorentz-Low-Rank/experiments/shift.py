"""Radius shift stress test. Disjoint calibration and test halves in each band."""
from pathlib import Path
import numpy as np
import pandas as pd
from .chords import split, HASHES
from src.geometry import project, angular_map, unit, norm
from src.chords import geodesic_data, budget_alpha, klein, exposure, regression, neighbors, scores, recall, fit_segment, blend


def trial(name, seed, cache='../data'):
    x, cal, q, k = split(name,seed,cache)
    pool = np.vstack([cal,q])
    order = np.argsort(pool[:,0],kind='stable')
    # Randomize order within each half. For odd sizes omit the middle row.
    m = min(128,len(pool)//4)
    rng = np.random.default_rng(9000+seed)
    bands = {'inner':pool[rng.permutation(order[:len(pool)//2])[:2*m]],
             'outer':pool[rng.permutation(order[-(len(pool)//2):])[:2*m]]}
    p = angular_map(x,k)
    y = project(x,p)
    y[:,0] = x[:,0]
    transform = regression(x,y,exposure(x,10))

    def arrays(w, exclude=False):
        orig = scores(x,klein(w))
        a,b = unit(w[:,1:]@p)*norm(klein(w))[:,None],transform(w)
        left,right = scores(y,a),scores(y,b)
        if exclude:
            for g in [orig,left,right]:
                np.fill_diagonal(g,1e12)
        return left,right,neighbors(orig,10),geodesic_data(a,b)

    alphas = {'PCA':0., 'Self':fit_segment(*arrays(x[:m],True)[:3]).alpha}
    for key,w in bands.items():
        a,b,target,geo = arrays(w[:m])
        alphas[key] = fit_segment(a,b,target).alpha
        alphas[key+'-budget'] = fit_segment(a,b,target,budget=geo).alpha
    for key,w in bands.items():
        left,right,target,geo = arrays(w[m:])
        for source,a in alphas.items():
            coef = budget_alpha(a,*geo)[:,None] if source.endswith("-budget") else a
            r10 = recall(target,neighbors(blend(left,right,coef),10)).mean()
            yield dict(case=name,seed=seed,m=m,band=key,source=source,parameter=a,r10=r10,
                       mean_radius=np.arccosh(w[m:,0]).mean())


if __name__=='__main__':
    out = Path('results/query')
    out.mkdir(parents=True,exist_ok=True)
    df = pd.DataFrame(row for case in HASHES for seed in [*range(1000,1020),*range(2000,2020)]
                      for row in trial(case,seed))
    df.to_csv(out/'shift.csv',index=False,float_format='%.12g')
    print(df[df.seed>=2000].pivot_table(index=['case','band'],columns='source',values='r10'))
