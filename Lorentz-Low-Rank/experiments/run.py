"""Run from repository root with python -m experiments.run."""
import argparse
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from src.geometry import (angular_map, distance, gram, lift, norm, project,
                          spectral_map, certificate, relative_floor)
from src.fit import fit
from src.strain import insertion, strain_fit
from .data import CASES, sample

METHODS = ['RAP', 'tangent', 'PCA-RAP', 'Hydra', 'normalize', 'shift',
           'balanced-shift', 'Klein', 'shared', 'fixed', 'soft', 'free',
           'rank-fixed', 'rank-free', 'strain']


def train(x, k, a, name):
    status = {}
    if name in ('RAP', 'tangent', 'PCA-RAP', 'Klein'):
        if name in ('PCA-RAP', 'Klein'):
            a = angular_map(x, k, 'unit' if name == 'PCA-RAP' else 'klein')
        fun = lambda q: project(q, a, name == 'tangent')
    elif name in ('Hydra', 'normalize', 'shift', 'balanced-shift'):
        fun = spectral_map(x, k, name.lower().split('-')[0])
    else:
        if name == 'strain':
            y, status = strain_fit(x, k)
        else:
            y, fun, status = fit(x, k, name.split('-')[-1], order=.4 if 'rank' in name else 0.)
            if fun is not None:
                return y, fun, status
        return y, insertion(x, y, fixed='fixed' in name), status
    return fun(x), fun, status


def scores(x, y, q, z, c):
    d, e = distance(q, x)/np.sqrt(c), distance(z, y)/np.sqrt(c)
    if q is x:
        mask = ~np.eye(len(x), dtype=bool)
        d, e = (v[mask].reshape(len(x), -1) for v in (d, e))
    assert d.min() > 1e-7
    rel = np.abs(e/d - 1)
    a, b = (np.argsort(v, axis=1, kind='stable') for v in (d, e))
    def recall(h):
        return np.mean([len(set(i[:h]) & set(j[:h]))/h for i, j in zip(a, b)])
    # Vectorized tau-b with exact comparisons, evaluated one row at a time.
    u, v = np.triu_indices(d.shape[1], 1)
    def counts(i, j):
        diff, pred = i[u]-i[v], j[u]-j[v]
        p = diff*pred
        pos = np.count_nonzero(p > 0)
        den = np.count_nonzero(diff)
        return (pos-np.count_nonzero(p < 0))/np.sqrt(den*np.count_nonzero(pred)), pos/den
    tau, concord = np.mean([counts(i, j) for i, j in zip(d, e)], axis=0)
    return dict(mre=rel.mean(), worst=rel.max(), mae=np.abs(e-d).mean(),
                rmse_rel=np.sqrt(np.mean(rel**2)), r5=recall(5), r10=recall(10),
                tau=tau, order=concord,
                radial=np.mean(np.abs(np.arcsinh(norm(q[:, 1:])) -
                                      np.arcsinh(norm(z[:, 1:]))))/np.sqrt(c),
                local10=np.take_along_axis(rel, a[:, :10], axis=1).mean())


def trial(key):
    name, seed = key
    config = CASES[name]
    n, d, k, c, _ = config
    x, q, a = sample(config, seed)
    rows, checks = [], []
    w = 1/x[:, 0]
    for fixed in (False, True):
        for weight in (None, w):
            checks.append(dict(case=name, seed=seed, fixed=fixed, scaled=weight is not None,
                               lb=certificate(x, k, fixed, weight),
                               floor=relative_floor(x, k, fixed, weight)))
    for method in METHODS:
        tracemalloc.start()
        tic = time.perf_counter()
        y, fun, info = train(x, k, a, method)
        elapsed = time.perf_counter() - tic
        peak = tracemalloc.get_traced_memory()[1]/2**20
        tracemalloc.stop()
        err = gram(x, x)-gram(y, y)
        key = dict(case=name, seed=seed, method=method, n=n, d=d, k=k, c=c)
        rows.append(dict(**key, split='train', **scores(x, y, x, y, c),
                         fit_s=elapsed, peak_MiB=peak, strain=np.sum(err**2),
                         scaled=np.sum((err*np.outer(w, w))**2), **info))
        if fun is not None:
            tic = time.perf_counter()
            z = fun(q)
            us = (time.perf_counter()-tic)*1e6/len(q)
            rows.append(dict(**key, split='query', **scores(x, y, q, z, c),
                             query_us=us))
    return rows, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='+', default=list(CASES))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--out', default='results')
    args = parser.parse_args()
    keys = [(case, seed) for case in args.cases for seed in args.seeds]
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    rows, checks = [], []
    if args.jobs == 1:
        for key in keys:
            r, t = trial(key)
            rows.extend(r)
            checks.extend(t)
            print(key, flush=True)
            pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False, float_format='%.10g')
    else:
        with ProcessPoolExecutor(args.jobs) as executor:
            for key, (r, t) in zip(keys, executor.map(trial, keys)):
                rows.extend(r)
                checks.extend(t)
                print(key, flush=True)
    for file, data in [('metrics', rows), ('bounds', checks)]:
        pd.DataFrame(data).to_csv(out/(file+'.csv'), index=False, float_format='%.10g')


if __name__ == '__main__':
    main()
