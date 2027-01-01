"""Exploratory second round, motivated by the SciFact length correlations."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from src.corpus import corpus, cached, SETS
from src.geometry import project, pool, idf, direction, norm, distances
from experiments.retrieve import SEEDS, evaluate, METRICS


def routes(name, seed, n):
    tok, ids, ofs = cached(name + "_titles")
    lookup = idf(ids, ofs, n)
    parts = []
    mat = project(seed) * (np.sqrt(2) / 7)
    for i in range(0, len(ofs) - 1, 64):
        r = ofs[i : i + 65]
        sl = slice(r[0], r[-1])
        a, b = np.hsplit(tok[sl] @ mat, 2)
        parts.append(
            np.stack(
                [
                    pool(a, r - r[0], strength=8),
                    pool(b, r - r[0], lookup[ids[sl]], strength=8),
                ],
                axis=1,
            )
        )
    return np.vstack(parts), np.diff(ofs)


def residuals(r, lengths, n):
    X = np.column_stack([np.ones(len(r)), np.log(lengths)])
    coef = np.linalg.lstsq(X[:n], np.log(r[:n]), rcond=None)[0]
    return np.log(r) - X @ coef, coef


def main():
    stats = []
    for name in SETS:
        docs, queries, qrels = corpus(name)
        n = len(docs)
        gold = np.array(
            [[qrels[q].get(d, 0) for d in docs] for q in queries], dtype="int8"
        )
        for seed in SEEDS:
            print(name, seed, flush=True)
            x, length = routes(name, seed, n)
            r = np.arcsinh(norm(x)).squeeze(-1)
            assert r.min() > 0
            err, coef = residuals(r, length, n)
            for label, logr in [
                ("Raw", np.log(r)),
                ("Length", err),
                ("Shrink", 0.25 * np.log(r)),
                ("Both", 0.25 * err),
                ("Unit", np.zeros_like(r)),
            ]:
                y = (
                    (direction(x) * np.sinh(np.exp(logr))[:, :, None])
                    .reshape(len(x), -1)
                    .astype("f4")
                )
                metrics, hub, peak = evaluate(distances(y[n:], y[:n], "HH"), gold)
                stats.append(
                    dict(
                        dataset=name,
                        seed=seed,
                        method=label,
                        **dict(zip(METRICS, metrics.mean(0))),
                        skew10=hub,
                        max10=peak,
                        intercept1=coef[0, 0],
                        intercept2=coef[0, 1],
                        slope1=coef[1, 0],
                        slope2=coef[1, 1],
                        residual_rho=spearmanr(*err[:n].T).statistic
                    )
                )
    pd.DataFrame(stats).to_csv("results/length.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
