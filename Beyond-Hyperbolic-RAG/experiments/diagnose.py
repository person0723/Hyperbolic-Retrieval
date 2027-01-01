"""Independent geometry checks. No relevance labels enter any diagnostic."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from src.corpus import SETS, cached, corpus
from experiments.wordnet import nouns


def pairwise(x):
    y = x / np.linalg.norm(x, axis=1, keepdims=True)
    return cdist(y, y)


def tree(n):
    i = np.arange(1, n)
    return shortest_path(
        csr_matrix((np.ones(n - 1), (i, (i - 1) // 2)), shape=(n, n)),
        directed=False,
        unweighted=True,
    )


def product(D):
    return np.hypot(np.repeat(np.repeat(D, len(D), 0), len(D), 1), np.tile(D, D.shape))


def means(key):
    x, _, ofs = cached(key)
    return np.array([z.mean(0) for z in np.split(x, ofs[1:-1])])


def quartets(D, idx):
    a, b, c, d = idx.T
    sums = np.sort([D[a, b] + D[c, d], D[a, c] + D[b, d], D[a, d] + D[b, c]], axis=0)
    return (sums[2] - sums[1]) / 2


def strain(D, t):
    # Relaxed lower bound in cosh coordinates. Ignore the diagonal constraint.
    C = np.cosh(t * D)
    s = np.linalg.eigvalsh(C)
    return np.linalg.norm(s[:-1].clip(0)) / np.linalg.norm(s)


def diagnostics(label, D):
    rng = np.random.default_rng(187)
    n = len(D)
    np.fill_diagonal(D, 0)
    D = D / np.median(D[np.triu_indices(n, 1)])
    perm = rng.permutation(n)
    D = D[perm][:, perm]
    tmp = D.copy()
    np.fill_diagonal(tmp, np.inf)
    order = tmp.argsort(kind="stable")
    ix = rng.integers(n, size=(40000, 4))
    ix = ix[(np.diff(np.sort(ix), axis=1) > 0).all(axis=1)][:30000]
    delta = quartets(D, ix)
    stats = dict(
        sample=label,
        n=n,
        d95=np.percentile(delta, 95),
        dmax=delta.max(),
        cv=np.std(D[np.triu_indices(n, 1)]) / np.mean(D[np.triu_indices(n, 1)]),
    )
    sub = D[:256, :256]
    for t in (0.5, 1, 2):
        stats["strain" + str(t)] = strain(sub, t)
    if label not in ("tree", "two_trees", "taxonomy"):
        distances = np.take_along_axis(D, order[:, :20], axis=1)
        good = distances[:, 0] > 1e-7
        for k in (10, 20):
            v = distances[good, :k]
            idim = (k - 2) / np.log(v[:, -1:] / v[:, :-1]).sum(1).clip(1e-10)
            for p in (10, 50, 90):
                stats[f"id{k}_p{p}"] = np.percentile(idim, p)
    for k in (5, 10):
        neigh = order[:, :k]
        g = csr_matrix(
            (np.ones(n * k), (np.repeat(np.arange(n), k), neigh.ravel())), shape=(n, n)
        )
        hop = shortest_path(g, directed=False, unweighted=True)
        values = []
        for i, row in enumerate(neigh):
            for j in row:
                cost = hop[np.ix_(row, neigh[j])]
                values.append(1 - cost[linear_sum_assignment(cost)].mean())
        for p in (10, 50, 90):
            stats[f"orc{k}_p{p}"] = np.percentile(values, p)
        stats[f"orc{k}_mean"] = np.mean(values)
        stats[f"orc{k}_positive"] = np.mean(np.array(values) > 0)
    return stats


def main():
    wn, _ = nouns()
    gloss = means("gloss")
    gd = pairwise(gloss)
    ix = np.triu_indices(len(wn), 1)
    depth = wn[0]
    npd = np.linalg.norm(gloss, axis=1)
    pd.DataFrame(
        [
            dict(
                depth_norm_rho=spearmanr(depth, npd).statistic,
                graph_chord_rho=spearmanr(wn[ix], gd[ix]).statistic,
                n=len(depth),
                max_depth=depth.max(),
            )
        ]
    ).to_csv("results/wordnet.csv", index=False)
    panels = dict(
        tree=tree(1023),
        two_trees=product(tree(31)),
        taxonomy=wn,
        gloss=gd,
        isotropic=pairwise(np.random.default_rng(91).normal(size=(1024, 384))),
    )
    for name in SETS:
        docs, _, _ = corpus(name)
        ids = np.random.default_rng(102).choice(len(docs), 1024, replace=False)
        tf = TfidfVectorizer().fit_transform(docs.values())[ids]
        panels[name + "_lexical"] = np.sqrt(
            np.maximum(2 - 2 * (tf @ tf.T).toarray(), 0)
        )
        panels[name + "_dense"] = pairwise(means(name + "_titles")[ids])
    pd.DataFrame([diagnostics(k, v) for k, v in panels.items()]).to_csv(
        "results/geometry.csv", index=False
    )


if __name__ == "__main__":
    main()
