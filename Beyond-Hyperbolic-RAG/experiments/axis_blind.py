"""Find a candidate cut inside a prespecified, unlabeled union of descriptors."""

from collections import Counter
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from experiments.axis_data import annotations, states, OUT
from src.geometry import direction


def bottom(W):
    d = W.sum(1)
    if not (d > 0).all():
        raise ValueError("isolate")
    inv = 1 / np.sqrt(d)
    A = inv[:, None] * W * inv[None, :]
    e, v = np.linalg.eigh(A)
    return v[:, 0] * inv, e[:2]


def infer(x, rows, allowed, minimum=10):
    counts = Counter(k for row in rows for k in row if k in allowed)
    keys = sorted(k for k in counts if counts[k] >= minimum)
    loc = {k: i for i, k in enumerate(keys)}
    y = np.zeros((len(rows), len(keys)))
    for i, row in enumerate(rows):
        for k in row:
            if k in loc:
                y[i, loc[k]] = 1
    t = y.sum(1)
    weight = 2 / np.maximum(1, t * (t - 1))
    W = y.T @ (weight[:, None] * y)
    np.fill_diagonal(W, 0)
    _, labels = connected_components(W, directed=False)
    keep = labels == np.bincount(labels).argmax()
    y = y[:, keep]
    W = W[keep][:, keep]
    keys = np.array(keys)[keep]
    b, e = bottom(W)
    P = direction(y.T @ (x - x.mean(0)))
    P = P - P.mean(0)
    K = P @ P.T
    s, v = np.linalg.eigh(K)
    # A dissimilarity in co-occurrence can complement similarity of topic means.
    d = 1 / np.sqrt(W.sum(1))
    A = d[:, None] * W * d[None, :]
    H = K / np.linalg.norm(K) - A / np.linalg.norm(A)
    L, V = np.linalg.eigh(H)
    return (
        keys,
        {
            "cooccurrence": b,
            "text": v[:, -1],
            "contrast": V[:, -1],
            "frequency": y.sum(0),
        },
        e,
        W,
    )


def evaluate_cut(target, f, W):
    rank = rankdata(f)
    m = target.sum()
    auc = (rank[target].sum() - m * (m + 1) / 2) / (m * (len(target) - m))
    signs = f > 0 if f.min() < 0 else f > np.median(f)
    acc = (signs[target].mean() + (~signs[~target]).mean()) / 2
    cross = np.sum(W * (signs[:, None] != signs[None, :])) / W.sum()
    return max(auc, 1 - auc), max(acc, 1 - acc), cross


def main():
    rows, trees = annotations()
    x = states("nfcorpus")[: len(rows)]
    stats = []
    for threshold in [5, 10, 20]:
        keys, vectors, e, W = infer(x, rows, set(trees[0]) | set(trees[1]), threshold)
        target = np.array([k in trees[0] for k in keys])
        rng = np.random.default_rng(775)
        for method, f in vectors.items():
            auc, bal, cut = evaluate_cut(target, f, W)
            order = np.argsort(vectors["frequency"], kind="stable")
            groups = np.array_split(order, max(1, len(order) // 20))
            null = []
            ranks = rankdata(f)
            m = target.sum()
            for _ in range(999):
                z = target.copy()
                for group in groups:
                    z[group] = rng.permutation(z[group])
                a = (ranks[z].sum() - m * (m + 1) / 2) / (m * (len(z) - m))
                null.append(max(a, 1 - a))
            stats.append(
                dict(
                    min_count=threshold,
                    method=method,
                    nC=m,
                    nD=len(keys) - m,
                    auc=auc,
                    balanced=bal,
                    cut=cut,
                    true_cut=evaluate_cut(target, 2 * target.astype(float) - 1, W)[2],
                    eig=e[0],
                    gap=e[1] - e[0],
                    null95=np.percentile(null, 95),
                    p=(1 + sum(a >= auc for a in null)) / 1000,
                )
            )
    s = pd.DataFrame(stats)
    print(s.to_string(index=False))
    s.to_csv(OUT / "blind.csv", index=False)


if __name__ == "__main__":
    main()
