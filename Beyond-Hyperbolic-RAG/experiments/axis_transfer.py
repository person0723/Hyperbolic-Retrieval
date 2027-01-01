"""Can a label-free partition of preferred names separate held-out title relations?"""

from collections import Counter
import numpy as np
import pandas as pd
from experiments.axis_data import annotations, states, OUT
from experiments.axis_probe import examples, splits, auc, fit
from src.corpus import DATA, corpus
from src.facets import frame, prefixes, transform


from functools import lru_cache
from experiments.axis_names import preferred

preferred_cached = lru_cache(maxsize=1)(preferred)


def name_basis(rows, trees, universe, source, x, minimum=10):
    f = Counter(k for row in rows for k in row)
    cache = np.load(DATA / "names.npz")
    union = set(trees[0]) | set(trees[1])
    keys = cache["keys"]
    keep = np.array(
        [f[k] >= minimum and (universe == "all" or k in union) for k in keys]
    )
    keys = keys[keep]
    z = cache["x"][keep]
    z = z - z.mean(0)
    score = z @ np.linalg.eigh(z.T @ z)[1][:, -1]
    sides = [dict.fromkeys(keys[m]) for m in (score > 0, score <= 0)]
    if source == "proto":
        ops = []
        for mask in (score > 0, score <= 0):
            g = z[mask].T @ z[mask]
            ops.append(g / np.trace(g))
    else:
        ops = fit(x, rows, sides, "flat")
    # Two semantic seeds orient PC1 without using any evaluation titles.
    lookup = preferred_cached()
    pts = {lookup[k]: v for k, v in zip(cache["keys"], cache["x"])}
    axis = np.linalg.eigh(z.T @ z)[1][:, -1]
    if (pts["Diabetes Mellitus, Type 2"] - pts["Cholesterol"]) @ axis < 0:
        ops = ops[::-1]
    return frame(*ops, 32)[0]


def main():
    rows, trees = annotations()
    docs, _, _ = corpus("nfcorpus")
    direct = [[frozenset(k for k in row if k in t) for row in rows] for t in trees]
    anc = [
        [set().union(*(prefixes(t[c]) for c in r)) for r in block]
        for t, block in zip(trees, direct)
    ]
    raw = states("nfcorpus")[: len(rows)]
    out = []
    for fold, (tr, te) in enumerate(splits(docs.values())):
        tasks = list(examples(tr, te, direct, anc))
        for u in ("union", "all"):
            train = (
                np.array([i for i in tr if (direct[0][i] or direct[1][i])])
                if u == "union"
                else np.array([i for i in tr if rows[i]])
            )
            X = raw - raw[train].mean(0)
            for src in ("proto", "docs"):
                basis = name_basis([rows[i] for i in train], trees, u, src, X[train])
                a, b = transform(X[te], basis)
                delta = a @ a.T - b @ b.T
                for task in ("unseen", "prefix"):
                    values = [
                        auc(delta[i, p], delta[i, n])
                        for kind, i, p, n, c, d in tasks
                        if task == kind
                    ]
                    out.append(
                        dict(
                            fold=fold,
                            task=task,
                            universe=u,
                            source=src,
                            n=len(values),
                            joint=np.mean(values),
                        )
                    )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "transfer.csv", index=False)
    print(df.groupby(["task", "universe", "source"]).joint.agg(["mean", "min", "max"]))


if __name__ == "__main__":
    main()
