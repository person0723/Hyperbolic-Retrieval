"""Additional blinded view using only preferred descriptor strings."""

from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from experiments.axis_data import annotations, OUT
from src.geometry import direction
from src.corpus import encoder, encode, DATA
from experiments.diagnose import means


def preferred():
    names = {}
    for chunk in (DATA / "facets/d2025.bin").read_text().split("*NEWRECORD"):
        for line in chunk.splitlines():
            if line.startswith("MH = "):
                name = line[5:].strip()
            if line.startswith("UI = "):
                names[line[5:].strip()] = name
    return names


def main():
    rows, trees = annotations()
    freq = Counter(k for row in rows for k in row)
    keys = sorted(k for k, n in freq.items() if n >= 5)
    names = preferred()
    keys = [k for k in keys if k in names]
    encode(*encoder(), [names[k] for k in keys], "facet_names")
    x = direction(means("facet_names").astype(float))
    np.savez(DATA / "names.npz", x=x, keys=keys)
    scores(names, trees, freq, keys, x)


def scores(names, trees, freq, keys, x):
    union = set(trees[0]) | set(trees[1])
    stats = []
    for threshold in [5, 10, 20]:
        for universe in ["union", "all"]:
            keep = [
                i
                for i, k in enumerate(keys)
                if freq[k] >= threshold and (universe == "all" or k in union)
            ]
            z = x[keep]
            z = z - z.mean(0)
            values, basis = np.linalg.eigh(z.T @ z)
            sel = [i for i, j in enumerate(keep) if keys[j] in union]
            target = np.array([keys[keep[i]] in trees[0] for i in sel])
            counts = np.array([freq[keys[keep[i]]] for i in sel])
            length = np.array([len(names[keys[keep[i]]]) for i in sel])
            for method, score in [
                ("PC1", (z @ basis[:, -1])[sel]),
                ("characters", length),
            ]:
                rng = np.random.default_rng(55)
                m = target.sum()
                ranks = rankdata(score)

                def auc(t):
                    a = (ranks[t].sum() - m * (m + 1) / 2) / (m * (len(t) - m))
                    return max(a, 1 - a)

                order = np.argsort(counts, kind="stable")
                groups = np.array_split(order, max(1, len(order) // 20))
                null = []
                for _ in range(999):
                    t = target.copy()
                    for g in groups:
                        t[g] = rng.permutation(t[g])
                    null.append(auc(t))
                stats.append(
                    dict(
                        min_count=threshold,
                        universe=universe,
                        method=method,
                        fit=len(z),
                        nC=m,
                        nD=len(sel) - m,
                        auc=auc(target),
                        null95=np.percentile(null, 95),
                        p=(1 + sum(a >= auc(target) for a in null)) / 1000,
                        variance=values[-1] / values.sum(),
                    )
                )
    df = pd.DataFrame(stats)
    df.to_csv(OUT / "names.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
