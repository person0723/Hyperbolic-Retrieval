"""Algebraic rectangle obstruction and a within-cell variance correction."""

import numpy as np
import pandas as pd
from experiments.axis_data import states, annotations, OUT
from experiments.axis_rectangles import rectangles
from src.corpus import corpus


def components(points):
    # Hadamard contrasts. Last two dimensions are corner and coordinate.
    a, b, c, d = np.moveaxis(points, -2, 0)
    return (a + b - c - d) / 4, (a - b + c - d) / 4, (a - b - c + d) / 4


def energies(points):
    a, b, w = components(points)
    i = np.sum(w * w, axis=-1)
    total = np.sum(a * a + b * b, axis=-1) + i
    orth = (np.linalg.norm(a + b, axis=-1) - np.linalg.norm(a - b, axis=-1)) ** 2 / 4
    return total, i, orth


def bound(g):
    return np.abs(g) / (1 + np.sqrt((1 - g * g).clip(0)))


def summary(rows, trees, titles, z):
    rect = np.array(
        [
            v
            for v in rectangles(rows, trees, 10)
            if len(set(titles[i].lower() for i in v)) == 4
        ]
    )
    chunks = [
        np.stack(energies(z[rect[j : j + 1000]]), axis=1)
        for j in range(0, len(rect), 1000)
    ]
    t, i, o = np.concatenate(chunks).T
    gap = i / t
    df = pd.DataFrame(dict(gap=gap, fit_rms=np.sqrt((i + o) / t), lower=bound(gap)))
    s = df.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    s.to_csv(OUT / "obstruction.csv")
    print(s, flush=True)


def noise(rows, trees, titles, z):
    memo = {}

    def moments(g):
        ids = tuple(g)
        if ids not in memo:
            sample = z[g]
            mu = sample.mean(0)
            memo[ids] = (mu, ((sample - mu) ** 2).sum() / (len(g) * (len(g) - 1)))
        return memo[ids]

    results = []
    for groups in rectangles(rows, trees, 10, True):
        m = min(map(len, groups))
        if m < 2:
            continue
        all_ids = [k for g in groups for k in g]
        if len({titles[k].lower() for k in all_ids}) < len(all_ids):
            continue
        centers, v = zip(*(moments(g) for g in groups))
        t, i, o = energies(np.array(centers))
        correction = sum(v) / 16
        results.append([m, t, i, correction])
    a = np.array(results)
    out = []
    for threshold in [2, 3, 4, 5, 8]:
        block = a[a[:, 0] >= threshold]
        if not len(block):
            continue
        _, t, i, c = block.mean(0)
        out.append(
            dict(
                min_docs=threshold,
                n=len(block),
                total=t,
                interaction=i,
                noise=c,
                raw=i / t,
                corrected=(i - c) / (t - 3 * c),
                denominator=t - 3 * c,
            )
        )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "noise.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    rows, trees = annotations()
    docs, _, _ = corpus("nfcorpus")
    titles = list(docs.values())
    z = states("nfcorpus")[: len(rows)]
    summary(rows, trees, titles, z)
    noise(rows, trees, titles, z)
