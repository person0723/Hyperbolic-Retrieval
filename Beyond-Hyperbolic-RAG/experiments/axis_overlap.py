"""Estimate shared and branch-specific structure without forcing orthogonality."""

import numpy as np
import pandas as pd
from experiments.axis_data import OUT, annotations, states
from experiments.axis_probe import fit
from src.corpus import corpus


def estimate():
    rows, trees = annotations()
    docs, _, _ = corpus("nfcorpus")
    keys = [" ".join(s.casefold().split()) for s in docs.values()]
    ids = [i for i, r in enumerate(rows) if any(k in t for k in r for t in trees)]
    unique, inverse = np.unique([keys[i] for i in ids], return_inverse=True)
    raw = states("nfcorpus")[ids]
    out = []
    for seed in range(20):
        halves = np.random.default_rng(501 + seed).permutation(len(unique))[inverse] % 2
        for mode in ("tree", "flat", "permuted"):
            frames = []
            for side in (0, 1):
                use = np.flatnonzero(halves == side)
                x = raw[use]
                labels = [rows[ids[i]] for i in use]
                ops = fit(x - x.mean(0), labels, trees, mode, 871 + 2 * seed + side)
                frames.append([np.linalg.eigh(g)[1][:, ::-1] for g in ops])
            for r in (8, 16, 32, 64):

                def overlap(i, j):
                    a, b = frames[0][i][:, :r], frames[1][j][:, :r]
                    return np.square(a.T @ b).sum() / r

                cc, dd = overlap(0, 0), overlap(1, 1)
                cross = (overlap(0, 1) + overlap(1, 0)) / 2
                out.append(
                    dict(
                        seed=seed,
                        mode=mode,
                        rank=r,
                        cc=cc,
                        dd=dd,
                        cross=cross,
                        excess=(cc + dd) / 2 - cross,
                    )
                )
    return pd.DataFrame(out)


if __name__ == "__main__":
    result = estimate()
    result.to_csv(OUT / "overlap.csv", index=False)
    print(result.groupby(["mode", "rank"])[["cc", "dd", "cross", "excess"]].mean())
