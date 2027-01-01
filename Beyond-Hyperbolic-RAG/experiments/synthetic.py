"""Synthetic positive and negative controls, with known factor coordinates."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from experiments.diagnose import tree, product
from src.geometry import distances, exp0


def path_chart(n, step):
    i = np.arange(1, n + 1)
    level = np.floor(np.log2(i))
    theta = 2 * np.pi * ((i + 0.5) / 2**level - 1)
    return step * level[:, None] * np.stack([np.cos(theta), np.sin(theta)], 1)


def measure(gold, d):
    ix = np.triu_indices(len(d), 1)
    a, b = gold[ix], d[ix]
    scale = (a @ b) / (b @ b)
    stress = np.linalg.norm(a - scale * b) / np.linalg.norm(a)
    np.fill_diagonal(d, np.inf)
    ranks = np.argsort(d, axis=1, kind="stable")
    recall = []
    for row, neighbors in zip(gold, ranks):
        k = (row == 1).sum()
        recall.append((row[neighbors[:k]] == 1).mean())
    return dict(
        stress=stress,
        spearman=spearmanr(a, b).statistic,
        neighbor_recall=np.mean(recall),
    )


def main():
    stats = []
    for one in [False, True]:
        n = 31 if not one else 127
        D = tree(n) if one else product(tree(n))
        for step in (0.5, 1.0, 2.0):
            p = path_chart(n, step)
            v = (
                np.hstack((p, np.zeros_like(p)))
                if one
                else np.hstack((np.repeat(p, n, 0), np.tile(p, (n, 1))))
            )
            # A fixed mixing of the true factors destroys the known split.
            mixed = v @ np.linalg.qr(np.random.default_rng(33).normal(size=(4, 4)))[0]
            for label, t in [("E4", v), ("H4", v), ("HH", v), ("HHmixed", mixed)]:
                if label == "E4":
                    x, m = t, "l2"
                elif label == "H4":
                    x, m = exp0(t), "H"
                else:
                    x, m = np.hstack([exp0(a) for a in np.hsplit(t, 2)]), "HH"
                dist = np.sqrt(distances(x, x, m))
                stats.append(
                    dict(
                        task="one" if one else "two",
                        step=step,
                        model=label,
                        **measure(D, dist)
                    )
                )
    pd.DataFrame(stats).to_csv("results/synthetic.csv", index=False)


if __name__ == "__main__":
    main()
