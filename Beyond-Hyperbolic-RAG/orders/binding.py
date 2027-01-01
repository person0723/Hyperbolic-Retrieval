"""Factorial order, presentation order, and rank tests on unseen wording."""

import numpy as np
import pandas as pd
from orders.grids import OUT, load, DESIGNS
from orders.spectrum import truncate, relabel, transform, signs
from orders.paired import question_pairs, summary, evaluate
from edits.actions import unit


def orders(name, grid):
    stats = []
    for view in ["original", "assignment"]:
        y = grid if view == "original" else relabel(grid)
        for k in range(1, 7):
            z = truncate(y, k)
            if view == "assignment":
                z = relabel(z)
            resid = np.sum((grid - z) ** 2)
            total = np.sum((grid - grid.mean((1, 2, 3, 4, 5, 6), keepdims=True)) ** 2)
            b = signs(z)[1]
            energy = np.sum(b * b) / np.sum(signs(grid)[1] ** 2)
            for i in range(4):
                for j in range(4):
                    if i == j:
                        continue
                    test = question_pairs(z, i, j)
                    sc = summary(test.scores())
                    # Joint pairing is also exactly 2 <b_q,b_d> per cell after averaging two margins.
                    expected = 2 * np.sum(b[i] * b[j]) / np.prod(b[i].shape[:-1])
                    np.testing.assert_allclose(expected, sc["margin"], atol=1e-12)
                    stats.append(
                        dict(
                            domain=name,
                            view=view,
                            k=k,
                            q=i,
                            d=j,
                            retained=1 - resid / total,
                            binding=energy,
                            **sc
                        )
                    )
    return stats


def main():
    rows = []
    ranks = []
    decisions = []
    tests = []
    train = question_pairs(unit(load("binding")), 0, 1)
    for name in ["binding", "transfer"]:
        grid = unit(load(name))
        tests.extend(orders(name, grid))
        test = question_pairs(grid, 2, 3)
        a, b, c = evaluate(train, test, [1, 2, 4, 8, 16, 32, 64, 128, 256, 384], name)
        rows += a
        ranks += b
        for meta, s in c:
            decisions.append(
                pd.DataFrame(s, columns=["left", "right"]).assign(
                    **meta, cell=np.arange(len(s))
                )
            )
    df = pd.DataFrame(tests)
    df.to_csv(OUT / "order_pairs.csv", index=False)
    g = df.groupby(["domain", "view", "k"])[
        ["retained", "binding", "individual", "strict", "match", "margin", "ties"]
    ].mean()
    g.to_csv(OUT / "order_mean.csv")
    print(g.round(5).to_string())
    pd.DataFrame(rows).to_csv(OUT / "binding_rank.csv", index=False)
    pd.DataFrame(ranks).to_csv(OUT / "binding_threshold.csv", index=False)
    pd.concat(decisions).to_csv(
        OUT / "binding_decisions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
