"""Seed-averaged paired query bootstrap, without treating seeds as independent users."""

import numpy as np
import pandas as pd
from src.corpus import SETS
from experiments.retrieve import METRICS, DIMS

PAIRS = [
    ("Routed", "Cos"),
    ("Routed", "AngleMatch"),
    ("Routed", "FlatMatch"),
    ("Routed", "SingleMatch"),
    ("Routed", "Twin"),
    ("Routed", "Shell"),
    ("Routed", "Routed0"),
    ("Anchor", "Centroid"),
    ("Anchor", "OEM"),
    ("OEM", "Ein"),
    ("Routed", "IDFcos"),
    ("Anchor", "Cos"),
    ("IDFcos", "Cos"),
    ("Shell", "Cos"),
]


def main():
    out, summary = [], []
    for name in SETS:
        scores = pd.read_csv("results/" + name + ".csv")
        per = pd.read_csv("results/" + name + "_queries.csv.gz")
        keys = ["dim", "scale", "seed", "model"]
        check = per.groupby(keys)[METRICS].mean()
        np.testing.assert_allclose(
            check, scores.set_index(keys).sort_index()[METRICS], atol=1e-8
        )
        for dim in DIMS:
            tab = per[(per.scale == 1) & (per.dim == dim)].pivot_table(
                index="qid", columns="model", values="ndcg10"
            )
            rng = np.random.default_rng(845)
            draw = rng.integers(len(tab), size=(10000, len(tab)))
            for a, b in PAIRS:
                diff = (tab[a] - tab[b]).values
                lo, hi = np.percentile(diff[draw].mean(1), [2.5, 97.5])
                out.append(
                    dict(
                        dataset=name,
                        dim=dim,
                        a=a,
                        b=b,
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        wins=(diff > 1e-7).sum(),
                        losses=(diff < -1e-7).sum(),
                        n=len(tab),
                    )
                )
        cols = METRICS + ["skew10", "max10", "index_bytes", "us50", "us95"]
        g = scores.groupby(["dataset", "dim", "scale", "model"])
        summary.append(g[cols].mean().assign(ndcg_seed_sd=g.ndcg10.std()).reset_index())
    pd.DataFrame(out).to_csv("results/paired.csv", index=False)
    pd.concat(summary).to_csv("results/summary.csv", index=False)


if __name__ == "__main__":
    main()
