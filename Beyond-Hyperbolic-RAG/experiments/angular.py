"""Separate fixed-radius effects from ordinary two-view cosine on identical directions."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.corpus import corpus, SETS
from src.geometry import direction, distances
from experiments.length import routes
from experiments.retrieve import SEEDS, evaluate, METRICS


def main():
    stats = []
    paired = []
    for name in SETS:
        docs, queries, qrels = corpus(name)
        n = len(docs)
        gold = np.array(
            [[qrels[q].get(d, 0) for d in docs] for q in queries], dtype="int8"
        )
        models = {"Shell": [], "BlockCos": []}
        for seed in SEEDS:
            x, _ = routes(name, seed, n)
            for label, metric, c in [
                ("Shell", "HH", np.sinh(1.0)),
                ("BlockCos", "dot", 1 / np.sqrt(2)),
            ]:
                y = (direction(x) * c).reshape(len(x), -1).astype("f4")
                values, hub, peak = evaluate(distances(y[n:], y[:n], metric), gold)
                models[label].append(values[:, 0])
                stats.append(
                    dict(
                        dataset=name,
                        seed=seed,
                        method=label,
                        **dict(zip(METRICS, values.mean(0))),
                        skew10=hub,
                        max10=peak
                    )
                )
        diff = np.mean(models["Shell"], 0) - np.mean(models["BlockCos"], 0)
        lo, hi = np.percentile(
            np.random.default_rng(845).choice(diff, (10000, len(diff))).mean(1),
            [2.5, 97.5],
        )
        paired.append(
            dict(
                dataset=name,
                delta=diff.mean(),
                low=lo,
                high=hi,
                wins=(diff > 1e-7).sum(),
                losses=(diff < -1e-7).sum(),
                n=len(diff),
            )
        )
    pd.DataFrame(stats).to_csv("results/angular.csv", index=False)
    pd.DataFrame(paired).to_csv("results/angular_paired.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
