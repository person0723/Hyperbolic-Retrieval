"""Reconstruct a complete seed from cached tokens, check metrics and interleave timings."""

from time import perf_counter_ns
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.retrieve import METRICS, representations, evaluate
from src.corpus import cached, corpus, SETS
from src.geometry import direction, distances


def replay(name):
    docs, queries, qrels = corpus(name)
    n = len(docs)
    x = representations(*cached(name + "_titles"), n, 17, 384)
    gold = np.array([[qrels[q].get(d, 0) for d in docs] for q in queries], dtype="int8")
    ref = (
        pd.read_csv("results/" + name + ".csv")
        .query("dim==384 and seed==17 and scale==1")
        .set_index("model")
    )
    for model, (metric, z) in x.items():
        actual = evaluate(distances(z[n:], z[:n], metric), gold)[0].mean(0)
        np.testing.assert_allclose(
            actual, ref.loc[model, METRICS].values.astype(float), atol=2e-5
        )
    print(name, "verified 16 models on all queries", flush=True)
    shell = x["Shell"][1]
    x["BlockCos"] = ("dot", direction(shell))
    keys = ["L2", "Cos", "Hmean", "OEM", "Routed", "Shell", "BlockCos", "AngleMatch"]
    rng = np.random.default_rng(240)
    times = {k: [] for k in keys}
    for i, j in enumerate(rng.permutation(len(queries))[:160]):
        for k in rng.permutation(keys):
            metric, z = x[k]
            q, d = z[n + j : n + j + 1], z[:n]
            start = perf_counter_ns()
            distances(q, d, metric)[0].argsort(kind="stable")[:10]
            elapsed = (perf_counter_ns() - start) / 1000
            if i >= 10:
                times[k].append(elapsed)
    return [
        dict(
            dataset=name,
            model=m,
            us50=np.median(v),
            us95=np.percentile(v, 95),
            samples=len(v),
            index_bytes=x[m][1][:n].nbytes,
        )
        for m, v in times.items()
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        df = pd.DataFrame([r for name in SETS for r in replay(name)])
        print(df)
        if args.write:
            df.to_csv("results/interleaved.csv", index=False)
