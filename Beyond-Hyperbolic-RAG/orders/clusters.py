"""Sensitivity to shared texts. Never use worker identifiers or publish records."""

import json
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from orders.negative import read
from orders.grids import OUT, DATA
from orders.decompose import split


def cluster_ci(x, labels):
    wt = np.bincount(labels)
    s = np.bincount(labels, weights=x)
    rand = np.random.default_rng(720)
    estimates = []
    for _ in range(50):
        i = rand.integers(len(s), size=(200, len(s)))
        estimates.extend(s[i].sum(1) / wt[i].sum(1))
    return [x.mean(), *np.quantile(estimates, [0.025, 0.975])]


def main():
    records = []
    part = []
    for name in ("train", "validation", "test"):
        x = read(name)
        items = [
            json.loads(z)
            for z in (DATA / "nevir" / (name + ".jsonl")).read_text().splitlines()
        ]
        for i, item in enumerate(items):
            records.append(
                [("q", " ".join(item[k].lower().split())) for k in ("q1", "q2")]
                + [("d", " ".join(item[k].lower().split())) for k in ("doc1", "doc2")]
                + [("v", v.tobytes()) for v in x.d[i]]
            )
            part.append(name)
    edges = []
    seen = {}
    for i, row in enumerate(records):
        for label in row:
            j = seen.setdefault(label, i)
            edges.append((i, j))
    graph = coo_matrix(
        (np.ones(len(edges)), np.array(edges).T), shape=(len(part), len(part))
    )
    labels = connected_components(graph, directed=False)[1]
    t = np.array(part) == "test"
    _, groups = np.unique(labels[t], return_inverse=True)
    clean = ~np.isin(labels[t], labels[~t])
    df = pd.DataFrame(dict(cell=np.arange(t.sum()), cluster=groups, clean=clean))
    df.to_csv(OUT / "clusters.csv", index=False)
    print(len(set(groups)), np.bincount(groups).max(), clean.sum())
    scores = pd.read_csv(OUT / "local_decisions.csv.gz")
    query = pd.read_csv(OUT / "local_queries.csv.gz").query("corpus=='nevir'")

    def metrics(m):
        a = split(
            scores[scores.model == m].sort_values("cell")[["left", "right"]].values
        )
        for key in ("ndcg10", "mrr", "recall10"):
            a[key] = (
                query[query.model == m]
                .sort_values("query")[key]
                .values.reshape(-1, 2)
                .mean(1)
            )
        return a

    ref = metrics("cosine")
    rows = []
    for method in ("global", "local"):
        for key, val in metrics(method).items():
            diff = val - ref[key]
            delta, lo, hi = cluster_ci(diff, groups)
            rows.append(
                dict(
                    model=method,
                    metric=key,
                    baseline=ref[key].mean(),
                    estimate=val.mean(),
                    delta=delta,
                    lo=lo,
                    hi=hi,
                    clean_delta=diff[clean].mean(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "cluster_ci.csv", index=False)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
