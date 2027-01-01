"""Recompute published aggregate statistics from released rows, no downloads."""

import pandas as pd
import numpy as np
from orders.grids import OUT
from orders.paired import summary
from orders.clusters import cluster_ci


def read(name):
    return pd.read_csv(OUT / name)


def check(left, right):
    np.testing.assert_allclose(left, right, atol=2e-9, rtol=2e-8)


def pairs(name, keys, target):
    df = read(name + ".csv.gz")
    means = read(target + ".csv").set_index(keys)
    count = 0
    for key, t in df.groupby(keys if len(keys) > 1 else keys[0]):
        assert len(t) == t.cell.nunique()
        row = means.loc[key]
        stats = summary(t[["left", "right"]].values)
        for k, v in stats.items():
            check(v, row[k])
        count += 1
    print(name, count)
    return count


def main():
    x = read("subsets.csv")
    check(x.groupby(["domain", "layer", "norm", "view", "wording"]).fraction.sum(), 1)
    g = read("order_pairs.csv")
    assert len(g) == 288
    for _, t in g.groupby(["domain", "q", "d"]):
        a = t[t["view"] == "original"].sort_values("k")
        b = t[t["view"] == "assignment"].sort_values("k")
        check(
            a[["binding", "match", "margin"]].values[1:],
            b[["binding", "match", "margin"]].values[:-1],
        )
    z = x.query("domain!='sport' and view=='original'").copy()
    keep = z.subset.astype(str).str.endswith("56")
    idx = ["domain", "layer", "norm", "wording"]
    check(
        z[keep].groupby(idx).fraction.sum().values,
        read("binding_energy.csv").set_index(idx).sort_index().ratio.values,
    )
    for name in ["nevir", "binding"]:
        assert (
            pairs(name + "_decisions", ["domain", "model", "rank"], name + "_rank")
            == 80
        )
    assert pairs("balance_decisions", ["rank"], "balance_test") == 10
    assert pairs("nevir_shift", ["domain", "model"], "nevir_offset") == 16
    assert pairs("local_decisions", ["model"], "local_pairs") == 3
    for name, keys in [
        ("transfer", ["corpus", "model", "rank", "normalized"]),
        ("local", ["corpus", "model"]),
    ]:
        metrics = ["ndcg10", "recall10", "recall100", "mrr"]
        t = read(name + "_queries.csv.gz")
        g = t.groupby(keys)[metrics].mean()
        check(
            g.values, read(name + ".csv").set_index(keys).sort_index()[metrics].values
        )
    table = read("cluster_ci.csv")
    group = read("clusters.csv").cluster.values
    row = table.query("model=='local' and metric=='ndcg10'").iloc[0]
    diff = t.query("corpus=='nevir'").pivot(
        index="query", columns="model", values="ndcg10"
    )
    check(
        cluster_ci((diff.local - diff.cosine).values.reshape(-1, 2).mean(1), group),
        [row.delta, row.lo, row.hi],
    )
    print(
        "Verified ANOVA, coordinate shift, paired margins, full-gallery metrics and cluster interval."
    )


if __name__ == "__main__":
    main()
