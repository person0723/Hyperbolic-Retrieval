"""Offline consistency checks for released outputs. Run from Beyond-Hyperbolic-RAG."""

import numpy as np
import pandas as pd
from transport.data import OUT
from transport.retrieval import bootstrap


def check():
    read = lambda f: pd.read_csv(OUT / (f + ".csv"))
    tri = read("triangles")
    assert len(tri) == 672 and (tri.sign == 1).all()
    np.testing.assert_allclose(tri.K**2, tri.square, atol=1e-18)
    np.testing.assert_allclose(
        (tri.K - tri.diagonal) ** 2 - tri.incident + tri.edge, tri.distinct, atol=1e-18
    )
    fields = ["context", "pc", "adjustment"]
    measured = tri.groupby(fields).square.mean()
    for name in ["summary", "energy"]:
        target = read(name).set_index(fields).sort_index().energy
        np.testing.assert_allclose(measured, target)
    null = read("null").query("method=='haar'").set_index(fields).sort_index()
    m = read("moments")
    pred = m.assign(second=m.expected**2 + m.variance).groupby(fields).second.mean()
    np.testing.assert_allclose(null.predicted, pred)
    np.testing.assert_allclose(null.obs, measured)
    assert np.max(abs(null.avg / null.predicted - 1)) < 0.08
    stress = read("replicate").query(
        "source=='additive' and adjustment=='direct' and method=='thin'"
    )
    assert len(stress) == 100
    np.testing.assert_allclose(stress.cos, 1)
    grid = read("dev").query("method=='polar'")
    runs = read("retrieval")
    qs = pd.read_csv(OUT / "queries.csv.gz")
    assert len(qs) == 623 * 8 * 3
    for row in runs.itertuples():
        g = grid[(grid.context == row.context) & (grid.adjustment == row.adjustment)]
        assert row.selected == (row.t == g.loc[g.ndcg10.idxmax(), "t"])
        data = qs[
            (qs.context == row.context)
            & (qs.adjustment == row.adjustment)
            & (qs.t == row.t)
            & (qs.dataset == row.dataset)
        ]
        t = data.pivot(index="qid", columns="method", values="ndcg10")
        assert len(t) == (323 if row.dataset == "nfcorpus" else 300)
        np.testing.assert_allclose(
            t[["cos", "polar", "flat"]].mean(), [row.cos, row.polar, row.flat]
        )
        for m in ["cos", "flat"]:
            # Preserve the benchmark query order for the seeded bootstrap.
            ordered = t.loc[data[data.method == "polar"].qid]
            obs = bootstrap((ordered.polar - ordered[m]).values)
            np.testing.assert_allclose(
                obs, [getattr(row, a + "_" + m) for a in ["d", "lo", "hi"]], atol=1e-12
            )
        cols = ["recall10", "recall100", "mrr"]
        np.testing.assert_allclose(
            data[data.method == "polar"][cols].mean(), [getattr(row, k) for k in cols]
        )
    print(
        f"Verified {len(tri)} triangles, null expectations, 100 additive splits, development choices and {len(qs)} query records with paired intervals."
    )


if __name__ == "__main__":
    check()
