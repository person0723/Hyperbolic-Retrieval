"""Fast offline verification of the published result tables. No model initialization."""

import pandas as pd
import numpy as np
from experiments.axis_data import OUT


def main():
    ir = pd.read_csv(OUT / "ir.csv")
    queries = pd.read_csv(OUT / "ir_queries.csv.gz")
    cols = ["dataset", "frame", "variant", "rep"]
    targets = ["ndcg10", "recall10", "recall100", "mrr"]
    actual = queries.groupby(cols)[targets].mean()
    expected = ir.set_index(cols).sort_index()[targets]
    assert actual.index.equals(expected.index)
    np.testing.assert_allclose(actual.values, expected.values, atol=1e-7)
    assert len(actual) == 340
    assert len(queries) == 623 * 170
    counts = queries.groupby(cols).qid.nunique()
    for name, n in [("scifact", 300), ("nfcorpus", 323)]:
        assert counts.loc[name].eq(n).all()
    anchors = pd.read_csv(OUT / "anchors.csv")
    folds = pd.read_csv(OUT / "folds.csv")
    for (mode, task, fold), z in anchors.groupby(["mode", "task", "fold"]):
        assert z.anchor.is_unique
        g = folds[(folds["mode"] == mode) & (folds.task == task) & (folds.fold == fold)]
        assert len(g) == 1 and g.n.iloc[0] == len(z)
        np.testing.assert_allclose(
            z[["auc_C", "auc_D", "joint"]].mean(),
            g[["auc_C", "auc_D", "joint"]].values[0],
        )
    dev = pd.read_csv(OUT / "route_dev.csv")
    selected = pd.read_csv(OUT / "route.csv")
    for row in selected.itertuples():
        tab = dev[(dev.model == row.model) & (dev.gate == row.gate)]
        assert len(tab) == 9 and row.eta == tab.loc[tab.ndcg10.idxmax(), "eta"]
    split = pd.read_csv(OUT / "overlap.csv")
    assert len(split) == 240
    np.testing.assert_allclose(
        (split.cc + split.dd) / 2 - split.cross, split.excess, atol=1e-12
    )
    shared = pd.read_csv(OUT / "shared.csv")
    search = pd.read_csv(OUT / "shared_dev.csv")
    records = pd.read_csv(OUT / "shared_queries.csv.gz")
    assert len(records) == 623 * 3 and len(shared) == 6
    for row in shared.itertuples():
        grid = search[search.method == row.method]
        assert grid.loc[grid.ndcg10.idxmax(), "k"] == row.k
        sel = records[(records.dataset == row.dataset) & (records.method == row.method)]
        assert sel.qid.is_unique and sel.k.eq(row.k).all()
        np.testing.assert_allclose(
            sel[targets].mean().values, [getattr(row, k) for k in targets], atol=1e-7
        )
    noise = pd.read_csv(OUT / "noise.csv")
    np.testing.assert_allclose(
        (noise.interaction - noise.noise) / (noise.total - 3 * noise.noise),
        noise.corrected,
    )
    print(
        f"Verified {len(actual)} retrieval rows, {len(queries)} per-query rows, {len(anchors)} probe rows, development choices, split overlaps, shared-space results and corrected ratios."
    )


if __name__ == "__main__":
    main()
