"""Recheck the published tables without cached model outputs."""

import json
import pandas as pd
import numpy as np
from edits.encode import OUT
from edits.ranking import results, METRICS
from edits.actions import split
from edits.study import cases


def run():
    read = lambda n: pd.read_csv(OUT / (n + ".csv"))
    raw = lambda n: pd.read_csv(OUT / (n + ".csv.gz"))
    target = raw("targets")
    shear = raw("shear")
    gain = read("gains")
    assert len(target) == 832 * 9 and len(shear) == 832 * 2
    defs = json.loads((OUT / "design.json").read_text())
    for domain in defs:
        folds = split(len(defs[domain]["a"]))
        for f in range(4):
            t, i, j, k, l = cases(folds, f)
            assert (folds[k, l] == f).all() and (folds[i, j] != f).all()
        for d in (target, shear):
            s = d[d.domain == domain]
            assert (folds[s.k, s.l] == s.fold).all()
            assert not s.duplicated(["method", "k", "l"]).any()
    for key, g in gain.groupby(["domain", "method", "fold"]):
        data = shear[
            (shear.domain == key[0]) & (shear.method == key[1]) & (shear.fold == key[2])
        ]
        assert data.gain.eq(g.loc[g.mse.idxmin(), "gain"]).all()
    cols = ["cosine", "error2", "gap", "top1", "pair", "style", "mrr", "rank"]
    a = target.groupby(["domain", "method"])[cols].mean()
    b = read("summary").set_index(["domain", "method"]).sort_index()
    np.testing.assert_allclose(a, b, atol=1e-9)
    assert shear.query("method=='flat_shear'").gap.max() < 1e-10
    qs = raw("queries")
    pairs = raw("conjunction_pairs").assign(task="mesh")
    for frame, table, ref, main in [
        (qs, "beir", "cosine", "dataset"),
        (pairs, "conjunction", "literal", "task"),
    ]:
        keys = [main, "method"]
        report = read(table).set_index(keys).sort_index()
        actual = results(frame, [main], ref).set_index(keys).sort_index()
        assert report.index.equals(actual.index)
        np.testing.assert_allclose(report[actual.columns], actual, atol=1e-10)
    word = raw("wording_pairs")
    w = read("wording").set_index("method")
    np.testing.assert_allclose(word[w.index].mean(), w.ndcg)
    for name in ("span", "group"):
        dev = read("development").query("family==@name")
        choice = dev.loc[dev.ndcg10.idxmax(), "t"]
        b = read("beir")
        assert b[b.method == name + "_dev"].t.eq(choice).all()
    sweep = read("sweep")
    assert (sweep.query("n<20").near < 1e-10).all()
    assert (sweep.query("n>=20").near > 0.02).all()
    print(
        f"Verified {len(target)+len(shear)} method-cell rows, {len(pairs)} conjunction scores and {len(qs)} official query scores."
    )


if __name__ == "__main__":
    run()
