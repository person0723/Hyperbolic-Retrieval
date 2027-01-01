"""Separate opposite decisions from correctly oriented decisions on NevIR."""

import numpy as np
import pandas as pd
from orders.grids import OUT
from orders.negative import interval
from orders.paired import hits


def split(scores):
    y = hits(scores)
    correct = y.prod(1)
    wrong = (1 - y).prod(1)
    opp = correct + wrong
    acc = y.mean(1)
    match = hits(scores.mean(1))
    np.testing.assert_allclose(correct, 0.5 * opp + acc - 0.5, atol=1e-14)
    return {
        "strict_coin": correct,
        "reversed": wrong,
        "opposite": opp,
        "random_orientation": opp / 2,
        "excess": acc - 0.5,
        "individual": acc,
        "match": match,
    }


def main():
    cols = ["left", "right"]
    path = OUT / "nevir_decisions.csv.gz"
    df = pd.read_csv(path).query("domain=='test'")
    bal = pd.read_csv(OUT / "balance_decisions.csv.gz").assign(model="balance")
    g = pd.concat([df, bal])
    raw = split(df.query("model=='pca' and rank==384")[cols].values)
    rows = []
    for (m, k), t in g.groupby(["model", "rank"]):
        s = t.sort_values("cell")[cols].values
        decomp = split(s)
        row = dict(model=m, rank=k, tied_rows=(np.abs(s) <= 1e-12).any(1).sum())
        for key, values in decomp.items():
            row[key] = values.mean()
            if k in (1, 2, 384) and key in (
                "opposite",
                "individual",
                "match",
                "strict_coin",
            ):
                for name, v in interval(values, raw[key]).items():
                    row[key + "_" + name] = v
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "decomposition.csv", index=False)


if __name__ == "__main__":
    main()
