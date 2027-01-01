"""Check whether a conjunction gain survives stronger literal baselines."""

import json
import numpy as np
import pandas as pd
from edits.actions import unit, Chart, split
from edits.encode import Encoder, DATA, OUT
from edits.shear import Field
from edits.study import cases
from experiments.axis_data import annotations, states
from experiments.retrieve import evaluate


def run():
    grid = unit(np.load(DATA / "edit_medical.npy")[:, :, :, -1].astype(float))
    design = json.loads((OUT / "design.json").read_text())["medical"]
    n = grid.shape[1]
    cache = DATA / "edit_bare.npy"
    if not cache.exists():
        names = [f"{a} {b}" for a in design["a"] for b in design["b"]]
        np.save(cache, Encoder().batch(names))
    bare = unit(np.load(cache).reshape(n, n, -1).astype(float))
    data, _ = annotations()
    a, b = design["ids"]
    y = [
        np.array([[int(k in r) for r in data] for k in s], dtype=np.int8)
        for s in [a, b]
    ]
    docs = states("nfcorpus")[: len(data)].astype("f")
    groups = split(n)
    summary = []
    gains = pd.read_csv(OUT / "gains.csv").query(
        "domain=='medical' and method=='flat_shear'"
    )
    for f in range(4):
        train = groups != f
        field = Field(grid[:6], train, True)
        g = gains[gains.fold == f]
        gain = g.loc[g.mse.idxmin(), "gain"]
        indices = cases(groups, f)[:, ::12]
        rel = y[0][indices[3]] * y[1][indices[4]]
        ok = rel.sum(1) > 0
        rel = rel[ok]
        indices = indices[:, ok]
        t, i, j, k, l = indices
        c = field.chart
        out = dict(
            bare=bare[k, l],
            prototype=c.mu + c.parts[0][k] + c.parts[1][l],
            ensemble=grid[:6, k, l].mean(0),
            test_ensemble=grid[8:, k, l].mean(0),
        )
        for style in [8, 9, 10, 11]:
            t[:] = style
            out["literal" + str(style)] = grid[style, k, l]
            out["shear" + str(style)] = field.paths(grid[style, i, j], indices, gain)[0]
        values = dict(k=k, l=l, fold=f)
        for name, x in out.items():
            values[name] = evaluate(-unit(x).astype("f") @ docs.T, rel)[0][:, 0]
        summary.append(pd.DataFrame(values))
    df = pd.concat(summary, ignore_index=True)
    df["literal_avg"] = df[["literal" + str(j) for j in range(8, 12)]].mean(1)
    df["shear_avg"] = df[["shear" + str(j) for j in range(8, 12)]].mean(1)
    df.to_csv(
        OUT / "wording_pairs.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    # Reuse each drawn row and column weight across its observed cells.
    rng = np.random.default_rng(4203)
    pair = rng.multinomial(len(df), np.ones(len(df)) / len(df), 5000)
    rw = rng.multinomial(n, np.ones(n) / n, 5000)[:, df.k]
    cw = rng.multinomial(n, np.ones(n) / n, 5000)[:, df.l]
    wt = rw * cw
    rows = []
    for key in df.columns[3:]:
        diff = (df.prototype - df[key]).values
        lo, hi = np.quantile(pair @ diff / len(df), [0.025, 0.975])
        a, b = np.quantile(wt @ diff / wt.sum(1), [0.025, 0.975])
        rows.append(
            dict(
                method=key,
                ndcg=df[key].mean(),
                advantage=diff.mean(),
                pair_lo=lo,
                pair_hi=hi,
                cross_lo=a,
                cross_hi=b,
            )
        )
    result = pd.DataFrame(rows)
    print(result.round(5).to_string(index=False))
    result.to_csv(OUT / "wording.csv", index=False)


if __name__ == "__main__":
    run()
