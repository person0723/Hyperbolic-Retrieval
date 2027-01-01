"""Post-hoc repair. Use a rank-one score only to order matched document slots."""

import numpy as np
import pandas as pd
from orders.negative import read, interval
from orders.balance import fit
from orders.grids import OUT
from orders.paired import summary
from src.corpus import SETS
from experiments.axis_data import states
from experiments.axis_ir import gold
from experiments.retrieve import evaluate, METRICS


def match(d, t):
    a = d @ d.T
    np.fill_diagonal(a, -np.inf)
    j = a.argmax(1)
    i = np.arange(len(d))
    keep = (j[j] == i) & (i < j) & (a[i, j] >= t)
    return i[keep], j[keep]


def exchange(s, qcode, dcode, links):
    i, j = links
    out = s.copy()
    target = qcode[:, None] * (dcode[i] - dcode[j])
    delta = s[:, i] - s[:, j]
    flip = (target * delta < 0) & (np.abs(target) > 1e-12)
    out[:, i] = np.where(flip, s[:, j], s[:, i])
    out[:, j] = np.where(flip, s[:, i], s[:, j])
    return out


def main():
    train = read("train")
    threshold = np.quantile((train.d[:, 0] * train.d[:, 1]).sum(1), 0.05)
    val = pd.read_csv(OUT / "balance_validation.csv")
    choice = val.loc[val.strict.idxmax()]
    assert choice["rank"] == 1
    l, r, _ = fit(train, choice.lam)
    a, b = l[:, 0], r[:, 0]
    rows = []
    detail = []
    pair = []
    qsummary = []
    for name in ["nevir", *SETS]:
        if name == "nevir":
            x = read("test")
            q = x.q.reshape(-1, len(a))
            # Collapse exact equal representations. Column index independent of query ID.
            d, idx = np.unique(x.d.reshape(-1, len(a)), axis=0, return_inverse=True)
            g = np.zeros((len(q), len(d)), dtype=np.int8)
            g[np.arange(len(q)), idx] = 1
        else:
            _, g = gold(name)
            z = states(name)
            d, q = z[: g.shape[1]], z[g.shape[1] :]
        s = q @ d.T
        links = match(d, threshold)
        u, v = q @ a, d @ b
        adjusted = exchange(s, u, v, links)
        base = np.argsort(-s, axis=1, kind="stable")[:, :10]
        if name == "nevir":
            mapping = np.full(len(d), -1)
            i, j = links
            mapping[i] = j
            mapping[j] = i
            recovered = (mapping[idx[::2]] == idx[1::2]).sum()
        for method, score in [
            ("cosine", s),
            ("local", adjusted),
            ("global", u[:, None] * v),
        ]:
            perf, h, p = evaluate(-score, g)
            top = np.argsort(-score, axis=1, kind="stable")[:, :10]
            meta = dict(corpus=name, model=method)
            nd = perf[:, 0]
            if method == "cosine":
                ref = nd
            boot = (
                interval(nd.reshape(-1, 2).mean(1), ref.reshape(-1, 2).mean(1))
                if name == "nevir"
                else interval(nd, ref)
            )
            rows.append(
                dict(
                    **meta,
                    n_docs=len(d),
                    n_queries=len(q),
                    links=len(links[0]),
                    threshold=threshold,
                    changed10=(base != top).any(1).sum(),
                    **dict(zip(METRICS, perf.mean(0))),
                    hub_skew=h,
                    peak=p,
                    **boot,
                )
            )
            detail.append(
                pd.DataFrame(perf, columns=METRICS).assign(
                    **meta, query=np.arange(len(q))
                )
            )
            if name == "nevir":
                sc = (
                    score[np.arange(len(q)), idx]
                    - score[np.arange(len(q)), idx[np.arange(len(q)) ^ 1]]
                ).reshape(-1, 2)
                pair.append(
                    pd.DataFrame(sc, columns=["left", "right"]).assign(
                        model=method, cell=np.arange(len(sc))
                    )
                )
                qsummary.append(dict(model=method, recovered=recovered, **summary(sc)))
        print(name, flush=True)
    for name, df in [
        ("local", pd.DataFrame(rows)),
        ("local_pairs", pd.DataFrame(qsummary)),
    ]:
        df.to_csv(OUT / (name + ".csv"), index=False)
        print(df.round(5).to_string(index=False))
    for name, t in [("queries", detail), ("decisions", pair)]:
        pd.concat(t).to_csv(
            OUT / f"local_{name}.csv.gz",
            index=False,
            float_format="%.10g",
            compression={"method": "gzip", "mtime": 0},
        )


if __name__ == "__main__":
    main()
