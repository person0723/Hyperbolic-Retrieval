"""Two distinct retrieval questions. MeSH conjunctions and official BEIR judgments."""

import json, time
import numpy as np
import pandas as pd
from edits.actions import Chart, unit, embed, split
from edits.encode import OUT, DATA
from edits.study import cases, predictions
from experiments.axis_data import annotations, states
from experiments.axis_ir import gold
from experiments.axis_route import development
from experiments.retrieve import evaluate, METRICS


def boot(diff):
    rng = np.random.default_rng(109)
    values = diff[rng.integers(len(diff), size=(5000, len(diff)))].mean(1)
    return diff.mean(), *np.quantile(values, [0.025, 0.975])


def results(df, keys, base):
    metrics = METRICS
    out = []
    for label, sub in df.groupby(keys):
        if not isinstance(label, tuple):
            label = (label,)
        ctrl = sub[sub.method == base].set_index("id")
        for name, group in sub.groupby("method"):
            g = group.set_index("id").loc[ctrl.index]
            assert g.index.is_unique and len(g) == len(ctrl)
            d, l, h = boot((g.ndcg10 - ctrl.ndcg10).to_numpy())
            out.append(
                dict(
                    **dict(zip(keys, label)),
                    method=name,
                    n=len(g),
                    **g[metrics].mean().to_dict(),
                    diff=d,
                    lo=l,
                    hi=h,
                )
            )
    return pd.DataFrame(out)


def conjunction(grid):
    data, _ = annotations()
    a, b = json.loads((OUT / "design.json").read_text())["medical"]["ids"]
    binary = [
        np.array([[int(k in r) for r in data] for k in s], dtype=np.int8)
        for s in [a, b]
    ]
    docs = states("nfcorpus")[: len(data)].astype("f")
    fc = split(len(a))
    rows = []
    for fold in range(4):
        chart = Chart(grid[:6].mean(0), fc != fold)
        ix = cases(fc, fold)[:, ::12]  # first source for each distinct target
        y = binary[0][ix[3]] * binary[1][ix[4]]
        ok = y.sum(1) > 0
        y = y[ok]
        ix = ix[:, ok]
        t, i, j, k, l = ix
        # Hold wording fixed to the first unseen template.
        assert np.all(t == 8)
        src = grid[t, i, j]
        methods = {m: out for m, out, _ in predictions(chart, src, ix)}
        methods["literal"] = grid[t, k, l]
        methods["consensus"] = grid[:6, k, l].mean(0)
        for m, q in methods.items():
            values, _, _ = evaluate(-unit(q).astype("f") @ docs.T, y)
            rows.append(
                pd.DataFrame(values, columns=METRICS).assign(
                    method=m,
                    id=k * len(a) + l,
                    fold=fold,
                    npositive=y.sum(1),
                    i=i,
                    j=j,
                    k=k,
                    l=l,
                )
            )
    raw = pd.concat(rows)
    raw.to_csv(
        OUT / "conjunction_pairs.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    summary = results(raw.assign(task="mesh"), ["task"], "literal")
    summary.to_csv(OUT / "conjunction.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)


def official(grid):
    chart = Chart(grid[:6].mean(0), np.ones(grid.shape[1:3], bool))
    frames = {name: chart.metric(name) for name in ["span", "group"]}
    _, dy = development()
    ddev = states("nfcorpus")[: dy.shape[1]]
    qdev = states("facets_dev")

    def transform(x, m, t):
        return unit(embed(x, *frames[m], t)).astype("f") if t else x.astype("f")

    search = []
    chosen = {}
    for m in frames:
        trials = []
        for t in [0, 0.25, 0.5, 0.75, 1]:
            val = evaluate(-transform(qdev, m, t) @ transform(ddev, m, t).T, dy)[0][
                :, 0
            ].mean()
            trials.append((t, val))
            search.append(dict(family=m, t=t, ndcg10=val))
        chosen[m] = max(trials, key=lambda z: z[1])[0]
    pd.DataFrame(search).to_csv(OUT / "development.csv", index=False)
    print("chosen", chosen, flush=True)
    queries = []
    costs = []
    for name in ("nfcorpus", "scifact"):
        ids, y = gold(name)
        raw = states(name)
        for model in ["cosine", "span", "group", "span_dev", "group_dev"]:
            m = model.split("_")[0]
            t = chosen[m] if model.endswith("_dev") else int(m != "cosine")
            x = transform(raw, m, t)
            doc, q = x[: y.shape[1]], x[y.shape[1] :]
            values, skew, peak = evaluate(-q @ doc.T, y)
            times = []
            for i in range(110):
                start = time.perf_counter_ns()
                np.argsort(-(q[i] @ doc.T), kind="stable")[:10]
                times.append((time.perf_counter_ns() - start) / 1000)
            queries.append(
                pd.DataFrame(values, columns=METRICS).assign(
                    dataset=name, method=model, id=ids
                )
            )
            costs.append(
                dict(
                    dataset=name,
                    method=model,
                    t=t,
                    hub=skew,
                    peak=peak,
                    index_bytes=doc.nbytes,
                    median_us=np.median(times[10:]),
                    p95_us=np.percentile(times[10:], 95),
                )
            )
    raw = pd.concat(queries)
    raw.to_csv(
        OUT / "queries.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    report = results(raw, ["dataset"], "cosine").merge(
        pd.DataFrame(costs), on=["dataset", "method"]
    )
    report.to_csv(OUT / "beir.csv", index=False)
    print(report.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    grid = unit(np.load(DATA / "edit_medical.npy")[:, :, :, -1].astype(float))
    conjunction(grid)
    official(grid)
