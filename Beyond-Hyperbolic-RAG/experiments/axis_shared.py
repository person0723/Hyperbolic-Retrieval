"""Separate common scatter from relative contrasts at fixed storage, select on dev."""

import numpy as np
import pandas as pd
from experiments.axis_data import annotations, OUT, states
from experiments.axis_ir import gold
from experiments.axis_probe import fit
from experiments.axis_route import development
from experiments.retrieve import evaluate, METRICS
from src.geometry import direction, distances, exp0
from src.facets import frame


def shared_basis(c, d, k, budget=64):
    if not (0 <= k <= budget <= len(c)) or (budget - k) % 2:
        raise ValueError("Expected two equally sized private blocks")
    v = np.linalg.eigh(c + d)[1][:, ::-1]
    if k == budget:
        return v[:, :k]
    w = v[:, k:]
    ab = frame(w.T @ c @ w, w.T @ d @ w, (budget - k) // 2)[0]
    return np.column_stack((v[:, :k], w @ ab))


def losses(z, k, n):
    z = z.astype("f4")
    u = direction(z)
    yield "cos", distances(u[n:], u[:n], "dot")
    flat = distances(z[n:], z[:n], "l2")
    yield "euclidean", flat
    if k == z.shape[1]:
        yield "mixed", flat
        return
    h = np.hstack([exp0(2 * t) for t in np.hsplit(z[:, k:], 2)]).astype("f4")
    yield "mixed", distances(z[n:, :k], z[:n, :k], "l2") + distances(
        h[n:], h[:n], "HH"
    ) / 4


def main():
    rows, trees = annotations()
    n = len(rows)
    train = [i for i, r in enumerate(rows) if any(k in t for k in r for t in trees)]
    raw = states("nfcorpus")
    mu = raw[train].mean(0)
    x = raw[train] - mu
    c, d = fit(x, [rows[i] for i in train], trees, "tree")
    dev = np.vstack((raw[:n], states("facets_dev"))) - mu
    y = development()[1]
    assert len(dev) == n + len(y)
    grid = {k: shared_basis(c, d, k) for k in (0, 16, 32, 48, 64)}
    dev_scores = []
    for k, v in grid.items():
        for method, scores in losses(dev @ v, k, n):
            dev_scores.append(
                dict(k=k, method=method, ndcg10=evaluate(scores, y)[0][:, 0].mean())
            )
    tab = pd.DataFrame(dev_scores)
    tab.to_csv(OUT / "shared_dev.csv", index=False)
    chosen = tab.loc[tab.groupby("method").ndcg10.idxmax()].set_index("method").k
    baselines = {"pca": np.linalg.eigh(x.T @ x)[1][:, ::-1][:, :64], "tree": grid[0]}
    summary, records = [], []
    for name in ("nfcorpus", "scifact"):
        qs, g = gold(name)
        z = states(name) - mu
        ref = {}
        for label, v in baselines.items():
            u = direction(z @ v).astype("f4")
            ref[label] = evaluate(
                distances(u[g.shape[1] :], u[: g.shape[1]], "dot"), g
            )[0][:, 0]
        idx = np.random.default_rng(974).integers(len(qs), size=(5000, len(qs)))
        for method, k in chosen.items():
            scores = dict(losses(z @ grid[k], k, g.shape[1]))[method]
            values, hub, peak = evaluate(scores, g)
            records.append(
                pd.DataFrame(values, columns=METRICS).assign(
                    dataset=name, qid=qs, k=k, method=method
                )
            )
            row = dict(
                dataset=name,
                k=k,
                method=method,
                **dict(zip(METRICS, values.mean(0))),
                hub=hub,
                peak=peak
            )
            for label, base in ref.items():
                delta = values[:, 0] - base
                lo, hi = np.percentile(delta[idx].mean(1), [2.5, 97.5])
                row.update({label: delta.mean(), label + "_lo": lo, label + "_hi": hi})
            summary.append(row)
    result = pd.DataFrame(summary)
    result.to_csv(OUT / "shared.csv", index=False)
    pd.concat(records).to_csv(
        OUT / "shared_queries.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(tab.pivot(index="k", columns="method", values="ndcg10"))
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
