"""Isolate direct transport from flat transport through the reference plane."""

import numpy as np
import pandas as pd
from transport.geometry import polar, frames, contrasts
from transport.data import load, design, OUT
from experiments.axis_data import states
from experiments.axis_route import development
from experiments.axis_ir import gold
from experiments.retrieve import evaluate, METRICS
from src.geometry import direction


def operators(f):
    overlap = f.transpose(0, 2, 1)[:, None] @ f[None]
    return overlap, polar(overlap)


def coordinates(z, f, mu, proto):
    groups = np.argmax((z - mu) @ proto.T, axis=1)
    coords = np.einsum("np,npr->nr", z, f[groups])
    # Block-sparse representation makes all pairs a single matrix product.
    packed = np.zeros((len(z), len(f), 2))
    packed[np.arange(len(z)), groups] = coords
    return packed.reshape(len(z), -1)


def corrections(q, d, f, mu, proto):
    overlap, route = operators(f)
    a, b = [coordinates(t, f, mu, proto) for t in (q, d)]

    def apply(m):
        return a @ m.transpose(0, 2, 1, 3).reshape(a.shape[1], -1) @ b.T

    return {"flat": apply(np.eye(2) - overlap), "polar": apply(route - overlap)}


def bootstrap(diff):
    idx = np.random.default_rng(778).integers(len(diff), size=(5000, len(diff)))
    return [diff.mean(), *np.quantile(diff[idx].mean(1), [0.025, 0.975])]


def run():
    data = load()
    raw = data[0]
    mu = raw.mean(0)
    qnames, y = development()
    dev = states("facets_dev")
    doc = states("nfcorpus")[: y.shape[1]]
    assert len(qnames) == len(dev)
    devbase = dev @ doc.T
    tasks = {}
    for name in ("nfcorpus", "scifact"):
        qs, truth = gold(name)
        d = states(name)[: truth.shape[1]]
        q = states(name)[len(d) :]
        tasks[name] = (qs, truth, q, d, q @ d.T)
    grid = []
    reports = []
    details = []
    for side in [0, 1]:
        x, u, keys, g, z, models, _ = design(data, side)
        proto = direction(g.T @ (raw - mu))
        for mode in ["raw", "direct"]:
            tag = dict(context="CD"[side], adjustment=mode)
            a = contrasts(x, models[mode])
            search = []
            for scale in (0, 3, 6, 12):
                f = frames(u, a, scale)
                ch = corrections(dev, doc, f, mu, proto)
                for method in ["polar", "flat"]:
                    score = devbase if not scale else devbase + ch[method]
                    value = evaluate(-score, y)[0][:, 0].mean()
                    grid.append(dict(**tag, t=scale, method=method, ndcg10=value))
                    if method == "polar":
                        search.append((value, scale))
            chosen = max(search, key=lambda p: p[0])[1]
            for scale in sorted({12, chosen}):
                f = frames(u, a, scale)
                ov, _ = operators(f)
                for name, (qs, truth, q, d, base) in tasks.items():
                    ch = corrections(q, d, f, mu, proto)
                    val = {}
                    meta = dict(**tag, dataset=name, t=scale, selected=scale == chosen)
                    for method in ["cos", "flat", "polar"]:
                        sc = (
                            base if method == "cos" or scale == 0 else base + ch[method]
                        )
                        scores, skew, peak = evaluate(-sc, truth)
                        val[method] = scores[:, 0]
                        details.append(
                            pd.DataFrame(scores, columns=METRICS).assign(
                                **meta, method=method, qid=qs
                            )
                        )
                    row = dict(
                        **meta,
                        min_sv=np.linalg.svd(ov, compute_uv=False).min(),
                        rms=np.sqrt(np.mean((ch["polar"] - ch["flat"]) ** 2)),
                        **{m: v.mean() for m, v in val.items()},
                        recall10=scores[:, 1].mean(),
                        recall100=scores[:, 2].mean(),
                        mrr=scores[:, 3].mean(),
                        hub=skew,
                        peak=peak
                    )
                    for m in ["cos", "flat"]:
                        row["d_" + m], row["lo_" + m], row["hi_" + m] = bootstrap(
                            val["polar"] - val[m]
                        )
                    reports.append(row)
            print(tag, chosen, flush=True)
    pd.DataFrame(grid).to_csv(OUT / "dev.csv", index=False)
    pd.DataFrame(reports).to_csv(OUT / "retrieval.csv", index=False)
    pd.concat(details).to_csv(
        OUT / "queries.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )


if __name__ == "__main__":
    run()
