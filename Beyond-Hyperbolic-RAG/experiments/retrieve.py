"""Exact full-collection evaluation. Run from the project root."""

import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.stats import skew, spearmanr
from src.corpus import corpus, cached, SETS
from src.geometry import methods, project, distances, idf, norm

DIMS = (64, 128, 384)
SEEDS = (17, 29, 43)
METRICS = ["ndcg10", "recall10", "recall100", "mrr"]


def evaluate(scores, gold):
    # Ties in favor of lower original corpus row number.
    order = np.argsort(scores, axis=1, kind="stable")
    ranked = np.take_along_axis(gold, order, axis=1)
    ideal = np.sort(gold, axis=1)[:, ::-1]
    discount = 1 / np.log2(np.arange(2, 12))
    ndcg = (ranked[:, :10] @ discount) / (ideal[:, :10] @ discount)
    hits = ranked > 0
    r10 = hits[:, :10].sum(1) / hits.sum(1)
    r100 = hits[:, :100].sum(1) / hits.sum(1)
    mrr = 1 / (1 + np.argmax(hits, axis=1))
    counts = np.bincount(order[:, :10].ravel(), minlength=gold.shape[1])
    return np.array([ndcg, r10, r100, mrr]).T, skew(counts), counts.max()


def latency(q, d, metric):
    # Same exact scan and deterministic full sort. Query vectors precomputed.
    times = []
    for i in range(110):
        t = time.perf_counter_ns()
        distances(q[i : i + 1], d, metric)[0].argsort(kind="stable")[:10]
        times.append((time.perf_counter_ns() - t) / 1e3)
    return np.median(times[10:]), np.percentile(times[10:], 95)


def representations(tokens, ids, ofs, n, seed, dim, scale=1.0):
    matrix = project(seed)[:, :dim].copy()
    matrix *= np.sqrt(384 / dim) * scale / 7
    lookup = idf(ids, ofs, n)
    stack = {}
    for i in range(0, len(ofs) - 1, 64):
        r = ofs[i : i + 65]
        sl = slice(r[0], r[-1])
        v = tokens[sl] @ matrix
        batch = methods(v, r - r[0], lookup[ids[sl]])
        for k, (metric, x) in batch.items():
            stack.setdefault(k, (metric, []))[1].append(x)
    return {k: (m, np.vstack(xx).astype("f4")) for k, (m, xx) in stack.items()}


def run(name):
    docs, queries, qrels = corpus(name)
    n = len(docs)
    keys = {k: i for i, k in enumerate(docs)}
    gold = np.zeros((len(queries), n), dtype="int8")
    for i, q in enumerate(queries):
        for d, s in qrels[q].items():
            gold[i, keys[d]] = s
    tokens, ids, ofs = cached(name + "_titles")
    assert len(ofs) == n + len(queries) + 1 and (gold.sum(1) > 0).all()
    out, per, rad = [], [], []
    configs = [(s, d, 1.0) for s in SEEDS for d in DIMS] + [
        (17, 384, s) for s in (0.5, 2.0)
    ]
    for seed, dim, scale in configs:
        meta = dict(dataset=name, seed=seed, dim=dim, scale=scale)
        print(meta, flush=True)
        reps = representations(tokens, ids, ofs, n, seed, dim, scale)
        raw = norm(reps["L2"][1]).ravel()
        r = {
            k: np.arcsinh(norm(reps[k][1].astype(float))).ravel()
            for k in ("Ein", "OEM", "Anchor", "Centroid")
        }
        a, b = [np.arcsinh(norm(x)).ravel() for x in np.hsplit(reps["Routed"][1], 2)]
        for group, ix in [("doc", slice(0, n)), ("query", slice(n, None))]:
            diff = (r["OEM"] - r["Ein"])[ix]
            lengths = np.diff(ofs)[ix]
            rad.append(
                dict(
                    **meta,
                    group=group,
                    count=len(diff),
                    decreases=int((diff < -1e-6).sum()),
                    median_change=np.median(diff),
                    median_raw=np.median(raw[ix]),
                    **{"median_" + k: np.median(t[ix]) for k, t in r.items()},
                    route_corr=spearmanr(a[ix], b[ix]).statistic,
                    first_length=spearmanr(a[ix], lengths).statistic,
                    second_length=spearmanr(b[ix], lengths).statistic
                )
            )
        for k, (metric, x) in reps.items():
            d, q = x[:n], x[n:]
            mat = distances(q, d, metric)
            assert np.isfinite(mat).all()
            scores, hub, peak = evaluate(mat, gold)
            timing = (
                latency(q, d, metric) if seed == 17 and scale == 1 else (np.nan, np.nan)
            )
            out.append(
                dict(
                    **meta,
                    model=k,
                    **dict(zip(METRICS, scores.mean(0))),
                    skew10=hub,
                    max10=peak,
                    index_bytes=d.nbytes,
                    us50=timing[0],
                    us95=timing[1]
                )
            )
            per.append(
                pd.DataFrame(scores, columns=METRICS).assign(
                    qid=list(queries), model=k, seed=seed, dim=dim, scale=scale
                )
            )
        pd.DataFrame(out).to_csv("results/" + name + ".csv", index=False)
        pd.DataFrame(rad).to_csv("results/" + name + "_radii.csv", index=False)
        pd.concat(per).to_csv(
            "results/" + name + "_queries.csv.gz",
            index=False,
            float_format="%.9g",
            compression={"method": "gzip", "mtime": 0},
        )


if __name__ == "__main__":
    import sys

    with threadpool_limits(limits=1):
        for name in sys.argv[1:] or SETS:
            run(name)
