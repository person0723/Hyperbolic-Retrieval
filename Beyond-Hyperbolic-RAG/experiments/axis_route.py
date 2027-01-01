"""Dev-chosen asymmetric query operator with an explicit no-op."""

import json
import numpy as np
import pandas as pd
from src.corpus import corpus, DATA
from src.facets import frame
from experiments.axis_data import states, annotations, OUT
from experiments.axis_ir import gold
from experiments.axis_probe import fit
from experiments.axis_transfer import name_basis
from experiments.retrieve import evaluate, METRICS


def development():
    docs, test, _ = corpus("nfcorpus")
    base = DATA / "nfcorpus"
    rels = pd.read_csv(base / "qrels/dev.tsv", sep="\t", dtype=str)
    queries = {
        r["_id"]: r["text"] for r in map(json.loads, open(base / "queries.jsonl"))
    }

    def key(s):
        return " ".join(s.casefold().split())

    stop = {key(s) for s in test.values()}
    qs = [q for q in rels["query-id"].unique() if key(queries[q]) not in stop]
    a = {k: i for i, k in enumerate(qs)}
    b = {k: i for i, k in enumerate(docs)}
    y = np.zeros((len(qs), len(docs)), dtype="int8")
    for q, d, r in rels.values:
        if q in a:
            y[a[q], b[d]] = int(r)
    return [queries[q] for q in qs], y


def query_terms(q, d, mu, V, gate):
    a, b = np.hsplit(V, 2)
    u = (q - mu) @ a
    v = (q - mu) @ b
    ea = np.sum(u * u, 1)
    eb = np.sum(v * v, 1)
    z = (ea - eb) / np.maximum(ea + eb, 1e-12)
    # Correction applied only to the query. Candidate vectors remain unchanged.
    change = u @ a.T - v @ b.T
    if gate == "adaptive":
        change = z[:, None] * change
    return (change @ d.T).astype("f4")


def main():
    rows, trees = annotations()
    n = len(rows)
    x = states("nfcorpus")
    texts, gy = development()
    dev = states("facets_dev")
    assert len(dev) == len(texts) == len(gy)
    _, test_y = gold("nfcorpus")
    train = np.array(
        [i for i, row in enumerate(rows) if any(k in t for k in row for t in trees)]
    )
    mu = x[train].mean(0)
    labels = [rows[i] for i in train]
    data = x[train] - mu
    bases = {m: frame(*fit(data, labels, trees, m), 32)[0] for m in ("tree", "flat")}
    bases["names"] = name_basis(labels, trees, "union", "docs", data)
    bases["pca"] = (
        np.linalg.eigh(data.T @ data)[1][:, ::-1][:, :64]
        .reshape(384, 32, 2)
        .transpose(0, 2, 1)
        .reshape(384, 64)
    )
    d = x[:n]
    q = x[n:]
    ref, ref_dev = (q @ d.T).astype("f4"), (dev @ d.T).astype("f4")
    original = evaluate(-ref, test_y)[0]
    selected = []
    all_dev = []
    for label, V in bases.items():
        for gate in ["adaptive", "constant"]:
            delta = query_terms(dev, d, mu, V, gate)
            scores = []
            for eta in (0, -0.25, 0.25, -0.5, 0.5, -1, 1, -2, 2):
                value = evaluate(-ref_dev - eta * delta, gy)[0][:, 0].mean()
                scores.append((eta, value))
                all_dev.append(
                    dict(model=label, gate=gate, n=len(gy), eta=eta, ndcg10=value)
                )
            a, b = max(scores, key=lambda z: z[1])
            change = query_terms(q, d, mu, V, gate)
            result, hub, peak = evaluate(-ref - a * change, test_y)
            delta = result[:, 0] - original[:, 0]
            boot = np.random.default_rng(77).choice(delta, (5000, len(delta))).mean(1)
            selected.append(
                dict(
                    model=label,
                    gate=gate,
                    eta=a,
                    dev=b,
                    **dict(zip(METRICS, result.mean(0))),
                    delta=delta.mean(),
                    lo=np.percentile(boot, 2.5),
                    hi=np.percentile(boot, 97.5),
                    hub=hub,
                    peak=peak
                )
            )
    pd.DataFrame(all_dev).to_csv(OUT / "route_dev.csv", index=False)
    tab = pd.DataFrame(selected)
    tab.to_csv(OUT / "route.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
