"""Transport a map estimated from NFCorpus titles and metadata to both BEIR tasks."""

import numpy as np
import pandas as pd
from experiments.axis_data import annotations, states, OUT
from experiments.axis_probe import fit
from experiments.retrieve import evaluate, METRICS
from src.corpus import SETS, corpus
from src.facets import frame
from src.geometry import direction, project, exp0, distances


def maps(x, labels, trees):
    c, d = fit(x, labels, trees, "tree")
    print("train", x.shape, flush=True)
    yield "tree", 0, frame(c, d, 32)[0]
    yield "sum", 0, frame(c, d, 32, "sum")[0]
    yield "flat", 0, frame(*fit(x, labels, trees, "flat"), 32)[0]
    yield "pca", 0, np.linalg.eigh(x.T @ x)[1][:, ::-1][:, :64].reshape(
        384, 32, 2
    ).transpose(0, 2, 1).reshape(384, 64)
    for j in range(10):
        yield "random", j, project(j + 17)[:, :64]
        yield "shuffle", j, frame(*fit(x, labels, trees, "shuffle", j + 703), 32)[0]


def gold(name):
    docs, qs, rels = corpus(name)
    gold = np.zeros((len(qs), len(docs)), dtype="int8")
    ix = {d: i for i, d in enumerate(docs)}
    for j, q in enumerate(qs):
        for d, s in rels[q].items():
            gold[j, ix[d]] = s
    return list(qs), gold


def models(x, basis):
    u = x @ basis
    a, b = np.hsplit(u, 2)
    A, B = direction(a), direction(b)
    yield "angle64", "dot", direction(u)
    yield "blocks64", "dot", np.hstack([A, B]) / np.sqrt(2)
    yield "shell64", "HH", np.sinh(1.0) * np.hstack([A, B])
    # Unit-norm full representation before centering, fixed chart scale.
    yield "variable64", "HH", np.hstack((exp0(2 * a), exp0(2 * b)))
    yield "single64", "H", exp0(2 * u)
    yield "flat64", "l2", u
    yield "boost384", "dot", direction(x + (np.sqrt(2) - 1) * u @ basis.T)


def run():
    rows, trees = annotations()
    train = np.array(
        [i for i, r in enumerate(rows) if any(k in t for k in r for t in trees)]
    )
    raw = {name: states(name) for name in SETS}
    center = raw["nfcorpus"][train].mean(0)
    tasks = {name: gold(name) for name in SETS}
    results = []
    per = []

    def collect(name, method, rep, variant, metric, x):
        qs, y = tasks[name]
        n = y.shape[1]
        x = x.astype("f4")
        values, hub, peak = evaluate(distances(x[n:], x[:n], metric), y)
        rec = dict(dataset=name, frame=method, rep=rep, variant=variant)
        results.append(
            dict(
                **rec,
                **dict(zip(METRICS, values.mean(0))),
                skew=hub,
                peak=peak,
                bytes=x[:n].nbytes
            )
        )
        per.append(pd.DataFrame(values, columns=METRICS).assign(qid=qs, **rec))

    for name in SETS:
        collect(name, "base", 0, "cos384", "dot", raw[name])
        collect(name, "base", 0, "center384", "dot", direction(raw[name] - center))
    for method, rep, basis in maps(
        raw["nfcorpus"][train] - center, [rows[i] for i in train], trees
    ):
        print(method, rep, flush=True)
        for name in SETS:
            for v, m, x in models(raw[name] - center, basis):
                collect(name, method, rep, v, m, x)
    pd.DataFrame(results).to_csv(OUT / "ir.csv", index=False)
    df = pd.concat(per)
    df.to_csv(
        OUT / "ir_queries.csv.gz",
        index=False,
        float_format="%.8g",
        compression={"method": "gzip", "mtime": 0},
    )
    pairs = []
    for name in SETS:
        m = df[df.dataset == name].pivot_table(
            index="qid", columns=["frame", "variant"], values="ndcg10"
        )
        rng = np.random.default_rng(699)
        idx = rng.integers(len(m), size=(5000, len(m)))
        for v in ["angle64", "blocks64", "shell64", "variable64", "boost384"]:
            comparisons = [
                (t, v) for t in ["pca", "flat", "sum", "random", "shuffle"]
            ] + [("base", "cos384"), ("base", "center384")]
            if v != "boost384":
                comparisons += [
                    ("tree", w)
                    for w in ["angle64", "blocks64", "flat64", "single64"]
                    if w != v
                ]
            for key in comparisons:
                diff = (m["tree", v] - m[key]).values
                lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
                pairs.append(
                    dict(
                        dataset=name,
                        model=v,
                        control=key[0],
                        other=key[1],
                        delta=diff.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    pd.DataFrame(pairs).to_csv(OUT / "ir_paired.csv", index=False)


if __name__ == "__main__":
    run()
