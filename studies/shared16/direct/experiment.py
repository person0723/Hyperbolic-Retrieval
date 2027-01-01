from direct import (
    here,
    np,
    unit,
    norm,
    directions,
    boost,
    center,
    encode,
    polar,
    build,
    parts,
)
from run import (
    Path,
    ProcessPoolExecutor,
    SPLITS,
    FIVE,
    save,
    annotate,
    texts,
    digest,
    basis,
    top,
    time,
    lorentz,
    SEEDS,
)
from geometry import initialize, improve
from gram import refine, certificate


def evaluate(X, Q, L):
    rng = np.random.default_rng(20270101)
    n = len(X)
    idx = rng.choice(n, min(n, 256), replace=False)
    i = rng.integers(n, size=8192)
    j = (i + rng.integers(1, n, size=len(i))) % n

    def measure(doc, query):
        t, A = doc
        h = lorentz((t[idx], A[idx]), doc)
        h[np.arange(len(idx)), idx] = np.inf
        g = t[i, 0] * t[j, 0] - (A[i] * A[j]).sum(1)
        return (
            top(h)[:, :10],
            np.arccosh(np.maximum(1, g)),
            top(lorentz(query, doc))[:, :10],
        )

    ref, dist, target = measure((time(X), X), (time(Q), Q))
    ok = dist > 1e-6
    m = L.sum(1)
    valid = m > 0
    b = center(X)
    A = boost(X, b)
    C = boost(Q, b)
    U = directions(A)
    w = np.ones((len(U), 1)) / len(U)
    const, bound = certificate(U, w, 16)

    def ranks(hits):
        return (
            (hits[:, :, None] == target[:, None, :]).any(2).mean(),
            (np.take_along_axis(L, hits, 1)[valid].sum(1) / m[valid]).mean(),
        )

    def stats(B, name, seed):
        D = encode(A, B, "sphere")
        query = encode(C, B, "sphere")
        for t, v in (D, query):
            assert v.shape[1] == 16 and np.allclose(
                t * t - norm(v) ** 2, 1.0, atol=1e-9, rtol=0.0
            )
        ids, low, hits = measure(D, query)
        ratio = low[ok] / dist[ok]
        overlap, recall = ranks(hits)
        loss, floor, excess = parts(U, B, const)
        assert floor >= bound - 1e-10
        ao = ar = ""
        if name in ("one", "response", "trained", "exact"):
            R = polar(U.T @ unit(U @ B))
            ao, ar = ranks(top(lorentz(encode(C, R, "foot"), D))[:, :10])
        return dict(
            method=name,
            seed=seed,
            bound=bound,
            loss=loss,
            span_gap=floor - bound,
            scale_gap=excess,
            mare=np.abs(ratio - 1).mean(),
            p95=np.quantile(abs(ratio - 1), 0.95),
            doc_overlap=(ids[:, :, None] == ref[:, None, :]).any(2).mean(),
            overlap10=overlap,
            recall10=recall,
            aligned_overlap=ao,
            aligned_recall=ar,
        )

    yield stats(build(U, method="exact"), "exact", 0)
    for seed in SEEDS:
        for name in ("plain", "single", "short", "one", "twice", "response"):
            yield stats(build(U, seed, method=name), name, seed)
        P = improve(U, initialize(U, seed))
        B, _ = refine(U, P, w)
        yield stats(B, "trained", seed)


def run(job):
    enc, d, split = job
    root = Path("validation" if split == "validation" else ".")
    p = root / "raw" / (d + ".parquet")
    docs, qs = texts(p)
    L = annotate(p, docs, qs)[0] == 2
    z = np.load(root / ("potion" if enc == "potion" else "cached") / (d + ".npz"))
    assert z["digest"].item() == digest(docs + qs)
    X, Q = np.split(z["feat"][:, 2], [len(docs)])
    if split == "validation":
        test = set(texts(Path("raw") / p.name)[1])
        keep = np.array([q not in test for q in qs])
        L, Q = L[keep], Q[keep]
        if not len(Q):
            return []
    rows = []
    for mode in (["OEM", "OEM128"] if enc == "potion" and split == "test" else ["OEM"]):
        A, C = X, Q
        if mode == "OEM128":
            V = basis(X)[:, :128]
            A, C = (unit(Y @ V) * norm(Y) for Y in (X, Q))
        for record in evaluate(A, C, L):
            rows.append(dict(encoder=enc, split=split, mode=mode, domain=d, **record))
        print(enc, split, d, mode, flush=True)
    return rows


if __name__ == "__main__":
    jobs = [
        (enc, d, sp)
        for sp in ["test", "validation"]
        for enc, ds in [("potion", SPLITS), ("minilm", FIVE)]
        for d in ds
    ]
    large = {"pubmedqa": 0, "msmarco": 1, "hagrid": 2}
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [
            r
            for batch in pool.map(
                run, sorted(jobs, key=lambda job: large.get(job[1], 3))
            )
            for r in batch
        ]
    save(here / "results/runs.csv", rows)
