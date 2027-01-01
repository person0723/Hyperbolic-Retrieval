from run import (
    np,
    here,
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
    norm,
    unit,
    time,
    encode,
    lorentz,
    center,
    boost,
    directions,
    initialize,
    improve,
    SEEDS,
)
from gram import weights, certificate, refine, loss_gradient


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

    def stats(B):
        D = encode(A, B, "sphere")
        query = encode(C, B, "sphere")
        for t, v in (D, query):
            assert np.allclose(t * t - norm(v) ** 2, 1.0, atol=1e-9, rtol=0.0)
        ids, low, hits = measure(D, query)
        ratio = low[ok] / dist[ok]
        return dict(
            mare=np.abs(ratio - 1).mean(),
            p95=np.quantile(abs(ratio - 1), 0.95),
            doc_overlap=(ids[:, :, None] == ref[:, None, :]).any(2).mean(),
            overlap10=(hits[:, :, None] == target[:, None, :]).any(2).mean(),
            recall10=(np.take_along_axis(L, hits, 1)[valid].sum(1) / m[valid]).mean(),
        )

    b = center(X)
    A = boost(X, b)
    C = boost(Q, b)
    Z = A[norm(A).ravel() > 0]
    U = directions(Z)
    args = {}
    for kind in ("angle", "klein", "cosh"):
        w = weights(Z, kind)
        args[kind] = (w, *certificate(U, w, 16))
    for seed in SEEDS:
        P = improve(U, initialize(U, seed))
        yield dict(
            method="start",
            seed=seed,
            steps=0,
            initial="",
            loss="",
            bound="",
            **stats(P)
        )
        for kind, (w, const, lb) in args.items():
            B, steps = refine(U, P, w)
            f0 = const + loss_gradient(P, U, w)[0]
            f = const + loss_gradient(B, U, w)[0]
            assert f >= lb - 1e-10 and f <= f0 + 1e-10
            yield dict(
                method=kind,
                seed=seed,
                steps=steps,
                initial=f0,
                loss=f,
                bound=lb,
                **stats(B)
            )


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
    save(here / "results/pair_seeds.csv", rows)
