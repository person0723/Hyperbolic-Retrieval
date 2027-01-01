"""Test-split document-only distances and leave-self-out nearest neighbors."""

from run import (
    np,
    unit,
    norm,
    time,
    boost,
    directions,
    initialize,
    improve,
    center,
    encode,
    lorentz,
    basis,
    top,
    Path,
    texts,
    SPLITS,
    FIVE,
    save,
    here,
    ProcessPoolExecutor,
    SEEDS,
)


def maps(X):
    V = basis(X)
    P = V[:, :15]
    Y = X @ P
    yield "AHP", 0, (time(X), np.column_stack([Y, norm(X - Y @ P.T)]))
    yield "Klein_norm", 0, encode(X, V[:, :16], "sphere")
    for seed in range(10):
        B = np.random.default_rng(seed).standard_normal((16, X.shape[1])).T
        yield "RAP", seed, encode(X, B, "sphere")
    b = center(X)
    A = boost(X, b)
    U = directions(A)
    for seed in SEEDS:
        B = improve(U, initialize(U, seed))
        yield "sphere", seed, encode(A, B, "sphere")
        yield "foot", seed, encode(A, B, "foot")


def scores(X):
    rng = np.random.default_rng(20270101)
    n = len(X)
    idx = rng.choice(n, min(n, 256), replace=False)
    i = rng.integers(n, size=8192)
    j = (i + rng.integers(1, n, size=len(i))) % n

    def measure(pair):
        t, A = pair
        h = lorentz((t[idx], A[idx]), pair)
        h[np.arange(len(idx)), idx] = np.inf
        g = t[i, 0] * t[j, 0] - (A[i] * A[j]).sum(1)
        return top(h)[:, :10], np.arccosh(np.maximum(1, g))

    ref, dist = measure((time(X), X))
    ok = dist > 1e-6
    for name, seed, points in maps(X):
        ids, low = measure(points)
        if name == "foot":
            assert (low <= dist + 1e-6).all()
        ratio = low[ok] / dist[ok]
        yield dict(
            method=name,
            seed=seed,
            anchors=len(idx),
            pairs=int(ok.sum()),
            overlap10=(ids[:, :, None] == ref[:, None, :]).any(2).mean(),
            mean_ratio=ratio.mean(),
            mare=np.abs(ratio - 1).mean(),
            p95=np.quantile(abs(ratio - 1), 0.95),
        )


def run(job):
    enc, d = job
    docs, _ = texts(Path("raw") / (d + ".parquet"))
    X = np.load(Path("potion" if enc == "potion" else "cached") / (d + ".npz"))["feat"][
        : len(docs), 2
    ]
    rows = []
    for mode in (["OEM", "OEM128"] if enc == "potion" else ["OEM"]):
        A = X if mode == "OEM" else norm(X) * unit(X @ basis(X)[:, :128])
        rows.extend(dict(encoder=enc, mode=mode, domain=d, **r) for r in scores(A))
    return rows


if __name__ == "__main__":
    jobs = [(enc, d) for enc, ds in [("potion", SPLITS), ("minilm", FIVE)] for d in ds]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for part in pool.map(run, jobs) for r in part]
    save(here / "results/documents.csv", rows)
    summary = []
    for enc, mode, method in sorted(
        set((r["encoder"], r["mode"], r["method"]) for r in rows)
    ):
        ls = [
            r
            for r in rows
            if (r["encoder"], r["mode"], r["method"]) == (enc, mode, method)
        ]
        summary.append(
            dict(
                encoder=enc,
                mode=mode,
                method=method,
                **{
                    k: np.mean([r[k] for r in ls])
                    for k in ["overlap10", "mean_ratio", "mare", "p95"]
                }
            )
        )
    save(here / "results/doc_summary.csv", summary)
