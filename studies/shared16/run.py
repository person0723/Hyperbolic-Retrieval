from geometry import (
    np,
    norm,
    time,
    unit,
    center,
    boost,
    directions,
    initialize,
    improve,
    objective,
    bounds,
    encode,
    lorentz,
)
from pathlib import Path
import sys, csv
from concurrent.futures import ProcessPoolExecutor

here = Path(__file__).resolve().parent
bank = here.parents[1] / "hyperbolic-ahp" / "ragbench"
sys.path.insert(0, str(bank))
from evaluate import SPLITS, FIVE, annotate, top, texts, digest, basis, save

SEEDS = range(5)


def methods(X):
    b = center(X)
    A = boost(X, b)
    U = directions(A)
    P = basis(U)[:, :16]
    O = np.zeros_like(b)
    D = directions(X)
    V = basis(D)[:, :16]
    yield "uncentered", 0, O, V, "sphere", "foot", False
    yield "centered", 0, b, P, "sphere", "foot", True
    yield "deterministic", 0, b, improve(U, P), "sphere", "foot", True
    for seed in SEEDS:
        R = initialize(U, seed)
        yield "sketch", seed, b, R, "sphere", "foot", False
        H = np.linalg.qr(np.random.default_rng(seed).standard_normal((X.shape[1], 16)))[
            0
        ]
        yield "haar", seed, b, H, "sphere", "foot", False
        B = improve(U, R)
        yield "random", seed, b, B, "sphere", "foot", True
        yield "symmetric", seed, b, B, "sphere", "sphere", False
        yield "both_foot", seed, b, B, "foot", "foot", False
        yield "no_center", seed, O, improve(
            D, initialize(D, seed)
        ), "sphere", "foot", False


def evaluate(X, Q, L, common):
    ref = top(time(Q) @ time(X).T - Q @ X.T)[:, :10]
    m = L.sum(1)
    ok = m > 0
    w = 1 / np.log2(np.arange(2, 12))
    ideal = np.r_[0, w.cumsum()][np.minimum(m[ok], 10)]

    def score(tag, seed, doc, query, f="", ub=""):
        for t, v in (doc, query):
            assert v.shape[1] == 16 and np.allclose(
                t * t - norm(v) ** 2, 1, atol=1e-9, rtol=0
            )
        h = lorentz(query, doc)
        assert h.min() >= 1 - 1e-9
        ix = top(h)[:, :10]
        nz = np.take_along_axis(L, ix, 1)[ok]
        return dict(
            **common,
            method=tag,
            seed=seed,
            objective=f,
            upper=ub,
            overlap10=(ix[:, :, None] == ref[:, None, :]).any(2).mean(),
            recall10=(nz.sum(1) / m[ok]).mean(),
            ndcg10=((nz * w).sum(1) / ideal).mean(),
            top1=(ix[:, 0] == ref[:, 0]).mean()
        )

    original = basis(X)
    p = original[:, :15]
    V = X @ p
    yield score(
        "AHP",
        0,
        (time(X), np.column_stack([V, norm(X - V @ p.T)])),
        encode(Q, np.column_stack([p, np.zeros(len(p))]), "foot"),
    )
    for tag, p in [("Klein_norm", original[:, :16]), ("Klein_foot", original[:, :16])]:
        yield score(
            tag,
            0,
            encode(X, p, "sphere"),
            encode(Q, p, "sphere" if tag == "Klein_norm" else "foot"),
        )
    for seed in range(10):
        p = np.random.default_rng(seed).standard_normal((16, X.shape[1])).T
        yield score("RAP", seed, encode(X, p, "sphere"), encode(Q, p, "sphere"))
    for tag, seed, b, P, dx, qx, cert in methods(X):
        A = boost(X, b)
        U = directions(A)
        f, ub = bounds(U, P) if cert else (objective(U, P), "")
        yield score(tag, seed, encode(A, P, dx), encode(boost(Q, b), P, qx), f, ub)


def run(job):
    enc, d, split = job
    root = Path("validation" if split == "validation" else ".")
    p = root / "raw" / (d + ".parquet")
    docs, qs = texts(p)
    label = annotate(p, docs, qs)[0] == 2
    z = np.load(root / ("potion" if enc == "potion" else "cached") / (d + ".npz"))
    assert z["digest"].item() == digest(docs + qs)
    X, Q = np.split(z["feat"][:, 2], [len(docs)])
    if split == "validation":
        test = set(texts(Path("raw") / p.name)[1])
        keep = np.array([q not in test for q in qs])
        Q, label = Q[keep], label[keep]
        if not len(Q):
            return []
    rows = []
    for mode in (["OEM", "OEM128"] if enc == "potion" and split == "test" else ["OEM"]):
        A, C = X, Q
        if mode == "OEM128":
            V = basis(X)[:, :128]
            A, C = (unit(Y @ V) * norm(Y) for Y in (X, Q))
        common = dict(
            encoder=enc,
            split=split,
            mode=mode,
            domain=d,
            docs=len(A),
            queries=len(C),
            labeled=label.any(1).sum(),
        )
        rows.extend(evaluate(A, C, label, common))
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
    save(here / "results/seeds.csv", rows)
