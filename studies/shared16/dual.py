"""Hold document codes fixed and compare different query maps."""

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
from geometry import polar
from gram import weights, refine
from report import read, root


def align(U, B):
    return polar(U.T @ unit(U @ B))


def task(job):
    enc, d, split = job
    folder = Path("validation" if split == "validation" else ".")
    p = folder / "raw" / (d + ".parquet")
    docs, qs = texts(p)
    L = annotate(p, docs, qs)[0] == 2
    z = np.load(folder / ("potion" if enc == "potion" else "cached") / (d + ".npz"))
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
            W = basis(X)[:, :128]
            A, C = (unit(Y @ W) * norm(Y) for Y in (X, Q))
        ref = top(time(C) @ time(A).T - C @ A.T)[:, :10]
        b = center(A)
        A = boost(A, b)
        C = boost(C, b)
        Z = A[norm(A).ravel() > 0]
        U = directions(Z)
        w = weights(Z, "angle")
        m = L.sum(1)
        valid = m > 0
        for seed in SEEDS:
            P = improve(U, initialize(U, seed))
            B, _ = refine(U, P, w)
            D = encode(A, B, "sphere")
            V = unit(U @ B)
            R = align(U, B)
            for name, J, role in [
                ("same", B, "sphere"),
                ("initial", P, "foot"),
                ("polar", polar(B), "foot"),
                ("aligned", R, "foot"),
                ("aligned_sphere", R, "sphere"),
            ]:
                tq, yq = encode(C, J, role)
                assert np.allclose(tq * tq - norm(yq) ** 2, 1, atol=1e-9, rtol=0.0)
                risk = ""
                if role == "foot":
                    risk = np.mean(norm(U - V @ J.T) ** 2)
                    assert risk + 1e-10 >= np.mean(norm(U - V @ R.T) ** 2)
                ix = top(lorentz((tq, yq), D))[:, :10]
                rows.append(
                    dict(
                        encoder=enc,
                        split=split,
                        mode=mode,
                        domain=d,
                        seed=seed,
                        method=name,
                        risk=risk,
                        overlap10=(ix[:, :, None] == ref[:, None, :]).any(2).mean(),
                        recall10=(
                            np.take_along_axis(L, ix, 1)[valid].sum(1) / m[valid]
                        ).mean(),
                    )
                )
        print(enc, split, d, mode, flush=True)
    return rows


def report(rows):
    key = lambda r: (r["encoder"], r["split"], r["mode"], r["domain"], int(r["seed"]))
    ref = {key(r): r for r in read(root / "pair_seeds.csv") if r["method"] == "angle"}
    for row in rows:
        if row["method"] == "same":
            for k in ["overlap10", "recall10"]:
                assert abs(row[k] - float(ref[key(row)][k])) < 1e-9
    summary = []
    for enc, split, mode, tag in sorted(
        set((r["encoder"], r["split"], r["mode"], r["method"]) for r in rows)
    ):
        ls = [
            r
            for r in rows
            if (r["encoder"], r["split"], r["mode"], r["method"])
            == (enc, split, mode, tag)
        ]
        domains = sorted(set(r["domain"] for r in ls))
        assert len(ls) == len(domains) * 5
        details = {}
        for k in ["overlap10", "recall10"]:
            details[k] = np.mean([r[k] for r in ls])
            delta = np.array(
                [
                    np.mean(
                        [r[k] - float(ref[key(r)][k]) for r in ls if r["domain"] == d]
                    )
                    for d in domains
                ]
            )
            lo, hi = np.quantile(
                np.random.default_rng(42).choice(delta, (5000, len(domains))).mean(1),
                [0.025, 0.975],
            )
            details.update(
                {
                    k + "_delta": delta.mean(),
                    k + "_lo": lo,
                    k + "_hi": hi,
                    k + "_wins": int((delta > 1.0e-12).sum()),
                }
            )
        summary.append(
            dict(
                encoder=enc,
                split=split,
                mode=mode,
                method=tag,
                risk=np.mean([r["risk"] for r in ls]) if ls[0]["risk"] != "" else "",
                **details
            )
        )
    save(root / "dual_summary.csv", summary)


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
                task, sorted(jobs, key=lambda job: large.get(job[1], 3))
            )
            for r in batch
        ]
    save(root / "dual_seeds.csv", rows)
    report(rows)
