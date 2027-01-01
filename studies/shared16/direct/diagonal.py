"""Post-hoc lower bounds for the unit-diagonal problem. No role in fitting the matrix."""

from direct import np, here, unit, build, directions, boost, center, parts
from run import save, texts, Path, SPLITS, FIVE
from gram import certificate
from scipy.sparse.linalg import eigsh, LinearOperator


def lower(U, d, k, const, small=False):
    n = len(d)

    def op(X):
        return U @ (U.T @ X) / n + d[:, None] * X

    if n <= k + 1 or small:
        eig = np.linalg.eigvalsh(U @ U.T / n + np.diag(d))[::-1][:k]
        residual = 0.0
    else:
        H = LinearOperator(
            (n, n), matvec=lambda v: op(v.reshape(n, 1))[:, 0], matmat=op, dtype=float
        )
        val, Q = eigsh(
            H,
            k=k + 1,
            which="LA",
            ncv=min(n, 4 * k + 1),
            tol=1e-11,
            v0=np.random.default_rng(0).normal(size=n),
        )
        # Isolate a k-dimensional top block, cross-check the count by inertia.
        order = np.argsort(-val)
        t = (val[order[k - 1]] + val[order[k]]) / 2
        assert np.all(abs(t - d) > 1e-13)
        S = U.T @ (U / (t - d)[:, None]) / n - np.eye(U.shape[1])
        inertia = np.linalg.eigvalsh((S + S.T) / 2)
        assert np.min(abs(inertia)) > 1e-11
        assert (d > t).sum() + (inertia > 0).sum() == k
        Q = np.linalg.qr(Q[:, order[:k]], mode="reduced")[0]
        Hq = op(Q)
        A = Q.T @ Hq
        eig = np.linalg.eigvalsh((A + A.T) / 2)[::-1]
        residual = np.linalg.norm(Hq - Q @ A)
        assert eig[-1] - t > 2 * residual + 1e-11
        eig = eig + residual + 1e-11
    th = (eig.cumsum() - 1) / np.arange(1, k + 1)
    mu = th[np.flatnonzero(eig > th)[-1]]
    b = np.maximum(eig - mu, 0.0)
    assert np.isclose(b.sum(), 1)
    return const + 2 * d.mean() + b @ b - 2 * b @ eig, residual


def shifts(U, V):
    n = len(U)
    d = ((V @ (V.T @ V / n) - U @ (U.T @ V / n)) * V).sum(1)
    return d - d.mean()


def evaluate(enc, name):
    docs, _ = texts(Path("raw") / (name + ".parquet"))
    X = np.load(Path("potion" if enc == "potion" else "cached") / (name + ".npz"))[
        "feat"
    ][: len(docs), 2]
    U = directions(boost(X, center(X)))
    const, lb = certificate(U, np.ones((len(U), 1)) / len(U), 16)
    B = build(U, 0, method="response")
    d = shifts(U, unit(U @ B))
    vals = [lb]
    res = 0.0
    for t in [0.25, 0.5, 0.75, 1.0]:
        l, e = lower(U, t * d, 16, const)
        vals.append(l)
        res = max(res, e)
    return dict(
        encoder=enc,
        domain=name,
        trace=lb,
        quarter=vals[1],
        half=vals[2],
        three_quarters=vals[3],
        full=vals[4],
        tightest=max(vals),
        max_eigen_residual=res,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(472)
    for _ in range(5):
        U = unit(rng.normal(size=(90, 29)))
        const, lb = certificate(U, np.ones((90, 1)) / 90, 8)
        V = unit(U @ build(U, 0, 8, "response"))
        d = shifts(U, V)
        for shift in (d, np.zeros(len(d)), rng.normal(size=len(d))):
            a, res = lower(U, shift, 8, const)
            b, _ = lower(U, shift, 8, const, True)
            assert (
                abs(a - b) < 1e-9
                and a <= np.sum((U @ U.T - V @ V.T) ** 2) / len(U) ** 2 + 1e-10
            )
    rows = [
        evaluate(enc, name)
        for enc, ds in [("potion", SPLITS), ("minilm", FIVE)]
        for name in ds
    ]
    save(here / "results/diagonal.csv", rows)
    from report_direct import read, out

    data = read(out / "runs.csv")
    summary = []
    for enc in ["potion", "minilm"]:
        cert = {v["domain"]: v["tightest"] for v in rows if v["encoder"] == enc}
        for tag in ["one", "response", "exact", "trained", "short", "twice"]:
            group = [
                r
                for r in data
                if r["encoder"] == enc
                and r["mode"] == "OEM"
                and r["split"] == "test"
                and r["method"] == tag
            ]
            loss = np.array([float(r["loss"]) for r in group])
            low = np.array([cert[r["domain"]] for r in group])
            assert np.all(low > 0) and np.min(loss - low) > -1e-9
            summary.append(
                dict(
                    encoder=enc,
                    method=tag,
                    lower=low.mean(),
                    loss=loss.mean(),
                    macro_relative_bound=loss.mean() / low.mean() - 1,
                    mean_relative_bound=np.mean(loss / low - 1),
                    max_relative_bound=np.max(loss / low - 1),
                )
            )
    save(out / "gaps.csv", summary)
