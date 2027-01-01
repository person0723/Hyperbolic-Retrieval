"""Diagnostic only. Full spectrum for a priori expectation bound and posterior error bounds."""

from direct import (
    np,
    here,
    sketch,
    allocate,
    unit,
    norm,
    root,
    directions,
    center,
    boost,
)
from run import save, texts, Path, SPLITS


def observe(U, P, lam):
    k = P.shape[1]
    n = len(U)
    Z = U @ allocate(U, P)
    V = unit(Z)
    Q = Z @ root(Z.T @ Z / n, -0.5)
    # Q/sqrt(n) has orthonormal columns.
    GQ = U @ (U.T @ Q / n)
    S = Q.T @ GQ / n
    leakage = np.linalg.norm(GQ - Q @ S) / np.sqrt(n)
    eta = np.linalg.norm(norm(Z) - 1) / np.sqrt(n)
    h = (np.linalg.norm(V, 2) + np.linalg.norm(Z, 2)) * eta / np.sqrt(n)
    upper = h * h + 2 * np.sqrt(2) * leakage * h

    def loss(D):
        return (
            np.sum(lam**2) + np.sum((D.T @ D / n) ** 2) - 2 * np.sum((U.T @ D / n) ** 2)
        )

    before = loss(Z)
    after = loss(V)
    assert after <= before + upper + 1e-10
    return dict(
        trace_missing=lam[:k].sum() - np.sum((U @ P) ** 2) / n,
        raw=before,
        normalized=after,
        eta=eta,
        leakage=leakage,
        increase_bound=upper,
    )


def main():
    rows = []
    for d in SPLITS:
        docs, _ = texts(Path("raw") / (d + ".parquet"))
        X = np.load(Path("potion") / (d + ".npz"))["feat"][: len(docs), 2]
        U = directions(boost(X, center(X)))
        lam = np.maximum(np.linalg.eigvalsh(U.T @ U / len(U))[::-1], 0)
        for depth in range(3):
            bound = (
                (lam[16:] ** (2 * depth + 1)).sum()
                * (lam[:16] ** (-2 * depth)).sum()
                / 15
            )
            for seed in range(5):
                P = sketch(U, seed, depth=depth)
                rows.append(
                    dict(
                        domain=d,
                        depth=depth,
                        seed=seed,
                        mean_trace_bound=min(lam[:16].sum(), bound),
                        **observe(U, P, lam)
                    )
                )
    save(here / "results/spectrum.csv", rows)


if __name__ == "__main__":
    main()
