from direct import np, root, parts, sketch, allocate, unit, norm, exact, response, build
from gram import certificate


def check():
    rng = np.random.default_rng(78)
    for n, d, k in [(120, 74, 8), (101, 120, 16), (200, 80, 16)]:
        U = unit(rng.standard_normal((n, d)) * np.exp(rng.normal(0, 1, size=d)))
        const, lb = certificate(U, np.ones((n, 1)) / n, k)
        G = U @ U.T / n
        for P in [exact(U, k), sketch(U, 2, k, 2 * k)]:
            B = allocate(U, P)
            Z = U @ B
            H = Z @ Z.T / n
            assert np.isclose(np.trace(H), 1.0)
            V = unit(Z)
            F = V @ V.T / n
            loss, lower, extra = parts(U, B, const)
            assert lb <= lower + 1e-10 and extra >= 0
            assert np.isclose(loss, np.sum((G - F) ** 2))
            D = Z / np.sqrt(n) @ root(Z.T @ Z / n, -0.5)
            L = D @ D.T
            A = np.eye(n) - L
            S = D.T @ G @ D
            mu = (1 - np.trace(S)) / k
            assert np.allclose(H, D @ (S + mu * np.eye(k)) @ D.T)
            delta = F - H
            lhs = loss - np.sum((H - G) ** 2)
            rhs = (
                (delta**2).sum()
                - 2 * np.sum((A @ G @ A + mu * A) * F)
                - 4 * np.sum((A @ G @ L) * delta)
            )
            assert np.isclose(lhs, rhs)
            eta = np.sqrt(np.mean((norm(Z) - 1) ** 2))
            bnd = eta * (np.linalg.norm(Z, 2) + np.linalg.norm(V, 2)) / np.sqrt(n)
            assert np.linalg.norm(delta) <= bnd + 1.0e-10
            assert (
                lhs <= bnd**2 + 2 * np.sqrt(2) * np.linalg.norm(A @ G @ L) * bnd + 1e-10
            )
            if np.allclose(P, exact(U, k)):
                assert abs(np.sum((G - H) ** 2) - lb) < 1.0e-10
            for z in [Z, V]:
                q = np.linalg.qr(z)[0]
                for _ in range(4):
                    w = rng.normal(size=(k, k))
                    w = w @ w.T
                    w /= np.trace(w)
                    f = np.sum((G - q @ w @ q.T) ** 2)
                    assert (
                        f >= np.sum((G - H) ** 2) - 1e-10
                        if z is Z
                        else f >= lower - 1e-10
                    )
            E, (Y, C, R, Q, W, J) = response(U, B, True)
            assert np.allclose((Y * R).sum(1), 1.0)
            grad = R @ C - U @ (U.T @ Y / n)
            assert np.allclose(grad, Y * (grad * Y).sum(1, keepdims=True))
            assert np.allclose(W.T @ (W @ J - R), 0, atol=1.0e-8)
            for tag in [
                "one",
                "twice",
                "response",
                "exact",
                "short",
                "single",
                "plain",
            ]:
                M = build(U, 1, k, tag)
                err, floor, excess = parts(U, M, const)
                assert np.isfinite(err) and floor >= lb - 1.0e-10
    print(
        "Passed low-rank identities, spectral bound, row normalization, tangent and regression checks."
    )


if __name__ == "__main__":
    check()
