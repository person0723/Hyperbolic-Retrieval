"""Algebraic and numerical tests independent of RAGBench."""

from geometry import (
    np,
    index,
    query,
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


def tests():
    rng = np.random.default_rng(38)
    for k in (2, 5, 16):
        X = rng.normal(size=(103, 34)) * 0.4
        Q = rng.normal(size=(44, 34)) * 0.5
        b, P, D = index(X, k=k)
        G = query(Q, b, P)
        V = boost(X, b)
        Z = boost(Q, b)
        assert np.allclose(V.mean(0), 0, atol=1e-10)
        assert np.allclose(boost(V, -b), X)
        assert np.allclose(P.T @ P, np.eye(k))
        assert np.allclose(
            lorentz((time(Q), Q), (time(X), X)), lorentz((time(Z), Z), (time(V), V))
        )
        for a, v in (D, G):
            assert np.allclose(a * a - norm(v) ** 2, 1)
        c = np.sqrt(1 + norm(Z - (Z @ P) @ P.T) ** 2)
        residual = V - D[1] @ P.T
        actual = c * lorentz(G, D) - lorentz((time(Z), Z), (time(V), V))
        assert np.allclose(actual, Z @ residual.T)
        assert np.allclose((norm(residual) / norm(V)) ** 2, 2 * (1 - norm(unit(V) @ P)))
        # Equality of the scaled low-dimensional and ambient scores.
        assert np.allclose(c * lorentz(G, D), lorentz((time(Z), Z), (D[0], D[1] @ P.T)))
        # Test equivariance by changing the original origin via an unrelated boost.
        move = rng.normal(size=(1, 34)) * 0.2
        X2 = boost(X, move)
        Q2 = boost(Q, move)
        b2, P2, D2 = index(X2, k=k)
        assert np.allclose(
            lorentz(query(Q2, b2, P2), D2), lorentz(G, D), atol=1e-8, rtol=1e-8
        )
        U = directions(V)
        R = initialize(U, 0, k)
        for _ in range(32):
            nxt = improve(U, R, 1)
            assert objective(U, nxt) >= objective(U, R) - 1e-12
            R = nxt
        assert np.allclose(R, P)
        f, ub = bounds(U, P)
        assert np.isclose(f, 1 - 0.5 * np.mean((norm(residual) / norm(V)) ** 2))
        for _ in range(20):
            alt = np.linalg.qr(rng.normal(size=P.shape))[0]
            assert objective(U, alt) <= ub + 1e-10
            other = rng.normal(size=G[1].shape)
            assert np.all(
                (time(Z) * G[0] - ((Z @ P) * G[1]).sum(1, keepdims=True))
                <= time(Z) * time(other)
                - ((Z @ P) * other).sum(1, keepdims=True)
                + 1e-10
            )
        full = lorentz((time(Z), Z), (time(V), V))
        idx = np.argsort(full, axis=1)
        low = lorentz(G, D).argsort(axis=1)
        misses = 10 - (idx[:, :10, None] == low[:, None, :10]).any(2).sum(1)
        gap = np.take_along_axis(full, idx[:, 9:11], 1)
        assert np.all(
            misses * (gap[:, 1] - gap[:, 0]) ** 2 <= 2 * (actual**2).sum(1) + 1e-10
        )
    # Test the zero projected vector convention.
    t, y = encode(np.eye(3), np.eye(3)[:, :2], "sphere")
    assert np.allclose(t * t - norm(y) ** 2, 1)
    print(
        "Passed Lorentz constraints, centering, equivariance, monotonicity, bounds, nearest-point and top-k checks."
    )


if __name__ == "__main__":
    tests()
