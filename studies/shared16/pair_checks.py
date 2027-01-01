from gram import (
    np,
    weights,
    certificate,
    loss_gradient,
    refine,
    directions,
    initialize,
    improve,
    unit,
    norm,
    time,
)


def verify():
    rng = np.random.default_rng(46)
    for k in [3, 9, 16]:
        X = rng.normal(size=(110, 36)) * rng.uniform(0.02, 1.0, (110, 1))
        U = directions(X)
        P = improve(U, initialize(U, 0, k))
        for kind in ("angle", "klein", "cosh"):
            w = weights(X, kind)
            const, lb = certificate(U, w, k)
            f, G = loss_gradient(P, U, w)
            v = rng.normal(size=P.shape)
            eps = 1e-6
            diff = (
                loss_gradient(P + eps * v, U, w)[0]
                - loss_gradient(P - eps * v, U, w)[0]
            ) / (2 * eps)
            assert abs(diff - (G * v).sum()) < 1e-7
            B, _ = refine(U, P, w)
            value = const + loss_gradient(B, U, w)[0]
            Y = unit(U @ B)
            explicit = ((w @ w.T) * (U @ U.T - Y @ Y.T) ** 2).sum()
            assert (
                abs(value - explicit) < 1e-12
                and lb - 1.0e-12 <= value <= const + f + 1e-12
            )
            g = time(X) @ time(X).T - X @ X.T
            Z = Y * norm(X)
            h = time(X) @ time(X).T - Z @ Z.T
            if kind == "cosh":
                assert abs(((g - h) ** 2).sum() / np.sum(X**2) ** 2 - value) < 1e-12
    print(
        "Checked weighted Gram identity, lower bound, distance scores, gradient and descent."
    )


if __name__ == "__main__":
    verify()
