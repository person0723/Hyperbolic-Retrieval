"""Refine one shared 16-column matrix by squared pairwise geometry error."""

from geometry import (
    np,
    unit,
    norm,
    improve,
    initialize,
    directions,
    center,
    boost,
    time,
    encode,
)
from scipy.optimize import minimize


def loss_gradient(B, U, w):
    # skip constant ||U.T diag(w) U||_F^2
    W = U @ B
    h = norm(W)
    if np.min(h) < 1e-14:
        raise ValueError("a projected direction is singular")
    V = W / h
    M = V.T @ (w * V)
    C = U.T @ (w * V)
    f = (M * M).sum() - 2 * (C * C).sum()
    J = 4 * w * (V @ M - U @ C)
    G = U.T @ ((J - V * (V * J).sum(1, keepdims=True)) / h)
    return f, G


def refine(U, B, w, steps=24):
    def fun(x):
        f, g = loss_gradient(x.reshape(B.shape), U, w)
        return f, g.ravel()

    f0, _ = fun(B.ravel())
    sol = minimize(
        fun,
        B.ravel(),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=steps, gtol=1.0e-9, ftol=1.0e-12),
    )
    assert sol.fun <= f0 + 1e-12
    return sol.x.reshape(B.shape), sol.nit


def certificate(U, w, k):
    # Lower bound uses PSD, rank and trace only. Not needed by the optimizer.
    eig = np.linalg.eigvalsh(U.T @ (w * U))[::-1].clip(0)
    tail = eig[k:]
    return eig @ eig, tail @ tail + tail.sum() ** 2 / k


def weights(A, kind):
    r = norm(A)
    w = {"angle": np.ones_like(r), "cosh": r**2, "klein": (r / time(A)) ** 2}[kind]
    return w / w.sum()


def gram_index(X, kind="angle", seed=0, k=16, steps=24):
    b = center(X)
    A = boost(X, b)
    X0 = A[norm(A).ravel() > 0]
    U = directions(X0)
    P = improve(U, initialize(U, seed, k))
    B, _ = refine(U, P, weights(X0, kind), steps)
    return b, B, encode(A, B, "sphere")
