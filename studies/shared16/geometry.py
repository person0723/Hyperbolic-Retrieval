"""One common, totally geodesic subspace. All vectors have space-last coordinates."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np


def norm(X):
    return np.linalg.norm(X, axis=1, keepdims=True)


def time(X):
    return np.sqrt(1 + norm(X) ** 2)


def unit(X):
    Y = np.zeros_like(X)
    h = norm(X)
    np.divide(X, h, out=Y, where=h > 0)
    Y[h[:, 0] == 0, 0] = 1.0
    return Y


def center(X):
    m = X.mean(axis=0, keepdims=True)
    a = time(X).mean()
    return m / np.sqrt(a * a - np.sum(m * m))


def boost(X, b):
    # Lorentz isometry sending (sqrt(1+|b|^2),b) to the origin.
    return X + (X @ b.T / (1 + time(b)) - time(X)) * b


def directions(X):
    return unit(X[norm(X)[:, 0] > 0])


def polar(M):
    left, _, right = np.linalg.svd(M, full_matrices=False)
    return left @ right


def objective(U, B):
    return float(norm(U @ B).mean())


def initialize(U, seed, k=16):
    return polar(U.T @ np.random.default_rng(seed).standard_normal((len(U), k)))


def improve(U, P, steps=32):
    for _ in range(steps):
        P = polar(U.T @ unit(U @ P))
    return P


def bounds(U, P):
    f = objective(U, P)
    h = np.maximum(norm(U @ P), 1e-12)
    C = (U.T @ (U / h)) / len(U)
    ub = min(1.0, float(0.5 * (h.mean() + np.linalg.eigvalsh(C)[-P.shape[1] :].sum())))
    assert ub >= f - 1e-10
    return f, ub


def encode(X, B, role):
    # Each result is a genuine point in H^k, time computed explicitly.
    Y = X @ B
    if role == "sphere":
        return time(X), norm(X) * unit(Y)
    if role == "foot":
        c = np.sqrt(np.maximum(1.0, 1 + (norm(X) ** 2 - norm(Y) ** 2)))
        return time(X) / c, Y / c
    raise ValueError(role)


def index(X, seed=0, k=16, steps=32):
    b = center(X)
    A = boost(X, b)
    U = directions(A)
    if not 0 < k <= A.shape[1] or len(U) == 0:
        raise ValueError("Need a nontrivial cloud and 1 <= k <= d")
    P = improve(U, initialize(U, seed, k), steps)
    return b, P, encode(A, P, "sphere")


def query(Q, b, P):
    return encode(boost(Q, b), P, "foot")


def lorentz(q, x):
    return q[0] @ x[0].T - q[1] @ x[1].T
