"""Closed-form spectral allocation inside a randomized range, without a gradient fit."""

import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from geometry import np, unit, norm, directions, boost, center, encode, polar


def root(A, p=0.5):
    l, P = np.linalg.eigh((A + A.T) * 0.5)
    if l[0] <= 1e-13 * l[-1]:
        raise ValueError("Singular compressed covariance")
    return (P * l**p) @ P.T


def sketch(U, seed, k=16, width=32, depth=2):
    """Range of [Y, C Y, C^2 Y], with optional ablations."""
    n, d = U.shape
    if depth not in (0, 1, 2) or not 0 < k <= min(width, d, n):
        raise ValueError("sketch sizes")
    Z = U.T @ np.random.default_rng(seed).standard_normal((n, min(n, d, width)))
    blocks = [Z]
    for _ in range(depth):
        blocks.append(U.T @ (U @ blocks[-1]) / n)
    Q = np.linalg.qr(np.column_stack(blocks), mode="reduced")[0]
    Z = U @ Q
    _, V = np.linalg.eigh(Z.T @ Z / n)
    return Q @ V[:, -k:]


def exact(U, k=16):
    return np.linalg.eigh(U.T @ U)[1][:, -k:]


def allocate(U, B, normalized=False):
    """Compute one trace-constrained solution in the current feature span."""
    Z = U @ B
    if np.min(norm(Z)) < 1e-13:
        raise ValueError("Zero or tiny projected direction")
    if normalized:
        Z = unit(Z)
    n, k = Z.shape
    R = root(Z.T @ Z / n, -0.5)
    L = Z.T @ U / n
    T = R @ L
    S = T @ T.T
    mu = (1 - np.trace(S)) / k
    return B @ R @ root(S + mu * np.eye(k))


def parts(U, B, const):
    V = unit(U @ B)
    n, k = V.shape
    C = V.T @ V / n
    J = V.T @ U / n
    T = root(C, -0.5) @ J
    S = T @ T.T
    mu = (1 - np.trace(S)) / k
    floor = const - (S * S).sum() + k * mu**2
    excess = ((C - S - mu * np.eye(k)) ** 2).sum()
    loss = const + (C * C).sum() - 2 * (J * J).sum()
    assert abs(floor + excess - loss) < 1e-10
    return loss, floor, excess


def response(U, B, details=False):
    """One constrained, one-sided least-squares problem and one thin regression."""
    n, k = len(U), B.shape[1]
    Z = U @ B
    h = norm(Z)
    V = Z / h
    C = V.T @ V / n
    J = U.T @ V / n
    A = np.linalg.solve(C, J.T).T
    T = U @ A
    D = np.linalg.solve(C, V.T).T
    R = T + D * ((1 - (V * T).sum(1, keepdims=True)) / (V * D).sum(1, keepdims=True))
    Q = np.linalg.qr(np.column_stack([B, U.T @ (R - V)]), mode="reduced")[0]
    W = (U @ Q) / h
    E = np.linalg.lstsq(W, R, rcond=1.0e-10)[0]
    if details:
        return Q @ E, (V, C, R, Q, W, E)
    return Q @ E


def build(U, seed=0, k=16, method="one"):
    if method == "exact":
        return allocate(U, exact(U, k))
    P = sketch(U, seed, k, width=2 * k, depth={"single": 0, "short": 1}.get(method, 2))
    if method == "plain":
        return P
    B = allocate(U, P)
    if method in ("single", "short", "one"):
        return B
    if method == "twice":
        return allocate(U, B, True)
    if method == "response":
        return allocate(U, response(U, B), True)
    raise ValueError(method)


def index(X, seed=0, k=16, method="one"):
    b = center(X)
    A = boost(X, b)
    U = directions(A)
    if len(U) < k:
        raise ValueError("Need k independent noncentral directions")
    B = build(U, seed, k, method)
    return b, B, encode(A, B, "sphere")
