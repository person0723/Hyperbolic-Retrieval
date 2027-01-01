"""Unit-curvature Lorentz geometry. Only spatial coordinates persist in the index."""

import numpy as np


def norm(x):
    return np.sqrt(np.einsum("...i,...i->...", x, x))[..., None]


def direction(x):
    r = norm(x)
    return x / np.where(r == 0, 1, r)


def exp0(v):
    return np.sinh(norm(v)) * direction(v)


def log0(x):
    return np.arcsinh(norm(x)) * direction(x)


def time_coord(x):
    return np.sqrt(1 + np.einsum("...i,...i->...", x, x))


def pool(v, offsets, weights=None, power=-1, strength=0.0):
    """Segmented weighted centroid with optional concentration-scaled radial penalty.

    v is a stack of tangent tokens. power=0 or 1 gives the two conventions
    of HypRAG. power=-1 adds no time weight. offsets include the final end.
    Accumulate in float64.
    """
    if strength < 0 or np.any(np.diff(offsets) <= 0):
        raise ValueError("Need nonnegative regularization and nonempty segments")

    def sums(z):
        return np.add.reduceat(z, offsets[:-1], axis=0)

    r = norm(v)
    t = np.cosh(r)
    w = t ** (1 + power)
    if weights is not None:
        w = w * weights.reshape(-1, 1)
    A = sums(w * t)
    c = w * np.sinh(r) / np.where(r == 0, 1, r)
    B = np.stack([c[i:j, 0] @ v[i:j] for i, j in zip(offsets[:-1], offsets[1:])])
    b = norm(B)
    target = sums(w * r) / sums(w)
    lam = strength * b
    ratio = (b + lam * np.sinh(target)) / (A + lam * np.cosh(target))
    return direction(B) * np.sinh(np.arctanh(ratio))


def distances(q, d, metric):
    """Squared L2 / negative dot / squared geodesic (sum for products)."""
    if metric == "dot":
        return -(q @ d.T)
    if metric == "l2":
        return (
            np.einsum("ij,ij->i", q, q)[:, None]
            + np.einsum("ij,ij->i", d, d)[None, :]
            - 2 * (q @ d.T)
        ).clip(0)
    if metric not in ("H", "HH"):
        raise ValueError(metric)
    parts = len(metric)
    out = 0.0
    for a, b in zip(np.hsplit(q, parts), np.hsplit(d, parts)):
        c = time_coord(a)[:, None] * time_coord(b)[None, :] - a @ b.T
        out = out + np.arccosh(np.maximum(c, 1)) ** 2
    return out


def project(seed):
    Q, R = np.linalg.qr(np.random.default_rng(seed).normal(size=(384, 384)))
    return Q * np.sign(np.diag(R))


def idf(ids, ofs, n):
    df = np.zeros(30522)
    for a, b in zip(ofs[:n], ofs[1 : n + 1]):
        df[np.unique(ids[a:b])] += 1
    return 1 + np.log((1 + n) / (1 + df))


def methods(v, ofs, w):
    """Fixed comparison grid, returned as name -> (metric, matrix)."""
    mean = np.add.reduceat(v, ofs[:-1], axis=0) / np.diff(ofs)[:, None]
    weighted = (
        np.add.reduceat(v * w[:, None], ofs[:-1], axis=0)
        / np.add.reduceat(w, ofs[:-1])[:, None]
    )
    out = {
        "L2": ("l2", mean),
        "Cos": ("dot", direction(mean)),
        "Hmean": ("H", exp0(mean)),
        "Ein": ("H", pool(v, ofs, power=0)),
        "OEM": ("H", pool(v, ofs, power=1)),
        "Centroid": ("H", pool(v, ofs)),
        "Anchor": ("H", pool(v, ofs, strength=8)),
        "IDFcos": ("dot", direction(weighted)),
        "IDFanchor": ("H", pool(v, ofs, w, strength=8)),
    }
    a, b = np.hsplit(v * np.sqrt(2), 2)
    u = pool(a, ofs, strength=8)
    z = pool(b, ofs, strength=8)
    y = pool(b, ofs, w, strength=8)
    tangent = np.hstack((log0(u), log0(y)))
    both = np.hstack((u, y))
    out.update(
        {
            "Twin": ("HH", np.hstack((u, z))),
            "Routed": ("HH", both),
            "FlatMatch": ("l2", tangent),
            "SingleMatch": ("H", exp0(tangent)),
            "AngleMatch": ("dot", direction(tangent)),
            "Shell": ("HH", np.hstack((direction(u), direction(y))) * np.sinh(1.0)),
            "Routed0": ("HH", np.hstack((pool(a, ofs), pool(b, ofs, w)))),
        }
    )
    return out
