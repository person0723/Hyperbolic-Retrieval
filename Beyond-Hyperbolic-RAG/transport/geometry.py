"""Transport on graphs of response planes and collision-free triangle estimates."""

from itertools import combinations
import numpy as np


def polar(x):
    u, s, v = np.linalg.svd(x, full_matrices=False)
    if np.any(s[..., -1] < 1e-12):
        raise ValueError("rank deficient alignment")
    return u @ v


def triangles(m):
    return np.array(list(combinations(range(m), 3)))


def normal(x, u):
    return x - (x @ u) @ u.T


def frames(u, a, scale):
    return polar(u + scale * a)


def loops(f, tri):
    """Return signed SO(2) angles, orientation signs and worst edge singular value."""
    i, j, k = tri.T
    # Edge a -> b maps coordinates at a to coordinates at b.
    overlaps = np.stack(
        [f[b].transpose(0, 2, 1) @ f[a] for a, b in [(i, j), (j, k), (k, i)]]
    )
    r, s, v = np.linalg.svd(overlaps)
    p, q, z = r @ v
    h = z @ q @ p
    return (
        np.arctan2(h[:, 0, 1], h[:, 0, 0]),
        np.sign(np.linalg.det(h)),
        s[:, :, 1].min(0),
    )


def curvature(a, tri):
    """The (0,1) entry of the infinitesimal holonomy in the common frame."""
    i, j, k = tri.T
    b, c = a[..., j, :, :] - a[..., i, :, :], a[..., k, :, :] - a[..., i, :, :]
    return ((c[..., 0] * b[..., 1]).sum(-1) - (c[..., 1] * b[..., 0]).sum(-1)) / 2


def exact(x, weights, tri):
    """Return K, square, incident-edge correction, edge correction, distinct square, diagonal sum.
    x is the n by p matrix of normal responses. weights has shape m by n by 2.
    The last output estimates the distinct-index component at mean responses
    under independent rows and fixed design. It omits repeated mean terms. Vectorize repeated contractions.
    """
    m, n, r = weights.shape
    if r != 2:
        raise ValueError("rank two only")
    w = weights.transpose(1, 0, 2).reshape(n, -1)
    g = x @ x.T
    y = g @ w
    # T[i,p,q] = w[i,p] w[i,q]. Contract over all pairs before enumerating cycles.
    t = (w[:, :, None] * w[:, None, :]).reshape(n, -1)
    h = t.T @ ((g * g) @ t)
    h = h.reshape((2 * m,) * 4)
    output = []
    eye = np.eye(m)
    for i, j, k in tri:
        v, b = np.kron(np.stack((eye[k] - eye[i], eye[j] - eye[i])), np.eye(2)).reshape(
            2, 2, -1
        )
        a = np.stack((v[0], b[1], v[1], b[0])).T
        z = a[:, [1, 0, 3, 2]] * np.array([0.5, 0.5, -0.5, -0.5])
        # L = a z^T, a row can contribute to both contrasts.
        d = np.sum((w @ a) * (y @ z), axis=1)
        val = d.sum() / 2
        aa = (a[:, None, :, None] * a[None, :, None, :]).reshape(-1, 16)
        zz = (z[:, None, :, None] * z[None, :, None, :]).reshape(-1, 16)
        edge = np.sum(aa * (h.reshape((2 * m) ** 2, -1) @ zz)) / 2
        loop = np.sum((w @ a) * (w @ z), axis=1) * np.diag(g) / 2
        edge -= 2 * (loop @ loop)
        incident = (d - 2 * loop) @ (d - 2 * loop)
        output.append(
            [
                val,
                val * val,
                incident,
                edge,
                (val - loop.sum()) ** 2 - incident + edge,
                loop.sum(),
            ]
        )
    return np.array(output)


def contrasts(x, weights):
    return (weights.transpose(0, 2, 1) @ x).transpose(0, 2, 1)


def residualizer(h):
    u, s, _ = np.linalg.svd(h, full_matrices=False)
    return u[:, s > s[0] * 1e-10]


def remove(w, q):
    m, n, r = w.shape
    y = w.transpose(1, 0, 2).reshape(n, m * r)
    return (y - q @ (q.T @ y)).reshape(n, m, r).transpose(1, 0, 2)


def local(z, groups):
    """Centered, within-context response cross moments."""
    p = groups.T / groups.sum(0)[:, None]
    return p[:, :, None] * (z[None, :, :] - (p @ z)[:, None, :])
