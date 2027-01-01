"""Unit hyperboloid storage. Multiply physical distances by sqrt(c) before lifting."""
import numpy as np


def norm(x):
    return np.linalg.norm(x, axis=1)


def unit(x):
    a = norm(x)
    y = x / np.maximum(a[:, None], 1e-300)
    y[a == 0, 0] = 1.
    return y


def polar(r, u):
    return np.column_stack((np.cosh(r), np.sinh(r)[:, None] * unit(u)))


def lift(z):
    return np.column_stack((np.hypot(1, norm(z)), z))


def gram(x, y):
    return x[:, :1] @ y[:, :1].T - x[:, 1:] @ y[:, 1:].T


def distance(x, y):
    return np.arccosh(np.maximum(1., gram(x, y)))


def spectrum(x, k):
    """Signed eigenpairs of X J X' via reduced QR. Return a query map as well."""
    q, r = np.linalg.qr(x, mode='reduced')
    a, u = np.linalg.eigh(gram(r, r))
    idx = np.r_[-1, :k]
    lam, v = a[idx], q @ u[:, idx]
    if v[:, 0].sum() < 0:
        v[:, 0] *= -1
    scale = np.sqrt(np.maximum(lam * np.r_[1., -np.ones(k)], 0))
    good = scale > np.sqrt(a[-1] * 1e-14)
    p = x.T @ v
    p[1:] *= -1
    p[:, 1:] *= -1
    p[:, good] /= scale[good]
    p[:, ~good] = 0
    return p, np.maximum(-a[:-1], 0), a[-1]


def lower(tail, slots):
    return tail @ tail + tail.sum() ** 2 / slots


def certificate(x, k, fixed=False, w=None):
    """Lower bound for ||W (G-H) W||_F^2."""
    a = x if w is None else x * w[:, None]
    if fixed:
        s = np.linalg.svd(a[:, 1:], compute_uv=False)
        return lower(s[k:]**2, k)
    return lower(spectrum(a, k)[1][k:], k+1)


def relative_floor(x, k, fixed=False, w=None):
    """Lower bound for optimal maximum relative error, small-n diagnostic."""
    if w is None:
        w = np.ones(len(x))
    b = certificate(x, k, fixed, w)
    d = distance(x, x)
    np.fill_diagonal(d, 0)
    lo, hi = 0., 1.
    for _ in range(55):
        e = (lo + hi) / 2
        delta = (np.cosh((1+e)*d) - np.cosh(d)) * np.outer(w, w)
        if np.sum(delta**2) < b:
            lo = e
        else:
            hi = e
    return lo


def spectral_map(x, k, mode='hydra'):
    """Hydra B, hyperboloid normalization, or trace repair. Output a callable."""
    w = 1 / x[:, 0] if mode == 'balanced' else np.ones(len(x))
    p, b, a = spectrum(x * w[:, None], k)
    if mode in ('shift', 'balanced'):
        delta = b[k:].sum() / (k+1)
        p[:, 0] *= np.sqrt(1 - delta/a)
        p[:, 1:] *= np.sqrt(1 + delta/np.maximum(b[:k], a*1e-14))

    def transform(q):
        y = q @ p
        z = y[:, 1:]
        t = np.maximum(y[:, 0], 1)
        if mode == 'normalize':
            return lift(z / np.sqrt(np.maximum(t*t - norm(z)**2, 1))[:, None])
        return np.column_stack((t, np.sqrt(t*t - 1)[:, None]*unit(z)))
    return transform


def angular_map(x, k, weighting='unit'):
    """Uncentered principal components of direction, Klein or spatial factors."""
    z = x[:, 1:]
    a = {'unit': unit(z), 'klein': z / x[:, :1], 'spatial': z}[weighting]
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    p = vt[:k].T
    if weighting != 'unit':
        delta = np.sum(s[k:]**2) / k
        p *= np.sqrt(1 + delta / np.maximum(s[:k]**2, s[0]**2*1e-14 + 1e-300))
    return p


def project(q, p, tangent=False):
    z = unit(q[:, 1:]) @ p
    r = np.arcsinh(norm(q[:, 1:]))
    return polar(r * norm(z) if tangent else r, z)


def recall_cost(sorted_dist, h, m):
    """Infimal relative squared row error for losing at least m of h."""
    if m == 0:
        return 0.
    a, b = sorted_dist[h-m:h], sorted_dist[h:h+m]
    lo, hi = a[0], b[-1]
    for _ in range(48):
        t = (lo+hi)/2
        if (np.maximum(t-a, 0)/a**2).sum() > (np.maximum(b-t, 0)/b**2).sum():
            hi = t
        else:
            lo = t
    return np.sum(np.maximum(t/a-1, 0)**2 + np.maximum(1-t/b, 0)**2)
