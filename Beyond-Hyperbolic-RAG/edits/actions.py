"""Swap and overwrite actions on the sum of two fitted contrast spaces."""

import numpy as np
from scipy.linalg import helmert
from scipy.optimize import minimize_scalar


def unit(x):
    return x / np.maximum(1e-14, np.linalg.norm(x, axis=-1, keepdims=True))


def polar(x):
    u, s, v = np.linalg.svd(x, full_matrices=False)
    if s[-1] < 1e-10:
        raise ValueError("Non-identifiable design")
    return u @ v


def split(n):
    rng = np.random.default_rng(813)
    return (rng.permutation(n)[:, None] + rng.permutation(n)[None, :]) % 4


def loadings(a, b):
    return np.column_stack([a, b])


class Chart:
    def __init__(self, grid, train):
        n, m = grid.shape[:2]
        self.h = [helmert(n).T, helmert(m).T]
        i, j = np.nonzero(train)
        h, k = self.h
        design = np.column_stack([np.ones(len(i)), h[i], k[j]])
        coef, _, rank, _ = np.linalg.lstsq(design, grid[i, j], rcond=1e-12)
        if rank != n + m - 1:
            raise ValueError("Disconnected observed pairs")
        self.mu = coef[0]
        self.b = [coef[1:n].T, coef[n:].T]
        self.B = coef[1:].T
        self.parts = [h @ self.b[0].T, k @ self.b[1].T]
        self.dual = np.linalg.pinv(self.B)
        self.d = [self.dual[: n - 1], self.dual[n - 1 :]]
        self.separate = [np.linalg.pinv(t) for t in self.b]
        orth = polar(self.B)
        self.polar = [orth[:, : n - 1], orth[:, n - 1 :]]
        a, b = map(polar, self.b)
        self.rho = np.linalg.svd(a.T @ b, compute_uv=False)[0]
        self.span = loadings(a, b)

        def cost(t):
            return (
                np.log(np.linalg.cond(loadings(self.b[0], np.exp(t) * self.b[1]))) * 2
            )

        opt = minimize_scalar(
            cost, bounds=(-8, 8), method="bounded", options={"xatol": 1e-9}
        )
        self.ratio = np.exp(opt.x)
        self.price = np.exp(opt.fun)

    def transform(self, x, side, old, new, kind):
        h = self.h[side]
        w = self.parts[side]
        z = x - self.mu
        d = w[new] - w[old]
        if kind == "translation":
            return x + d
        if kind == "reflection":
            v = unit(d)
            center = (w[new] + w[old]) / 2
            return x - 2 * ((z - center) * v).sum(1, keepdims=True) * v
        label = h[new] - h[old]
        if kind == "polar":
            u = label @ self.polar[side].T
            return x - (z * u).sum(1, keepdims=True) * u
        if kind in ("swap", "separate_swap"):
            dual = (self.d if kind == "swap" else self.separate)[side]
            return x - ((z @ dual.T) * label).sum(1, keepdims=True) * d
        if kind in ("write", "separate_write"):
            dual = (self.d if kind == "write" else self.separate)[side]
            return x + w[new] - (z @ dual.T) @ self.b[side].T
        raise ValueError(kind)

    def endpoints(self, x, i, j, k, l, kind):
        a = lambda z: self.transform(z, 0, i, k, kind)
        b = lambda z: self.transform(z, 1, j, l, kind)
        return b(a(x)), a(b(x))

    def metric(self, name):
        """G as identity off the span and a small eigensystem on the span.
        For the group metric, center the extreme eigenvalues geometrically.
        """
        if name == "span":
            B = self.span
        elif name == "group":
            B = loadings(self.b[0], self.b[1] * self.ratio)
        else:
            raise ValueError(name)
        u, s, _ = np.linalg.svd(B, full_matrices=False)
        val = 1 / s**2
        if name == "group":
            val = val / np.sqrt(val[0] * val[-1])
        return u, val


def embed(x, frame, eigenvalues, t=1):
    return x + ((x @ frame) * (eigenvalues ** (t / 2) - 1)) @ frame.T
