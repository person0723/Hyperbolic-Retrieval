"""Factorized stress with optional top-h comparisons and shared maps."""
import numpy as np
from scipy.optimize import minimize
from .geometry import (angular_map, lift, norm, polar, spectral_map, unit)


def pairs(x, pool, seed):
    n = len(x)
    p = min(pool, n-1)
    i = np.repeat(np.arange(n), p)
    if p == n-1:
        j = np.tile(np.arange(p), n)
    else:
        j = np.random.default_rng(seed).integers(n-1, size=len(i))
    j += (j >= i)
    g = x[i, 0]*x[j, 0] - np.einsum('ij,ij->i', x[i, 1:], x[j, 1:])
    d = np.arccosh(np.maximum(g, 1.))
    if np.min(d) <= 1e-7:
        raise ValueError('Merge duplicates and check numerical precision.')
    return i, j, d, p


def loss_grad(y, data, order=0.):
    i, j, d, p = data
    t, z = y[:, 0], y[:, 1:]
    dense = p == len(y)-1
    if dense:
        g = (np.outer(t, t)-z @ z.T)[i, j]
    else:
        g = t[i]*t[j] - np.einsum('ij,ij->i', z[i], z[j])
    # Tiny interior shift avoids singular derivatives at coincidences.
    e = np.arccosh(np.maximum(1., g) + 1e-12)
    v = np.mean((e/d-1)**2)
    de = (2/len(d)) * (e/d-1)/d
    if order:
        D, E = d.reshape(-1, p), e.reshape(-1, p)
        a = np.argsort(D, axis=1)
        for h in (5, 10):
            b = np.take_along_axis(D, a[:, h-1:h+1], axis=1).mean(1, keepdims=True)
            sign = np.where(D <= b, 1., -1.)
            wt = order / (len(y)*h)
            r = np.maximum(sign*(E/b-1)+.035, 0.)
            v += wt * np.sum(r*r)
            de += (2*wt*r*sign/b).ravel()
    dg = de / np.sinh(e)
    if dense:
        L = np.zeros((len(y), len(y)))
        L[i, j] = dg
        grad = (L + L.T) @ y
        grad[:, 1:] *= -1
        return v, grad
    grad = np.empty_like(y)
    for l in range(y.shape[1]):
        grad[:, l] = (np.bincount(i, dg*y[j, l], len(y)) +
                      np.bincount(j, dg*y[i, l], len(y)))
    grad[:, 1:] *= -1
    return v, grad


def fit(x, k, mode='free', order=0., pool=256, steps=80, seed=42,
        penalty=.15, initial=None):
    """Return training output, optional inductive transform and solver status."""
    data = pairs(x, pool, seed)
    if order and data[-1] < 11:
        raise ValueError("Ordinal term requires at least eleven candidates")
    r = np.arcsinh(norm(x[:, 1:]))
    u = unit(x[:, 1:])
    p = angular_map(x, k, 'klein')
    if mode == 'free':
        init = spectral_map(x, k, 'balanced')(x) if initial is None else initial
        # Scale columns per row to give angular movements comparable cost.
        scale = init[:, :1]
        start = init[:, 1:] / scale
    elif mode == 'shared':
        start = p
    else:
        start = unit(u @ p)
        if mode == 'soft':
            start = np.column_stack((start, np.zeros(len(x))))
        elif mode != 'fixed':
            raise ValueError(mode)

    def objective(flat, output=False):
        a = flat.reshape(start.shape)
        if mode == 'free':
            y = lift(a*scale)
        else:
            z = u @ a if mode == 'shared' else a[:, :k]
            theta = unit(z)
            rho = r*np.exp(a[:, -1]) if mode == 'soft' else r
            y = polar(rho, theta)
        if output:
            return y
        f, g = loss_grad(y, data, order)
        if mode == 'free':
            grad = scale * (g[:, 1:] + g[:, :1]*y[:, 1:]/y[:, :1])
        else:
            gt = g[:, 1:] * np.sinh(rho)[:, None]
            grad = (gt - (gt*theta).sum(1, keepdims=True)*theta) / np.maximum(
                norm(z)[:, None], 1e-15)
            if mode == 'shared':
                grad = u.T @ grad
            if mode == 'soft':
                dr = g[:, 0]*np.sinh(rho) + (g[:, 1:]*theta).sum(1)*np.cosh(rho)
                f += penalty * np.mean(a[:, -1]**2)
                grad = np.column_stack((grad, rho*dr + 2*penalty*a[:, -1]/len(x)))
        return f, grad.ravel()

    initial_loss = objective(start.ravel())[0]
    sol = minimize(objective, start.ravel(), jac=True, method='L-BFGS-B',
                   options={'maxiter': steps, 'gtol': 1e-9, 'ftol': 1e-12})
    y = objective(sol.x, True)
    transform = None
    if mode == 'shared':
        from .geometry import project
        matrix = sol.x.reshape(start.shape)
        transform = lambda q: project(q, matrix)
    return y, transform, dict(start=initial_loss, final=sol.fun, iterations=sol.nit,
                              status=sol.status, gradient=norm(sol.jac[None])[0])
