"""Weighted Lorentz strain, matrix-free training and exact query insertion."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from .geometry import lift, norm, polar, spectral_map, unit


def signed(a):
    b = a.copy()
    b[:, 1:] *= -1
    return b


def strain_grad(xw, yw):
    """Squared Frobenius residual and derivative w.r.t. Yw. No pair storage."""
    a, b = signed(xw), signed(yw)
    cross = a.T @ yw
    target, out = a.T @ xw, b.T @ yw
    f = (np.sum(target*target.T) + np.sum(out*out.T) -
         2*np.sum(cross*signed(xw.T @ yw)))
    return f, 4*(yw @ (b.T @ b) - xw @ (a.T @ b))


def strain_fit(x, k, steps=80):
    w = 1/x[:, :1]
    xw = w*x
    init = spectral_map(x, k, 'balanced')(x)
    def obj(flat):
        z = flat.reshape(-1, k)
        t = np.hypot(w[:, 0], norm(z))[:, None]
        f, g = strain_grad(xw, np.column_stack((t, z)))
        return f/len(x)**2, ((g[:, 1:] + g[:, :1]*z/t)/len(x)**2).ravel()
    start = (w*init[:, 1:]).ravel()
    f0 = obj(start)[0]
    sol = minimize(obj, start, jac=True, method='L-BFGS-B',
                   options={'maxiter': steps, 'gtol': 1e-10, 'ftol': 1e-13})
    y = lift(sol.x.reshape(-1, k)/w)
    return y, dict(start=f0, final=sol.fun, iterations=sol.nit,
                   status=sol.status, gradient=np.linalg.norm(sol.jac))


def insertion(x, y, fixed=False, w=None):
    """Map new points via weighted squared cross-Gram error against frozen rows.

    Assumes full column rank of the design. The hard case is completed in
    the first null direction. Uses 64 bisections in double precision.
    """
    w = 1/x[:, 0] if w is None else w
    if fixed:
        design = y[:, 1:]*w[:, None]
        source = np.column_stack((y[:, 0]-x[:, 0], x[:, 1:]))*w[:, None]
        J = -np.eye(design.shape[1])
    else:
        design = signed(y)*w[:, None]
        source = signed(x)*w[:, None]
        J = np.diag(np.r_[1., -np.ones(y.shape[1]-1)])
    vals, u = eigh(J, design.T @ design)
    if not fixed and u[0, -1] < 0:
        u[:, -1] *= -1
    pre = source.T @ (design @ u)
    right = -1/vals[0]
    left = -1/vals[-1] if not fixed else None
    null = np.isclose(vals, vals[0], rtol=1e-13, atol=0)

    def solve(q):
        b = q @ pre
        r = norm(q[:, 1:]) if fixed else np.ones(len(q))
        rhs = -r*r if fixed else r*r
        hi = np.full(len(q), right)
        if fixed:
            lo = -(1+norm(b)*np.sqrt(-vals[0])/np.maximum(r, 1e-100))/(-vals[-1])
        else:
            lo = np.full(len(q), left)
        for _ in range(64):
            mid = (lo+hi)/2
            z = b/np.maximum(1+mid[:, None]*vals, 1e-300)
            with np.errstate(over='ignore', invalid='ignore'):
                high = (z*z) @ vals > rhs
            lo, hi = np.where(high, mid, lo), np.where(high, hi, mid)
        z = b/np.maximum(1+lo[:, None]*vals, 1e-300)
        boundary = (right-lo < 1e-11*right)
        if np.any(boundary):
            # Restore constraint in the nearly singular eigenspace.
            sub = z[boundary].copy()
            direction = unit(b[boundary][:, null])
            sub[:, null] = 0
            gap = (rhs[boundary] - (sub**2) @ vals)/vals[0]
            sub[:, null] = direction*np.sqrt(np.maximum(0, gap))[:, None]
            z[boundary] = sub
        out = z @ u.T
        if fixed:
            return polar(np.arcsinh(r), out)
        return lift(out[:, 1:])
    return solve
