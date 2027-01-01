"""Optional dense signed diagonal dual. Use only for small instances."""
import numpy as np
from scipy.optimize import minimize
from .geometry import gram, unit, lift


def dual_fit(x, k, steps=60):
    w = 1/x[:, 0]
    a = gram(x, x)*np.outer(w, w)
    d = np.diag(a)
    def objective(v, recover=False):
        m = a + np.diag(v)
        lam, u = np.linalg.eigh(m)
        t = abs(u[:, -1])*np.sqrt(max(lam[-1], 0))
        z = u[:, :k]*np.sqrt(np.maximum(-lam[:k], 0))
        h = np.outer(t, t)-z@z.T
        bound = np.sum((m-h)**2)-v@v
        if recover:
            # Time-preserving repair, and a second candidate preserving space.
            r = np.sqrt(np.maximum(t*t-d, 0))
            candidates = [lift(unit(z)*(r/w)[:, None]), lift(z/w[:, None])]
            def cost(y):
                return np.sum((a-gram(y, y)*np.outer(w, w))**2)
            y = min(candidates, key=cost)
            return y, bound, cost(y)
        return -bound, 2*(np.diag(h)-d)
    shift = np.minimum(np.linalg.eigvalsh(a)[k:], 0).sum()/(k+1)
    v = np.full(len(x), shift)
    sol = minimize(objective, v, method='L-BFGS-B', jac=True,
                   options={'maxiter': steps, 'ftol': 1e-13, 'gtol': 1e-10})
    return (*objective(sol.x, True), sol.nit)
