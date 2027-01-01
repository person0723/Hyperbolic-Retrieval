import numpy as np
import networkx as nx
from src.geometry import polar, unit

# n,d,k,c,distribution
CASES = {
    'varied': (128, 32, 8, 1., 'uniform'),
    'fixed': (128, 32, 8, 1., 'fixed'),
    'small': (64, 16, 4, 1., 'uniform'),
    'wide': (256, 64, 16, 1., 'uniform'),
    'narrow': (128, 32, 4, 1., 'uniform'),
    'flat': (128, 32, 8, .25, 'uniform'),
    'curved': (128, 32, 8, 4., 'uniform'),
    'bimodal': (128, 32, 8, 1., 'bimodal'),
    'anisotropic': (128, 32, 8, 1., 'aniso'),
    'clusters': (128, 32, 8, 1., 'cluster'),
    'balanced': (128, 32, 8, 1., 'binary'),
    'unbalanced': (128, 32, 8, 1., 'lopsided'),
    'karate': (26, 10, 3, 1., 'karate'),
    'lesmis': (60, 16, 4, 1., 'lesmis'),
}


def graph_data(kind, d, rng):
    graph = (nx.karate_club_graph() if kind == 'karate'
             else nx.les_miserables_graph())
    dist = np.asarray(nx.floyd_warshall_numpy(graph, weight=None))
    # Embed the entire source graph before withholding vectors for compression.
    val, vec = np.linalg.eigh(np.cosh(.55 * dist))
    t = np.sqrt(val[-1])*np.abs(vec[:, -1])
    z = vec[:, :d]*np.sqrt(np.maximum(-val[:d], 0))
    # Raw graph distances may violate the Lorentz inertia constraint and
    # truncated directions can coincide for structurally equivalent vertices.
    # Refine the source in d dimensions against graph distances.
    from src.fit import loss_grad
    from src.geometry import lift
    from scipy.optimize import minimize
    t /= min(1., t.min())
    init = polar(np.arccosh(t), z)[:, 1:]
    init += .01*np.random.default_rng(100).normal(size=init.shape)
    i, j = np.triu_indices(len(graph), 1)
    def obj(flat):
        y = lift(flat.reshape(init.shape))
        f, g = loss_grad(y, (i, j, .55*dist[i, j], 0))
        return f, (g[:, 1:] + g[:, :1]*y[:, 1:]/y[:, :1]).ravel()
    sol = minimize(obj, init.ravel(), jac=True, method='L-BFGS-B',
                   options={'maxiter': 150, 'gtol': 1e-9})
    return lift(sol.x.reshape(init.shape))[rng.permutation(len(graph))]


def tree_data(kind, n, d, rng):
    # One tangent increment per edge. Sample nonroot vertices without replacement.
    v = np.zeros((n+1, d))
    r = np.zeros(n+1)
    for i in range(1, n+1):
        parent = (i-1)//2 if kind == 'binary' else (
            i-1 if i <= 14 else rng.integers(1, 15))
        v[i] = v[parent] + rng.normal(size=d)
        r[i] = r[parent] + rng.uniform(.85, 1.15)
    return polar(3.5*r[1:]/r.max(), v[1:])[rng.permutation(n)]


def sample(config, seed):
    n, d, k, c, kind = config
    rng = np.random.Generator(np.random.PCG64(seed))
    if kind in ('karate', 'lesmis'):
        points = graph_data(kind, d, rng)
    elif kind in ('binary', 'lopsided'):
        points = tree_data(kind, n+32, d, rng)
    else:
        u = unit(rng.standard_normal((n, d)))
        r = rng.uniform(.5, 3.5, n)
        A = rng.normal(0., 1/np.sqrt(k), size=(k, d))
        u = np.vstack((u, unit(rng.standard_normal((32, d)))))
        r = np.r_[r, rng.uniform(.5, 3.5, 32)]
        if kind == 'fixed':
            r[:] = r[:n].mean()
        elif kind == 'bimodal':
            r = rng.choice([.6, 3.2], len(r)) + rng.uniform(-.07, .07, len(r))
        elif kind == 'aniso':
            u *= np.geomspace(1, .03, d)
        elif kind == 'cluster':
            u += 2.5*unit(rng.normal(size=(6, d)))[rng.integers(6, size=len(r))]
        points = polar(np.sqrt(c)*r, u)
        return points[:n], points[n:], A.T
    return points[:n], points[n:], rng.normal(0., 1/np.sqrt(k), (k, d)).T
