"""Calibrate a query on line segments in the Klein ball against a frozen index."""
from dataclasses import dataclass
import numpy as np
from .geometry import norm


def klein(x):
    return x[:, 1:] / x[:, :1]


def hyperboloid(u):
    sq = np.einsum('ij,ij->i', u, u)
    if np.any(sq >= 1):
        raise ValueError("Klein coordinates must be interior")
    return np.column_stack((np.ones(len(u)), u)) / np.sqrt(1-sq)[:, None]


def scores(y, u):
    return y[:, 0] - u @ y[:, 1:].T


def neighbors(g, h):
    return np.argsort(g, axis=1, kind='stable')[:, :h]


def recall(target, pred):
    return (target[:, :, None] == pred[:, None, :]).any(2).mean(1)


def exposure(x, h, anchors=256):
    """Training-only, self excluded. Uniform sampling is via a shuffled input."""
    n = len(x)
    if not 0 < h < n:
        raise ValueError('Invalid cutoff')
    count = min(anchors, n)
    val = scores(x, klein(x[:count]))
    np.fill_diagonal(val, np.inf)
    hits = np.bincount(neighbors(val, h).ravel(), minlength=n)
    # One pseudo-hit per row. Each document contributes proportionally
    # to the smoothed count per unit squared spatial norm.
    return (hits+1) / np.maximum(norm(x[:, 1:])**2, 1e-15)


def regression(x, y, weights):
    """Centered Klein score least squares with a radius cap.

    Inputs x and y have identical time columns. weights multiply squares.
    """
    if not np.allclose(x[:, 0], y[:, 0], rtol=1e-11, atol=1e-12):
        raise ValueError('Requires preserved document times')
    if not np.all(weights > 0):
        raise ValueError('Weights must be positive')
    w = weights / weights.sum()
    v, z = x[:, 1:], y[:, 1:]
    v, z = v-w@v, z-w@z
    root = np.sqrt(w[:, None])
    B = np.linalg.lstsq(root*z, root*v, rcond=None)[0]

    def transform(q):
        u = klein(q)
        a = u @ B.T
        return a * np.minimum(1, norm(u)/np.maximum(norm(a), 1e-300))[:, None]
    return transform


@dataclass
class Optimum:
    alpha: float
    value: float
    events: int
    candidates: int
    isolated: bool


def _keep(t, early, h, first):
    """Retain h extremal (time,phase) pairs. Sort only the boundary subset."""
    if len(t) <= h:
        return t, early
    cutoff = np.partition(t, h-1 if first else -h)[h-1 if first else -h]
    chosen = np.flatnonzero(t < cutoff if first else t > cutoff)
    tied = np.flatnonzero(t == cutoff)
    need = h-len(chosen)
    priority = early[tied] if first else ~early[tied]
    eq = np.r_[tied[priority][:need], tied[~priority][:need]][:need]
    idx = np.r_[chosen, eq]
    return t[idx], early[idx]


def events(a, b, target):
    """Initial correct count and +/-1 changes on one query.

    Early transitions occur at a tie, late transitions immediately after.
    A lower document index wins a tie. Endpoints are included.
    """
    h = len(target)
    ids = np.arange(len(a))
    initial, changes = 0, []
    for i in target:
        f = a-a[i]
        g = b-b[i]
        left = (f < 0) | ((f == 0) & (ids < i))
        right = (g < 0) | ((g == 0) & (ids < i))
        permanent = np.count_nonzero(left & right)
        if permanent >= h:
            continue
        need = h-permanent
        ev = []
        for entering, mask in [(False, left & ~right), (True, right & ~left)]:
            j = np.flatnonzero(mask)
            t = f[j]/(f[j]-g[j])
            early = j < i if entering else j > i
            t, early = _keep(t, early, need, entering)
            if not entering:
                ahead = len(t)
            ev.extend((float(ti), int(not ei), 1 if entering else -1)
                      for ti, ei in zip(t, early))
        initial += int(ahead < need)
        ev.sort()
        p = 0
        while p < len(ev):
            time, phase, _ = ev[p]
            before = ahead < need
            while p < len(ev) and ev[p][:2] == (time, phase):
                ahead += ev[p][2]
                p += 1
            delta = int(ahead < need) - int(before)
            if delta:
                changes.append((time, phase, delta))
    return initial, changes


def fit_segment(a, b, target, arc=None, *, budget=None):
    """Maximize mean top-h overlap using both tie points and open cells.

    Matrices a and b contain two endpoint score rows for each calibration
    query. Targets are original top-h document indices. Assumes finite scores.
    """
    if budget is not None and arc is not None:
        raise ValueError("Choose only one parameterization")
    if a.shape != b.shape or len(a) != len(target) or not target.size:
        raise ValueError('Empty or inconsistent arrays')
    initial, stream = 0, []
    for idx, (x, y, good) in enumerate(zip(a, b, target)):
        hits, updates = events(x, y, good)
        if arc is not None and updates:
            times = clock([entry[0] for entry in updates], *(z[idx] for z in arc))
            updates = [(float(t),phase,delta) for t,(_,phase,delta) in zip(times,updates)]
        if budget is not None and updates:
            times = budget_clock([entry[0] for entry in updates], *(z[idx] for z in budget))
            updates = [(float(t),phase,delta) for t,(_,phase,delta) in zip(times,updates)]
        initial += hits
        stream.extend(updates)
    stream.sort()
    # Prefer widest open interval. Ties in width prefer smaller alpha.
    best = (initial, 0., 0.)
    prev, cur, p, candidates = 0., initial, 0, 1
    while p < len(stream):
        time = stream[p][0]
        if prev < time:
            best = max(best, (cur, time-prev, -(prev+time)/2))
            candidates += 1
        for phase in [0, 1]:
            while p < len(stream) and stream[p][:2] == (time, phase):
                cur += stream[p][2]
                p += 1
            if phase == 0:
                best = max(best, (cur, 0., -time))
                candidates += 1
        prev = time
    if prev < 1:
        best = max(best, (cur, 1-prev, -(1+prev)/2))
        candidates += 1
    return Optimum(-best[2], best[0]/target.size, len(stream), candidates, best[1] == 0)


def blend(u, v, alpha):
    return (1-alpha)*u + alpha*v


def geodesic_data(u, v):
    """Time coordinates and dimensionless distance for a pair of Klein rows."""
    y, z = hyperboloid(u), hyperboloid(v)
    t, s = y[:, 0], z[:, 0]
    # The angular half-chord identity avoids subtracting two large coshes.
    ry, rz = np.arccosh(t), np.arccosh(s)
    ay, az = norm(u), norm(v)
    chord = norm(u/np.maximum(ay[:,None],1e-200)-v/np.maximum(az[:,None],1e-200))
    half = np.hypot(np.sinh((ry-rz)*.5), .5*np.sqrt(t*ay*s*az)*chord)
    return t, s, 2*np.arcsinh(half)


def clock(alpha, t, s, d):
    """Fraction of arc length at an affine Klein event, by light-cone ratios."""
    frac = np.asarray(alpha, dtype=float)
    if d < 1e-9:
        return frac
    a = (1-frac)/t
    b = frac/s
    with np.errstate(divide='ignore'):
        loga, logb = np.log(a), np.log(b)
    return np.clip((np.logaddexp(loga,logb+d)-np.logaddexp(loga,logb-d))/(2*d),0,1)


def geodesic(u, v, fraction):
    t, s, d = geodesic_data(u, v)
    f = np.broadcast_to(np.asarray(fraction),d.shape)
    den = np.maximum(d,1e-200)
    a = t*np.sinh((1-f)*d)/den
    b = s*np.sinh(f*d)/den
    alpha = np.divide(b,a+b,out=f.copy().astype(float),where=d>1e-9)
    return blend(u,v,alpha[:,None])


def budget_clock(alpha, t, s, d):
    """Event position in theta = 1-exp(-2L) for displacement budget L."""
    alpha = np.asarray(alpha, dtype=float)
    scale = (s/t)*np.exp(-d)
    return alpha / (alpha + (1-alpha)*scale)


def budget_alpha(theta, t, s, d):
    scale = (s/t)*np.exp(-d)
    return theta*scale / (1-theta+theta*scale)


def budget_path(u, v, theta):
    a = budget_alpha(theta,*geodesic_data(u,v))
    return blend(u,v,a[:,None])
