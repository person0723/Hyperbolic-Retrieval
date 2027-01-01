"""Population Lorentz strain for independent radius and uniform direction."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.special import betainc, betaincinv, betaln, roots_jacobi
from .geometry import unit, norm, lift


def mean_projection(d, k):
    return np.exp(betaln((k+1)/2, (d-k)/2)-betaln(k/2, (d-k)/2))


def direction_law(d, k, count, mode='jacobi'):
    """Nodes and probabilities for R = norm of projected unit direction."""
    if not 1 <= k < d or count < 1:
        raise ValueError('Require 1 <= k < d and a positive count')
    a, b = k/2, (d-k)/2
    if mode == 'jacobi':
        x, weight = roots_jacobi(count, b-1, a-1)
        return np.sqrt((x+1)/2), weight/weight.sum()
    power = {'mean':.5, 'rms':1.}[mode]
    x = betaincinv(a, b, np.linspace(0,1,count+1))
    moment = np.exp(betaln(a+power,b)-betaln(a,b))
    z = count * moment * np.diff(betainc(a+power,b,x))
    return z**(.5/power), np.full(count,1/count)


def profile(a, b, s, r):
    """Return sqrt(w) solving 1 = a*t/sqrt(1+w) + b*s*r/sqrt(w)."""
    v = a*np.hypot(1,s)
    h = b*s*r
    lo = np.maximum(h,np.sqrt(np.maximum(v*v-1,0)))
    hi = v+h
    for _ in range(53):
        z = .5*(lo+hi)
        small = z*(1-v/np.hypot(1,z)) < h
        lo = np.where(small,z,lo)
        hi = np.where(small,hi,z)
    return np.where(h==0,np.sqrt(np.maximum(v*v-1,0)),.5*(lo+hi))


def loss(s, r, p, z, d, k):
    """Expected squared Gram error. s and z are spatial lengths."""
    M, m = p@(s*s), p@(z*z)
    A = p@(np.hypot(1,s)*np.hypot(1,z))
    B = p@(s*r*z)
    return (1+M)**2+M*M/d+(1+m)**2+m*m/k-2*A*A-2*B*B/k


@dataclass(frozen=True)
class Law:
    d: int
    k: int
    a: float
    b: float
    cost: float
    lower: float
    residual: float
    fixed: float

    def transform(self, x, basis):
        """Use a d by k orthonormal basis, no training rows required."""
        if basis.shape != (self.d,self.k) or x.shape[1] != self.d+1:
            raise ValueError('Dimension mismatch')
        v = x[:,1:]
        proj = unit(v)@basis
        z = profile(self.a,self.b,norm(v),norm(proj))
        return lift(z[:,None]*unit(proj))


def fit_law(d,k,s,weights=None,count=48,mode='jacobi'):
    """Discrete population solve. For rigorous discretization use mean and rms."""
    s = np.atleast_1d(np.asarray(s,float))
    if s.ndim!=1 or not np.all(np.isfinite(s)&(s>0)):
        raise ValueError('Use finite positive spatial norms')
    p = np.ones_like(s) if weights is None else np.asarray(weights,float)
    if p.shape!=s.shape or not np.all(np.isfinite(p)&(p>0)):
        raise ValueError('Invalid probabilities')
    r,pr = direction_law(d,k,count,mode)
    p = np.outer(p/p.sum(),pr).ravel()
    s,r = np.repeat(s,len(r)),np.tile(r,len(s))
    t = np.hypot(1,s)
    M = p@(s*s)
    c0 = 1+(1+1/k)*M
    start = np.array([(1+M)/c0, M*mean_projection(d,k)/(k*c0)])

    def equations(log_ab):
        a,b = np.exp(log_ab)
        z = profile(a,b,s,r)
        c = 1+(1+1/k)*(p@(z*z))
        A,B = p@(t*np.hypot(1,z)), p@(s*r*z)
        return np.log([A/c,B/(k*c)])-log_ab

    sol = least_squares(equations,np.log(start),gtol=1e-13,xtol=1e-13,ftol=1e-13,
                        max_nfev=100)
    a,b = np.exp(sol.x)
    z = profile(a,b,s,r)
    m = p@(z*z)
    c = 1+(1+1/k)*m
    A,B = p@(t*np.hypot(1,z)), p@(s*r*z)
    g = c-A*t/np.hypot(1,z)-B*s*r/(k*z)
    cost = loss(s,r,p,z,d,k)
    # Convex tangent plus exact quadratic remainder in mean mass.
    gamma = g.min()
    delta = max(-m,-gamma/(1+1/k))
    lower = cost - 2*p@(g*z*z) + 2*gamma*(m+delta)+(1+1/k)*delta**2
    if not np.isfinite(cost) or np.max(np.abs(g))/c > 1e-7:
        raise RuntimeError('Large stationarity residual')
    fixed = M*M*(1/d+1/k-2*mean_projection(d,k)**2/k)
    return Law(d,k,a,b,cost,lower,np.max(np.abs(g))/c,fixed)


def shell_scales(d,k):
    """Multipliers of sinh(radius) for common-shell strain and log half-chord."""
    from scipy.special import digamma
    if not 2 <= k < d:
        raise ValueError('Require 2 <= k < d for both criteria')
    def energy(n):
        return .5*(digamma((n-1)/2)-digamma(n-1))
    h = mean_projection(d,k)
    return np.sqrt((k+h*h)/(k+1)),np.exp(energy(d)-energy(k))
