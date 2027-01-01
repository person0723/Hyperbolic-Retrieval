import unittest
import numpy as np
from numpy.testing import assert_allclose as close
from scipy.stats import kendalltau
from src.geometry import (certificate, distance, gram, lift, norm, polar, project,
                          recall_cost, relative_floor, spectral_map, spectrum, unit)
from src.fit import fit, loss_grad, pairs
from src.strain import strain_grad, insertion, strain_fit
from experiments.data import sample, CASES
from experiments.run import scores


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.x = lift(self.rng.normal(size=(24, 7)))
        self.y = lift(self.rng.normal(size=(24, 3)))

    def test_protocol(self):
        for seed in range(3):
            r = np.random.Generator(np.random.PCG64(seed))
            u = unit(r.normal(size=(128, 32)))
            radii = r.uniform(.5, 3.5, 128)
            a = r.normal(size=(8, 32))/np.sqrt(8)
            for key in ['fixed', 'varied']:
                x, _, p = sample(CASES[key], seed)
                close(p.T, a)
                close(unit(x[:, 1:]), u)
                close(x[:, 0], np.cosh(radii if key == 'varied' else radii.mean()))

    def test_spectral(self):
        p, b, a = spectrum(self.x, 3)
        g = gram(self.x, self.x)
        z = self.x @ p
        close(np.sum((g-gram(z, z))**2), b[3:]@b[3:])
        self.assertGreater(np.min(z[:, 0]), 0)
        for mode in ['hydra', 'normalize', 'balanced', 'shift']:
            y = spectral_map(self.x, 3, mode)(self.x)
            close(np.diag(gram(y, y)), 1., atol=1e-12)
            self.assertTrue((y[:, 0] >= 1).all())

    def test_trace_equality(self):
        # Eight points in 4D with a zero-sum orthonormal Fourier frame.
        theta = 2*np.pi*np.arange(8)/8
        v = np.array([np.cos(theta), np.sin(theta),
                      np.cos(2*theta), np.sin(2*theta)]).T/2
        x = lift(v)
        for fixed, delta in [(True, 1.), (False, 2/3)]:
            y = lift(v[:, :2]*np.sqrt(1+delta))
            close(np.sum((gram(x, x)-gram(y, y))**2), certificate(x, 2, fixed))

    def test_distance_bound(self):
        for fixed in (False, True):
            w = 1/self.x[:, 0]
            y = project(self.x, self.rng.normal(size=(7, 3))) if fixed else self.y
            g = gram(self.x, self.x)-gram(y, y)
            self.assertGreaterEqual(np.sum((g*np.outer(w, w))**2),
                                    certificate(self.x, 3, fixed, w))
            e = scores(self.x, y, self.x, y, 1.)
            self.assertLessEqual(relative_floor(self.x, 3, fixed, w), e['worst'])

    def test_chord(self):
        for _ in range(60):
            x = polar(self.rng.uniform(.1, 6, 2), self.rng.normal(size=(2, 7)))
            p = self.rng.normal(size=(7, 3))
            q = np.linalg.qr(x[:, 1:].T)[0]
            ratio = np.linalg.cond(q.T @ p)
            y = project(x, p)
            f = distance(y, y)[0, 1]/distance(x, x)[0, 1]
            self.assertTrue(1/ratio <= f <= ratio)

    def test_gradients(self):
        v = self.rng.normal(size=self.y.shape)
        for f in [lambda y: strain_grad(self.x, y),
                  lambda y: loss_grad(y, pairs(self.x, 23, 2), .4),
                  lambda y: loss_grad(y, pairs(self.x, 14, 2), .4)]:
            val, g = f(self.y)
            eps = 1e-6
            diff = (f(self.y+eps*v)[0]-f(self.y-eps*v)[0])/(2*eps)
            close(np.sum(g*v), diff, rtol=2e-6)
        close(strain_grad(self.x, self.y)[0],
              np.sum((gram(self.x, self.x)-gram(self.y, self.y))**2))

    def test_exact_query(self):
        q = lift(self.rng.normal(size=(5, 7)))
        for fixed in [True, False]:
            close(insertion(self.x, self.x, fixed)(q), q, atol=1e-10)

    def test_hard_case(self):
        # Cross terms vanish by central symmetry. The extremal eigenspace
        # completes a missing radius in both constrained problems.
        y = lift(np.array([[1.], [-1.]]))
        x = lift(np.array([[2.], [2.]]))
        q = x[:1]
        z = insertion(x, y, True)(q)
        close(norm(z[:, 1:]), [2.])
        q = lift(np.zeros((1, 1)))
        z = insertion(x, y)(q)
        close(z[0, 0], np.sqrt(10)/3, atol=1e-9)

    def test_query_global(self):
        q = self.x[:3]
        for fixed in [True, False]:
            z = insertion(self.x, self.y, fixed)(q)
            def loss(a):
                return np.sum(((gram(q, self.x)-gram(a, self.y))/self.x[:, 0])**2, 1)
            for _ in range(50):
                h = self.rng.standard_normal((3, 3))
                cand = polar(np.arccosh(q[:, 0]), h) if fixed else lift(h)
                self.assertTrue(np.all(loss(z) <= loss(cand)+1e-9))

    def test_recall(self):
        d = np.sort(self.rng.uniform(1, 4, 20))
        close(recall_cost(d, 5, 1), (d[5]-d[4])**2/(d[5]**2+d[4]**2))
        for _ in range(80):
            e = d * np.exp(self.rng.normal(size=20)*.1)
            m = len(set(np.argsort(e)[:5])-set(range(5)))
            self.assertLessEqual(recall_cost(d, 5, m), np.sum((e/d-1)**2)+1e-12)
        s = scores(self.x, self.y, self.x, self.y, 1)
        a, b = distance(self.x, self.x), distance(self.y, self.y)
        close(s['tau'], np.mean([kendalltau(np.delete(u, i), np.delete(v, i)).statistic
                                 for i, (u, v) in enumerate(zip(a, b))]))

    def test_optimization(self):
        for name in ['free', 'fixed', 'soft', 'shared']:
            y, fun, info = fit(self.x, 3, mode=name, steps=7, pool=15, order=.4)
            self.assertLess(info['final'], info['start'])
            close(np.diag(gram(y, y)), 1., atol=1e-10)
            if name in ('fixed', 'shared'):
                close(y[:, 0], self.x[:, 0])
            if fun:
                close(fun(self.x), y, atol=1e-12)
        y, info = strain_fit(self.x, 3, 7)
        self.assertLess(info['final'], info['start'])


if __name__ == '__main__':
    unittest.main()
