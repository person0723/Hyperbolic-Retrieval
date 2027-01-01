import unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import minimize_scalar
from src.geometry import (
    direction,
    norm,
    exp0,
    log0,
    time_coord,
    distances,
    pool,
    idf,
    methods,
    project,
)
from experiments.retrieve import evaluate
from experiments.diagnose import strain, tree, product, quartets


class TestGeometry(unittest.TestCase):
    def setUp(self):
        self.v = np.random.default_rng(20).normal(size=(9, 8)) * 0.4
        self.ofs = np.array([0, 4, 9])

    def test_chart(self):
        v = self.v.copy()
        v[0] = 0
        x = exp0(v)
        assert_allclose(log0(x), v, atol=1e-13)
        assert_allclose(time_coord(x) ** 2 - (x * x).sum(1), 1)
        D = distances(x, x, "H")
        assert_allclose(D.diagonal(), 0, atol=1e-13)
        assert_allclose(D[0], (v * v).sum(1), atol=1e-13)
        self.assertLess(strain(np.sqrt(D), 1), 1e-12)

    def test_product_flat(self):
        v = np.zeros((3, 6))
        v[:, 0] = [1, 2, -3]
        v[:, 3] = [1, -2, 1]
        x = np.hstack([exp0(a) for a in np.hsplit(v, 2)])
        assert_allclose(distances(x, x, "HH"), distances(v, v, "l2"), atol=1e-12)

    def test_shell_order(self):
        x = direction(self.v)
        y = exp0(2 * x)
        assert_allclose(
            distances(y, y, "H").argsort(1), distances(x, x, "dot").argsort(1)
        )

    def test_oem_counterexample(self):
        v = np.array([[np.arcsinh(3 / 4)], [-np.arcsinh(4 / 3)]])
        w = np.array([256.0, 81.0])
        o = np.array([0, 2])
        x0 = pool(v, o, w, power=0)
        x1 = pool(v, o, w, power=1)
        self.assertGreater(time_coord(x0)[0], 1)
        assert_allclose(x1, 0, atol=1e-15)
        for p, k in [(0, 17 / 215), (1, -13 / 725)]:
            z = pool(v, np.array([0, 2]), np.array([3.0, 1.0]), power=p)
            assert_allclose(z[0, 0] / time_coord(z)[0], k)
        unweighted = np.repeat(v, [256, 81], axis=0)
        assert_allclose(pool(unweighted, np.array([0, 337]), power=1), 0, atol=1e-14)

    def test_oem_reference(self):
        x = exp0(self.v)
        t = time_coord(x)
        z = np.column_stack((t, x))
        for p in (0, 1):
            s = (t ** (1 + p)) @ z
            expected = s[1:] / np.sqrt(s[0] ** 2 - s[1:] @ s[1:])
            assert_allclose(pool(self.v, np.array([0, 9]), power=p)[0], expected)

    def test_anchor_solves_objective(self):
        z = pool(self.v, self.ofs, strength=8)
        for x, v in zip(z, np.split(self.v, [4])):
            r = norm(v).ravel()
            a = np.mean(np.cosh(r))
            b = np.linalg.norm(exp0(v).mean(0))

            def f(s):
                return a * np.cosh(s) - b * np.sinh(s) + 8 * b * np.cosh(s - r.mean())

            opt = minimize_scalar(f, bounds=(0, 4), method="bounded")
            self.assertAlmostEqual(np.arcsinh(np.linalg.norm(x)), opt.x, places=5)
            assert_allclose(direction(x), direction(exp0(v).mean(0)))
        assert_allclose(pool(self.v, np.arange(10), strength=8), exp0(self.v))
        v = np.array([[1.0, 0.0], [-1.0, 0.0]])
        assert_allclose(pool(v, np.array([0, 2]), strength=8), 0)

    def test_equivariance(self):
        Q = np.linalg.qr(self.v[:8])[0]
        assert_allclose(
            pool(self.v @ Q, self.ofs, strength=8),
            pool(self.v, self.ofs, strength=8) @ Q,
            atol=1e-12,
        )
        assert_allclose(
            pool(self.v[::-1], np.array([0, 5, 9]), strength=8)[::-1],
            pool(self.v, self.ofs, strength=8),
        )

    def test_idf_and_storage(self):
        w = idf(np.array([1, 1, 2, 3, 1, 3, 4]), np.array([0, 3, 6, 7]), 2)
        assert_allclose(w[[1, 2, 4]], 1 + np.log([1, 1.5, 3]))
        for _, x in methods(self.v, self.ofs, np.ones(9)).values():
            self.assertEqual(x.astype("f4").nbytes, 2 * 8 * 4)
        Q = project(17)
        assert_allclose(Q.T @ Q, np.eye(384), atol=1e-12)

    def test_shell_gap(self):
        a, b = np.meshgrid(np.linspace(0, 2, 121), np.linspace(0, 2, 121))
        c = np.sinh(1.0) ** 2

        def h(t):
            return np.arccosh(1 + c * t) ** 2

        gap = 2 * h((a + b) / 2) - h(a) - h(b)
        self.assertGreaterEqual(gap.min(), -1e-13)
        self.assertLessEqual((gap - c * c * (a - b) ** 2 / 6).max(), 1e-13)

    def test_four_point(self):
        D = tree(7)
        assert_allclose(quartets(D, np.array([[1, 2, 3, 4]])), 0)
        assert_allclose(quartets(product(D), np.array([[0, 1, 7, 8]])), np.sqrt(2) - 1)

    def test_metrics(self):
        scores = np.arange(12)[None, :]
        gold = np.zeros_like(scores)
        gold[0, [1, 10]] = [1, 2]
        x, _, _ = evaluate(scores, gold)
        assert_allclose(x[0], [1 / np.log2(3) / (2 + 1 / np.log2(3)), 0.5, 1, 0.5])


if __name__ == "__main__":
    unittest.main()
