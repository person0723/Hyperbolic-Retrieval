"""Tests requiring no data, network or language model."""

import itertools
import unittest
import numpy as np
from numpy.testing import assert_allclose
from edits.actions import Chart, embed, split
from edits.shear import Field, development_cases
from edits.capacity import capacity, optimal
from edits.study import cases, interaction


class EditTests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(122)
        self.a = self.r.normal(size=(8, 32))
        self.b = self.r.normal(size=(8, 32))
        self.x = self.a[:, None] + self.b[None]
        self.mask = split(8) != 0
        self.c = Chart(self.x, self.mask)
        self.ix = cases(split(8), 0)[:, :21]

    def test_splits(self):
        s = split(16)
        for f in range(4):
            for fun, expected in [(cases, True), (development_cases, False)]:
                t, i, j, k, l = fun(s, f)
                self.assertTrue(((s[k, l] == f) == expected).all())
                self.assertTrue(
                    ((s[i, j] != f) & (s[i, l] != f) & (s[k, j] != f)).all()
                )
                self.assertTrue(((i != k) & (j != l)).all())
                self.assertTrue((t >= 8).all() if expected else (t < 8).all())

    def test_reconstruction(self):
        _, i, j, k, l = self.ix
        for key in ["translation", "write", "swap"]:
            p, q = self.c.endpoints(self.x[i, j], i, j, k, l, key)
            assert_allclose(p, self.x[k, l], atol=1e-12)
            assert_allclose(q, p, atol=1e-12)
        assert_allclose(interaction(self.x[None]), 0, atol=1e-24)
        with self.assertRaises(ValueError):
            Chart(self.x, np.eye(8, dtype=bool))

    def test_actions(self):
        _, i, j, k, l = self.ix
        z = self.r.normal(size=(len(i), 32))
        for key in ["swap", "polar", "write"]:
            p, q = self.c.endpoints(z, i, j, k, l, key)
            assert_allclose(p, q, atol=1e-12)
            assert_allclose(
                self.c.endpoints(p, i, j, k, l, key)[0],
                p if key == "write" else z,
                atol=1e-12,
            )

    def test_price(self):
        c = self.c
        for name in ["span", "group"]:
            u, val = c.metric(name)
            y = embed(c.B.T, u, val)
            g = y @ y.T
            assert_allclose(g[:7, 7:], 0, atol=1e-11)
            if name == "group":
                assert_allclose(g, np.diag(np.diag(g)), atol=1e-11)
                assert_allclose(val.max() / val.min(), c.price)
                assert_allclose(np.diag(g)[:7], g[0, 0])
                assert_allclose(np.diag(g)[7:], g[-1, -1])
            else:
                assert_allclose(val.max() / val.min(), (1 + c.rho) / (1 - c.rho))

    def test_lie_bracket(self):
        field = Field(self.r.normal(size=(6, 8, 8, 32)), self.mask)
        _, i, j, k, l = self.ix
        x = self.r.normal(size=(len(i), 32))
        p, q = field.paths(x, self.ix, 2.0)
        assert_allclose(p, q, atol=1e-11)
        assert_allclose((p - x) @ field.sensor, 0, atol=1e-11)
        a = field.apply(x, 0, i, k, 0.8)
        assert_allclose(field.apply(a, 0, k, i, 0.8), x, atol=1e-11)
        free = Field(self.r.normal(size=(6, 8, 8, 32)), self.mask, False)
        p, q = free.paths(x, self.ix, 1.0)
        self.assertGreater(np.linalg.norm(p - q), 0.01)

    def test_exact_average(self):
        x = self.r.normal(size=(3, 3, 3, 6))
        x -= x.mean((1, 2), keepdims=True)
        mat = x.reshape(-1, 6)
        proj = mat @ np.linalg.pinv(mat)
        err = []
        for a, b in itertools.product(itertools.permutations(range(3)), repeat=2):
            perm = x[:, list(a)][:, :, list(b)].reshape(-1, 6)
            err.append(
                np.linalg.norm(perm - proj @ perm) ** 2 / np.linalg.norm(mat) ** 2
            )
        ans = capacity(x)
        assert_allclose(np.mean(err), ans["oracle"], atol=1e-12)
        self.assertLessEqual(ans["floor"], ans["near"] + 1e-12)

    def test_integer_budget(self):
        # Three cheap copies worth 4 each compete with one indivisible copy worth 11.
        best, allocation = optimal(
            [(2, np.array([4.0, 4.0, 4.0])), (5, np.array([11.0]))], 6
        )
        self.assertEqual((best, allocation), (12.0, (3, 0)))
        x = self.r.normal(size=(1, 4, 4, 8))
        self.assertAlmostEqual(capacity(x)["near"], interaction(x)[0])
        self.assertAlmostEqual(capacity(self.r.normal(size=(1, 4, 4, 15)))["near"], 0)


if __name__ == "__main__":
    unittest.main()
