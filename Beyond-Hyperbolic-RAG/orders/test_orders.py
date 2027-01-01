"""Fast, data-free mathematical checks."""

import unittest
import numpy as np
from orders.spectrum import transform, truncate, relabel, signs, quantities, budget
from orders.paired import Pairs, basis, question_pairs, summary
from orders.balance import fit, encode, inverse_root
from orders.negative import offsets, shift
from orders.decompose import split
from orders.grids import grid


class Checks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(567)
        self.x = rng.normal(size=(2, 3, 2, 2, 2, 9))
        self.p = Pairs(rng.normal(size=(37, 2, 9)), rng.normal(size=(37, 2, 9)))

    def test_parseval(self):
        x = self.x
        np.testing.assert_allclose(transform(transform(x), True), x, atol=1e-13)
        for i in range(len(x)):
            self.assertAlmostEqual(
                sum(r["fraction"] for r in quantities(x) if r["wording"] == i), 1
            )
        for k in range(5):
            y = truncate(x, k)
            self.assertAlmostEqual((y * (x - y)).sum(), 0)

    def test_bag(self):
        for name in ["binding", "transfer"]:
            words = grid(name)
            self.assertEqual(len(set(words)), 4096)
            for i in range(0, len(words), 4):
                self.assertEqual(
                    len(
                        set(
                            tuple(
                                sorted(
                                    w.replace(".", "")
                                    .replace(",", "")
                                    .replace(":", "")
                                    .split()
                                )
                            )
                            for w in words[i : i + 4]
                        )
                    ),
                    1,
                )

    def test_order_shift(self):
        for k in range(4):
            a = signs(truncate(self.x, k + 1))[1]
            b = signs(relabel(truncate(relabel(self.x), k)))[1]
            np.testing.assert_allclose(a, b, atol=1e-13)
        np.testing.assert_allclose(signs(truncate(self.x, 1))[1], 0, atol=1e-13)

    def test_identical_energy(self):
        x = np.zeros((2, 2, 2, 2, 2))
        x[:, 0, :, :, 0] = 1
        x[:, 1, :, :, 0] = -1
        for i in range(2):
            for j in range(2):
                x[:, :, i, j, 1] = 1.0e-3 * (-1) ** (i + j)
        y = x.copy()
        y[1, ..., 1] *= -1
        np.testing.assert_allclose(transform(x) ** 2, transform(y) ** 2)
        for a, answer in [(x, 1), (y, 0), (truncate(x, 1), 0.5)]:
            self.assertEqual(summary(question_pairs(a, 0, 1).scores())["match"], answer)

    def test_budget(self):
        # Two wordings with shared main effect only. One entire 3-level contrast costs two.
        z = np.zeros((2, 3, 10, 10, 3))
        z[:] = np.eye(3)[None, :, None, None, :]
        for row in budget(z):
            if row["target"] == "fraction":
                self.assertEqual(row["dimension"], 2)

    def test_trace_and_shift(self):
        u, w = basis(self.p, "margin")
        for k in [1, 4, 9]:
            data = self.p.project(u[:, :k])
            self.assertAlmostEqual(data.scores().mean(), 2 * w[:k].sum())
        for _, h in offsets(self.p):
            np.testing.assert_allclose(
                shift(self.p, h).mean(1), self.p.scores().mean(1), atol=1e-12
            )

    def test_weighted_svd(self):
        p = self.p
        q, d = p.contrasts()
        m = p.q.mean(1)
        l = inverse_root(m, 0.1)
        r = inverse_root(d, 0.1)
        a, b, w = fit(p, 0.1)
        for k in (1, 3, 9):
            z = a[:, :k] @ b[:, :k].T
            y = np.linalg.solve(l, np.linalg.solve(r, z.T).T)
            self.assertAlmostEqual(
                np.linalg.norm(l @ (q.T @ d / len(d)) @ r - y) ** 2, np.sum(w[k:] ** 2)
            )
            self.assertAlmostEqual(
                encode(p, (a, b, w), k).scores().mean(), 2 * np.sum(w[:k] ** 2)
            )

    def test_exchange(self):
        from orders.local import exchange, match

        d = np.array([[1.0, 0], [0.99, 0.1], [0.0, 1.0]])
        i, j = match(d, 0.9)
        self.assertEqual(list(zip(i, j)), [(0, 1)])
        a = np.array([[0.8, 0.3, 0.6], [0.1, 0.2, 0.7]])
        b = exchange(a, np.ones(2), np.arange(3), (i, j))
        np.testing.assert_allclose(b, [[0.3, 0.8, 0.6], [0.1, 0.2, 0.7]])
        np.testing.assert_allclose(np.sort(a), np.sort(b))

    def test_tie_rule(self):
        a = np.array([[i, j] for i in [-1, 0, 1] for j in [-1, 0, 1]])
        t = split(a)
        self.assertAlmostEqual(t["strict_coin"].mean(), 0.25)
        self.assertAlmostEqual(summary(a)["strict"], 1 / 9)


if __name__ == "__main__":
    unittest.main()
