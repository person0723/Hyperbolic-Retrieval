"""Checks for relational axes, compositional splits and rectangle geometry."""

import unittest
import numpy as np
from numpy.testing import assert_allclose
from src.facets import frame, features, design, operator, prefixes
from experiments.axis_blind import bottom
from experiments.axis_probe import auc, examples, splits
from experiments.axis_rectangles import defects
from experiments.axis_noise import components, energies, bound
from experiments.axis_route import query_terms


class FacetTests(unittest.TestCase):
    def test_shared_projectors(self):
        from experiments.axis_shared import shared_basis

        gen = np.random.default_rng(155)
        x, y = gen.normal(size=(2, 12, 12))
        c, d = x @ x.T, y @ y.T
        for k in (0, 2, 4, 6):
            v = shared_basis(c, d, k, 6)
            assert_allclose(v.T @ v, np.eye(6), atol=1e-12)
            assert_allclose(
                np.trace(v[:, :k].T @ (c + d) @ v[:, :k]),
                np.linalg.eigvalsh(c + d)[::-1][:k].sum(),
                atol=1e-12,
            )
        with self.assertRaises(ValueError):
            shared_basis(c, d, 1, 6)

    def test_shared_limits(self):
        from experiments.axis_shared import losses
        from src.geometry import exp0, distances

        z = np.random.default_rng(453).normal(size=(7, 8)).astype("f4") / 8
        full = dict(losses(z, 8, 4))
        assert_allclose(full["mixed"], full["euclidean"])
        h = np.hstack([exp0(2 * a) for a in np.hsplit(z, 2)])
        assert_allclose(
            dict(losses(z, 0, 4))["mixed"], distances(h[4:], h[:4], "HH") / 4, atol=1e-6
        )

    def test_prefixes(self):
        codes = {"x": ("C01.002", "C03.011"), "y": ("D01", "C02"), "z": ("D03",)}
        self.assertEqual(features(codes, "C"), {"x": codes["x"]})
        self.assertEqual(prefixes(codes["x"]), {"C01", "C01.002", "C03", "C03.011"})
        rows = [{"x", "z"}] * 3 + [{"z"}] * 4
        self.assertEqual(design(rows, features(codes, "C")).shape, (7, 4))

    def test_trace(self):
        rng = np.random.default_rng(102)
        x = rng.normal(size=(9, 8))
        x -= x.mean(0)
        c = operator(
            x, design([{"x"}] * 3 + [{"y"}] * 6, {"x": ("C01",), "y": ("C02",)})
        )
        self.assertAlmostEqual(np.trace(c), 1.0)
        self.assertGreaterEqual(np.linalg.eigvalsh(c).min(), -1e-10)

    def test_two_sided_extremum(self):
        rng = np.random.default_rng(9)
        x, y = rng.normal(size=(2, 8, 8))
        c, d = x.T @ x, y.T @ y
        b, s = frame(c, d, 3)
        assert_allclose(b.T @ b, np.eye(6), atol=1e-12)

        def objective(v):
            a, g = np.hsplit(v, 2)
            return np.trace((a @ a.T - g @ g.T) @ (c - d))

        e = np.linalg.eigvalsh(c - d)
        self.assertAlmostEqual(objective(b), e[-3:].sum() - e[:3].sum())
        for _ in range(30):
            v = np.linalg.qr(rng.normal(size=(8, 6)))[0]
            self.assertLessEqual(objective(v), objective(b) + 1e-12)

    def test_unseen_filter(self):
        # Test combination A-X must never have co-occurred in training.
        obs = [("A", "Y")] * 3 + [("B", "X")] * 3 + [("A", "X"), ("A", "Y"), ("B", "X")]
        direct = [[{r[j]} for r in obs] for j in [0, 1]]
        tasks = list(examples(range(6), [6, 7, 8], direct, direct))
        self.assertEqual(tasks, [("unseen", 0, [1], [2], "A", "X")])
        self.assertEqual(list(examples(range(7), [6, 7, 8], direct, direct)), [])
        self.assertEqual(auc([0, 1], [0, 1]), 0.5)
        for train, test in splits(["Alpha", "ALPHA", "Beta", "C", "D", "E", "F"]):
            self.assertEqual(0 in train, 1 in train)

    def test_rectangle_geometry(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 4, 5))
        t, i, o = energies(x)
        j, k = np.triu_indices(4, 1)
        ds = ((x[:, j] - x[:, k]) ** 2).sum(-1)
        g = defects(ds)
        assert_allclose(g[:, 2], i / t)
        assert_allclose(g.sum(1), 1.0)
        a, b, w = components(x)
        p, q = a + b, a - b
        radius = (np.linalg.norm(p, axis=1) + np.linalg.norm(q, axis=1)) / 2

        def scale(z):
            return z * (radius / np.linalg.norm(z, axis=1))[:, None]

        A, B = (scale(p) + scale(q)) / 2, (scale(p) - scale(q)) / 2
        assert_allclose((A * B).sum(1), 0, atol=1e-12)
        assert_allclose(((a - A) ** 2 + (b - B) ** 2).sum(1), o, atol=1e-12)
        self.assertAlmostEqual(bound(np.array([0.6]))[0], 1 / 3)
        self.assertAlmostEqual(
            energies(np.array([[0, 0], [1, 0], [0, 1], [1, 1]]))[1], 0
        )

    def test_signless_cut(self):
        w = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 3.0], [0.0, 3.0, 0.0]])
        z, e = bottom(w)
        self.assertAlmostEqual(e[0], -1.0)
        self.assertLess(z[0] * z[1], 0)
        self.assertLess(z[1] * z[2], 0)

    def test_query_invariance_under_swap(self):
        rng = np.random.default_rng(217)
        d = rng.normal(size=(12, 8))
        q = d[:2]
        V = np.eye(8)
        swapped = np.roll(V, 4, axis=1)
        for gate, sign in [("adaptive", 1), ("constant", -1)]:
            assert_allclose(
                query_terms(q, d, d.mean(0), V, gate),
                sign * query_terms(q, d, d.mean(0), swapped, gate),
            )


if __name__ == "__main__":
    unittest.main()
