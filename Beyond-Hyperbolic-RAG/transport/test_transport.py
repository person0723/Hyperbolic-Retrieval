"""Small deterministic checks independent of third-party data or encoder."""

import unittest
import itertools
import numpy as np
from numpy.testing import assert_allclose
from transport.geometry import (
    frames,
    curvature,
    loops,
    polar,
    contrasts,
    exact,
    triangles,
    remove,
    residualizer,
)
from transport.retrieval import operators, corrections
from transport.rotation import haar, moments
from transport.energy import blocks, estimate, prepare
from transport.power import setup


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(332)
        self.w = self.rng.normal(size=(3, 8, 2))
        self.x = self.rng.normal(size=(8, 6))
        self.tri = triangles(3)

    def test_sphere_area(self):
        u = np.eye(3)[:, :2]
        a = np.zeros((3, 3, 2))
        a[:, 2, :] = [[0, 0], [0.4, 0], [0.1, 0.7]]
        f = frames(u, a, 1)
        normals = np.cross(f[:, :, 0], f[:, :, 1])
        area = 2 * np.arctan2(
            np.linalg.det(normals),
            1 + sum(normals[i] @ normals[(i + 1) % 3] for i in range(3)),
        )
        assert_allclose(loops(f, self.tri)[0], -area, atol=1e-12)
        assert_allclose(
            loops(frames(u, a, 0.001), self.tri)[0] / 1e-6,
            curvature(a, self.tri),
            rtol=2e-6,
        )

    def test_gauge_and_reversal(self):
        f = polar(self.rng.normal(size=(3, 9, 2)))
        g = polar(self.rng.normal(size=(3, 2, 2)))
        r = operators(f)[1]
        assert_allclose(
            operators(f @ g)[1], g.transpose(0, 2, 1)[:, None] @ r @ g[None], atol=1e-12
        )
        assert_allclose(r, r.transpose(1, 0, 3, 2), atol=1e-12)
        with self.assertRaises(ValueError):
            polar(np.diag([1.0, 0.0]))

    def test_balanced_average(self):
        x = self.x
        w = self.w
        tri = self.tri
        k, _, _, _, d, _ = exact(x, w, tri)[0]
        assert_allclose(k, curvature(contrasts(x, w), tri))
        records = []
        diagonals = np.array(
            [curvature(contrasts(x[j : j + 1], w[:, j : j + 1]), tri) for j in range(8)]
        )
        for idx in itertools.combinations(range(8), 4):
            mask = np.zeros((8, 1))
            mask[list(idx)] = 1
            a, b = [
                curvature(contrasts(t * x * 2, w), tri) - 4 * (t * diagonals).sum(0)
                for t in (mask, 1 - mask)
            ]
            records.append((a * b)[0])
        assert_allclose(
            np.mean(records), d * 16 * (4 * 3) ** 2 / (8 * 7 * 6 * 5), rtol=1e-10
        )

    def test_spurious_split(self):
        h = self.rng.normal(size=(8, 3))
        add = h @ self.rng.normal(size=(3, 6))
        w = remove(self.w, residualizer(h))
        a, b = [contrasts(add[t], w[:, t]) for t in (slice(4), slice(4, None))]
        assert_allclose(a, -b, atol=1e-12)
        assert_allclose(curvature(a, self.tri), curvature(b, self.tri))
        self.assertGreater(abs(exact(add, w, self.tri)[0, 4]), 1e-10)

    def test_rotation_moment(self):
        eig = np.arange(1.0, 6.0)
        mu, var = moments(eig, self.w, 8, self.tri)
        null = haar(eig, self.w, 8, self.tri, self.rng, 5000)
        assert_allclose(null.mean(), mu, atol=0.06 * np.sqrt(var[0]))
        assert_allclose(null.var(), var, rtol=0.08)

    def test_design_energy(self):
        g, z, q, w, signals = setup()
        tri = triangles(len(w))
        full, info = prepare(w, tri, q)
        for signal in signals:
            K = curvature(contrasts(signal, w), tri)
            assert_allclose(estimate(signal, full, info)[1], K * K, atol=1e-12)
        self.assertLess(np.linalg.norm(curvature(contrasts(signals[0], w), tri)), 1e-12)
        self.assertGreater(np.linalg.norm(K), 0.1)

    def test_transport_score(self):
        f = polar(self.rng.normal(size=(3, 6, 2)))
        q, d = self.x[:3], self.x[3:]
        proto = self.rng.normal(size=(3, 6))
        delta = corrections(q, d, f, np.zeros(6), proto)["polar"]
        a, b = np.argmax(q @ proto.T, 1), np.argmax(d @ proto.T, 1)
        ov, r = operators(f)
        for i, j in itertools.product(range(len(q)), range(len(d))):
            l, h = a[i], b[j]
            direct = q[i] @ f[l] @ (r[l, h] - ov[l, h]) @ f[h].T @ d[j]
            assert_allclose(direct, delta[i, j], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
