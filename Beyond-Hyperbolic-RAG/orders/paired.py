"""Paired ranking, with separate individual, strict and joint decisions."""

from dataclasses import dataclass
import numpy as np
from orders.spectrum import signs
from edits.actions import unit


@dataclass
class Pairs:
    q: np.ndarray
    d: np.ndarray

    def contrasts(self):
        return (self.q[:, 0] - self.q[:, 1]) / 2, (self.d[:, 0] - self.d[:, 1]) / 2

    def project(self, u):
        return Pairs(self.q @ u, self.d @ u)

    def normalize(self):
        return Pairs(unit(self.q), unit(self.d))

    def scores(self):
        # Compare the two candidates separately for each query.
        dx = self.d[:, 0] - self.d[:, 1]
        return np.stack([(self.q[:, 0] * dx).sum(1), -(self.q[:, 1] * dx).sum(1)], 1)


def hits(x):
    return (x > 1.0e-12).astype(float) + 0.5 * (np.abs(x) <= 1.0e-12)


def summary(scores):
    hit = hits(scores)
    match = hits(scores.mean(1))
    return dict(
        individual=hit.mean(),
        strict=np.all(scores > 1.0e-12, axis=1).mean(),
        match=match.mean(),
        margin=scores.mean(),
        ties=np.mean(abs(scores.mean(1)) <= 1.0e-12),
    )


def question_pairs(grid, source, target):
    m, b = signs(grid)

    def select(i):
        return np.stack([m[i] + b[i], m[i] - b[i]], axis=-2).reshape(-1, 2, m.shape[-1])

    return Pairs(select(source), select(target))


def basis(pairs, method):
    q, d = pairs.contrasts()
    if method == "margin":
        a = (q.T @ d + d.T @ q) / 2
    elif method == "contrast":
        a = d.T @ d
    elif method == "pca":
        x = pairs.d.reshape(-1, pairs.d.shape[-1])
        z = x - x.mean(0)
        a = z.T @ z
    elif method == "random":
        return (
            np.linalg.qr(
                np.random.default_rng(486).standard_normal((d.shape[1], d.shape[1]))
            )[0],
            None,
        )
    else:
        raise ValueError(method)
    eig, u = np.linalg.eigh(a / len(q))
    return u[:, ::-1], eig[::-1]


def ranks(eig):
    pos = eig.clip(0)
    c = np.cumsum(pos) / pos.sum()
    return {frac: int(np.searchsorted(c, frac) + 1) for frac in [0.9, 0.95, 0.99]}


def evaluate(train, test, widths, label):
    rows = []
    thresholds = []
    decisions = []
    q, d = train.contrasts()
    for method in ["random", "pca", "contrast", "margin"]:
        u, eig = basis(train, method)
        selected = ranks(eig) if eig is not None else {}
        for freq, k in selected.items():
            thresholds.append(dict(domain=label, model=method, fraction=freq, rank=k))
        for k in sorted(set(widths) | set(selected.values())):
            v = u[:, :k]
            t = train.project(v)
            data = test.project(v)
            s = summary(data.scores())
            meta = dict(domain=label, model=method, rank=k)
            if method == "margin":
                np.testing.assert_allclose(
                    t.scores().mean(), 2 * sum(eig[:k]), atol=1e-10
                )
            b = data.contrasts()[1]
            rows.append(
                dict(
                    **meta,
                    **s,
                    train_margin=t.scores().mean(),
                    retained=np.sum(b * b) / np.sum(test.contrasts()[1] ** 2),
                    normalized_strict=summary(data.normalize().scores())["strict"]
                )
            )
            if k in widths:
                decisions.append((meta, data.scores()))
    return rows, thresholds, decisions
