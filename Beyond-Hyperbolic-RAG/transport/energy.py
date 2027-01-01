"""Unbiased squared leading holonomy under a fixed-design Gaussian response model."""

import numpy as np
import pandas as pd
from transport.geometry import (
    triangles,
    contrasts,
    curvature,
    residualizer,
    local,
    remove,
)
from transport.power import setup
from transport.data import OUT, load, design


def prepare(w, tri, q):
    m, n, r = w.shape
    weights = w.transpose(1, 0, 2).reshape(n, -1)
    full = residualizer(np.column_stack([q, weights]))
    return full, blocks(w, tri)


def blocks(w, tri):
    i, j, k = tri.T
    p = np.concatenate([w[k] - w[i], w[j] - w[i]], axis=2)
    perm = np.eye(4)[:, [3, 2, 1, 0]] * np.array([1, -1, -1, 1]) / 4
    gram = p.transpose(0, 2, 1) @ p
    a = gram @ perm
    return (
        p.transpose(0, 2, 1),
        perm,
        a.trace(axis1=1, axis2=2),
        (a @ a).trace(axis1=1, axis2=2),
        perm @ a,
    )


def estimate(x, full, info):
    p, perm, m, r, mid = info
    df = len(x) - full.shape[1]
    if df < 2:
        raise ValueError("Two independent residual directions required")
    resid = x - full @ (full.T @ x)
    S = resid.T @ resid / df
    tau = np.trace(S)
    nu = (df**2 * np.sum(S * S) - df * tau**2) / ((df - 1) * (df + 2))
    y = p @ x
    K = (y * (perm @ y)).sum((1, 2))
    mixed = np.sum((y @ S) * (mid @ y), axis=(1, 2))
    est = (K - m * tau) ** 2 - 4 * mixed + 2 * (r - m * m / df) * nu
    return K, est


def benchmark():
    data = load()
    records = []
    for side in (0, 1):
        for pair in [(0, 1), (2, 3)]:
            x, u, keys, g, z, models, q = design(data, side, pair)
            tri = triangles(len(keys))
            # Same working mean model across adjustments, including raw response directions.
            W = np.column_stack(
                [w.transpose(1, 0, 2).reshape(len(x), -1) for w in models.values()]
            )
            full = residualizer(np.column_stack([q, W]))
            for mode, w in models.items():
                v, e = estimate(x, full, blocks(w, tri))
                np.testing.assert_allclose(
                    v, curvature(contrasts(x, w), tri), atol=1e-12
                )
                records.append(
                    dict(
                        context="CD"[side],
                        pc=pair[0] + 1,
                        adjustment=mode,
                        df=len(x) - full.shape[1],
                        energy=np.mean(v * v),
                        corrected=e.mean(),
                        fraction=e.mean() / np.mean(v * v),
                    )
                )
    df = pd.DataFrame(records)
    print(df.to_string(index=False), flush=True)
    df.to_csv(OUT / "energy.csv", index=False)


def simulate():
    g, z, q, w, signals = setup()
    tri = triangles(len(w))
    full, info = prepare(w, tri, q)
    rng = np.random.default_rng(2006)
    records = []
    for kind, signal in zip(["one_column", "turning"], signals):
        for amp in [0, 0.2, 0.4, 0.8]:
            if kind == "one_column" and not amp:
                continue
            truth = curvature(contrasts(signal * amp, w), tri)
            values = []
            for rep in range(1500):
                x = amp * signal + rng.normal(size=signal.shape)
                v, e = estimate(x, full, info)
                values.append([np.mean(v * v), e.mean()])
            a, b = np.array(values).T
            records.append(
                dict(
                    field=kind,
                    amplitude=amp,
                    target=np.mean(truth**2),
                    reps=len(b),
                    naive=a.mean(),
                    corrected=b.mean(),
                    se=b.std(ddof=1) / np.sqrt(len(b)),
                )
            )
    df = pd.DataFrame(records)
    print(df.to_string(index=False))
    df.to_csv(OUT / "calibration.csv", index=False)


if __name__ == "__main__":
    benchmark()
    simulate()
