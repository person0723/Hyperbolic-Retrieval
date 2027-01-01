"""Controlled response fields with nonzero slope but zero or nonzero commutator."""

import numpy as np
import pandas as pd
from transport.geometry import (
    triangles,
    curvature,
    residualizer,
    local,
    remove,
    contrasts,
)
from transport.rotation import haar
from transport.data import OUT


def setup(m=6, n=24, p=12):
    groups = np.repeat(np.eye(m), n, axis=0)
    phase = 2 * np.pi * np.arange(n) / n
    z = np.sqrt(2) * np.tile(np.column_stack([np.cos(phase), np.sin(phase)]), (m, 1))
    q = residualizer(np.column_stack([groups, z]))
    w = remove(local(z, groups), q)
    angles = 2 * np.pi * np.arange(m) / m
    rot = np.column_stack([np.cos(angles), np.sin(angles)])
    # Rows of the response vary within a common normal direction or one fixed covector.
    base = np.zeros((m, p, 2))
    base[:, 0] = rot
    flat = np.zeros_like(base)
    flat[:, :2, 0] = rot
    signals = [np.einsum("ng,gpr,nr->np", groups, a, z) for a in (flat, base)]
    return groups, z, q, w, signals


def main():
    g, z, q, w, signals = setup()
    n, p = signals[0].shape
    tri = triangles(len(w))
    d = n - q.shape[1]
    rows = []
    rng = np.random.default_rng(1020)
    for kind, signal in zip(["one_column", "turning"], signals):
        for amplitude in [0, 0.2, 0.4, 0.8]:
            exact = np.mean(curvature(contrasts(signal * amplitude, w), tri) ** 2)
            if not amplitude and kind == "one_column":
                continue
            rates = []
            for rep in range(150):
                x = amplitude * signal + rng.standard_normal((n, p))
                y = x - q @ (q.T @ x)
                k = curvature(contrasts(y, w), tri)
                null = haar(np.linalg.eigvalsh(y.T @ y).clip(0), w, d, tri, rng, 99)
                rates.append((1 + sum(np.mean(null**2, 1) >= np.mean(k * k))) / 100)
            rows.append(
                dict(
                    field=kind,
                    amplitude=amplitude,
                    target=exact,
                    reps=len(rates),
                    reject=np.mean(np.array(rates) <= 0.05),
                    median=np.median(rates),
                )
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "power.csv", index=False)


if __name__ == "__main__":
    main()
