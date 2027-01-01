"""Conditional Haar test, analytic second moment and a residual multiplier check."""

import numpy as np
import pandas as pd
from transport.data import OUT, load, design
from transport.geometry import triangles, curvature, contrasts, residualizer


def moments(eig, w, d, tri):
    # M = 1/4 (v0 b1' + b1 v0' - v1 b0' - b0 v1') in response space.
    i, j, k = tri.T
    v = w[k] - w[i]
    b = w[j] - w[i]
    p = np.concatenate([v, b], axis=-1)
    s = p.transpose(0, 2, 1) @ p
    perm = np.eye(4)[:, [3, 2, 1, 0]] * np.array([1, -1, -1, 1]) / 4
    a = s @ perm
    trace = a.trace(axis1=1, axis2=2)
    sq = (a @ a).trace(axis1=1, axis2=2)
    mean = trace * eig.sum() / d
    var = (
        (sq - trace**2 / d) * (eig @ eig - eig.sum() ** 2 / d) * 2 / ((d - 1) * (d + 2))
    )
    return mean, var


def haar(eig, w, d, tri, rng, B):
    # Randomize only the at most 16 observed design directions.
    m, n, r = w.shape
    mat = w.transpose(1, 0, 2).reshape(n, -1)
    ev, V = np.linalg.eigh(mat.T @ mat)
    keep = ev > ev.max() * 1e-12
    L = np.sqrt(ev[keep, None]) * V[:, keep].T
    k = len(L)
    assert len(eig) <= d and k <= d
    draws = []
    for start in range(0, B, 16):
        raw = rng.normal(size=(min(B - start, 16), d, k))
        gram = raw.transpose(0, 2, 1) @ raw
        factor = np.linalg.cholesky(gram)
        coord = raw[:, : len(eig)] @ np.linalg.solve(
            factor.transpose(0, 2, 1), np.broadcast_to(L, (len(raw), *L.shape))
        )
        A = (
            (coord * np.sqrt(eig)[None, :, None])
            .reshape(len(raw), len(eig), m, r)
            .transpose(0, 2, 1, 3)
        )
        draws.append(curvature(A, tri))
    return np.concatenate(draws)


def wild(y, q, w, tri, rng, B):
    # HC2-style residual rescaling and independent row signs. Approximate only.
    m, n, r = w.shape
    e = y / np.sqrt(np.maximum(1e-10, 1 - (q * q).sum(1)))[:, None]
    mat = w.transpose(1, 0, 2).reshape(n, -1)
    draws = []
    for start in range(0, B, 24):
        signs = 2 * rng.integers(0, 2, (min(B - start, 24), len(e))) - 1
        A = (
            ((signs[:, :, None] * mat).transpose(0, 2, 1) @ e)
            .reshape(len(signs), m, r, -1)
            .transpose(0, 1, 3, 2)
        )
        draws.append(curvature(A, tri))
    return np.concatenate(draws)


def run():
    data = load()
    rows = []
    detail = []
    for side in (0, 1):
        for pair in [(0, 1), (2, 3)]:
            x, u, keys, g, z, models, full = design(data, side, pair)
            roots = residualizer(
                np.column_stack([np.ones(len(x)), z, data[1][0][0], data[1][1][0]])
            )
            tri = triangles(len(keys))
            for mode, w in models.items():
                q = {
                    "raw": np.ones((len(x), 1)) / np.sqrt(len(x)),
                    "roots": roots,
                    "direct": full,
                }[mode]
                y = x - q @ (q.T @ x)
                d = len(x) - q.shape[1]
                assert np.max(abs(q.T @ w)) < 1e-10
                observed = curvature(contrasts(x, w), tri)
                val = np.mean(observed**2)
                eig = np.linalg.eigvalsh(y.T @ y).clip(0)
                mu, var = moments(eig, w, d, tri)
                theory = np.mean(mu**2 + var)
                for method in ["haar", "wild"]:
                    rng = np.random.default_rng(452 + side * 100 + pair[0])
                    if method == "haar":
                        null = haar(eig, w, d, tri, rng, 999)
                    else:
                        null = wild(y, q, w, tri, rng, 399)
                    sim = np.mean(null**2, axis=1)
                    meta = dict(
                        context="CD"[side],
                        pc=pair[0] + 1,
                        adjustment=mode,
                        method=method,
                    )
                    rows.append(
                        dict(
                            **meta,
                            df=d,
                            obs=val,
                            predicted=theory if method == "haar" else np.nan,
                            avg=sim.mean(),
                            q025=np.quantile(sim, 0.025),
                            q975=np.quantile(sim, 0.975),
                            ratio=val / sim.mean(),
                            upper=(1 + sum(sim >= val)) / (1 + len(sim)),
                            n=len(sim)
                        )
                    )
                    if method == "haar":
                        for (i, j, k), o, m, v in zip(tri, observed, mu, var):
                            detail.append(
                                dict(
                                    **meta,
                                    i=keys[i],
                                    j=keys[j],
                                    k=keys[k],
                                    observed=o,
                                    expected=m,
                                    variance=v
                                )
                            )
                print(
                    side,
                    pair,
                    mode,
                    [(round(a["ratio"], 3), a["upper"]) for a in rows[-2:]],
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "null.csv", index=False)
    pd.DataFrame(detail).to_csv(OUT / "moments.csv", index=False)


if __name__ == "__main__":
    run()
