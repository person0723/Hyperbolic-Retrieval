"""Low-rank bilinear fit with a penalty on independently recombined midpoints."""

import numpy as np
import pandas as pd
from orders.negative import read, interval, WIDTHS
from orders.paired import Pairs, summary
from orders.grids import OUT


def inverse_root(x, lam):
    a = x.T @ x / len(x)
    w, v = np.linalg.eigh(a)
    return (v / np.sqrt(w.clip(0) + lam * w.mean())) @ v.T


def fit(train, lam):
    q, d = train.contrasts()
    l = inverse_root(train.q.mean(1), lam)
    r = inverse_root(d, lam)
    u, s, v = np.linalg.svd(l @ (q.T @ d / len(d)) @ r, full_matrices=False)
    # A common positive scale has no effect on rankings.
    return l @ u * np.sqrt(s), r @ v.T * np.sqrt(s), s


def encode(test, model, k):
    a, b, _ = model
    return Pairs(test.q @ a[:, :k], test.d @ b[:, :k])


def select(train, dev):
    rows = []
    best = None
    for lam in [0.01, 0.1, 1.0, 10.0, 100.0]:
        model = fit(train, lam)
        for k in WIDTHS:
            prob = encode(dev, model, k)
            row = dict(lam=lam, rank=k, **summary(prob.scores()))
            rows.append(row)
            if best is None or row["strict"] > best["strict"]:
                best = row
    return best, pd.DataFrame(rows)


def main():
    train = read("train")
    best, grid = select(train, read("validation"))
    grid.to_csv(OUT / "balance_validation.csv", index=False)
    print(best, flush=True)
    model = fit(train, best["lam"])
    data = read("test")
    raw = data.scores()
    rows = []
    details = []
    for k in WIDTHS:
        s = encode(data, model, k).scores()
        rows.append(
            dict(
                lam=best["lam"],
                rank=k,
                selected=k == best["rank"],
                **summary(s),
                **interval((s > 1e-12).all(1), (raw > 1e-12).all(1))
            )
        )
        details.append(
            pd.DataFrame(s, columns=["left", "right"]).assign(
                rank=k, cell=np.arange(len(s))
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "balance_test.csv", index=False)
    pd.concat(details).to_csv(
        OUT / "balance_decisions.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
