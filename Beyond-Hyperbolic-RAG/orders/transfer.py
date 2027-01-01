"""Cross-task audit on complete title collections, independent of BEIR judgments."""

import time
import numpy as np
import pandas as pd
from orders.balance import fit
from orders.negative import read
from orders.paired import basis
from orders.grids import OUT
from experiments.axis_data import states
from experiments.axis_ir import gold
from experiments.retrieve import evaluate, METRICS
from src.corpus import SETS
from edits.actions import unit


def main():
    train = read("train")
    tune = pd.read_csv(OUT / "balance_validation.csv")
    lam = tune.loc[tune.strict.idxmax(), "lam"]
    a, b, _ = fit(train, lam)
    frames = {"balance": (a, b)}
    for method in ("pca", "margin", "contrast", "random"):
        u, _ = basis(train, method)
        frames[method] = (u, u)
    rows = []
    details = []
    for name in SETS:
        x = states(name)
        queries, g = gold(name)
        d, q = x[: g.shape[1]], x[g.shape[1] :]
        z = d - d.mean(0)
        u = np.linalg.eigh(z.T @ z)[1][:, ::-1]
        frames["local_pca"] = (u, u)
        for method, (l, r) in frames.items():
            for k in (1, 2, 16, 32, 64, 128, 256, 384):
                for normalized in (False, True):
                    a = q @ l[:, :k]
                    b = d @ r[:, :k]
                    if normalized:
                        a, b = unit(a), unit(b)
                    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
                    s, h, p = evaluate(-(a @ b.T), g)
                    meta = dict(
                        corpus=name, model=method, rank=k, normalized=normalized
                    )
                    # Latency only for the preprojected exact dot plus stable full sort.
                    lat = []
                    for y in a[:105]:
                        start = time.perf_counter_ns()
                        np.argsort(-(b @ y), kind="stable")
                        lat.append((time.perf_counter_ns() - start) / 1e3)
                    rows.append(
                        dict(
                            **meta,
                            **dict(zip(METRICS, s.mean(0))),
                            hub_skew=h,
                            peak=p,
                            index_bytes=b.nbytes,
                            median_us=np.median(lat[5:])
                        )
                    )
                    details.append(
                        pd.DataFrame(s, columns=METRICS).assign(
                            **meta, query=np.arange(len(queries))
                        )
                    )
        print(name, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "transfer.csv", index=False)
    pd.concat(details).to_csv(
        OUT / "transfer_queries.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
