"""Transfer the paired diagnostics to real NevIR examples."""

import numpy as np
import pandas as pd
from orders.grids import OUT, DATA
from orders.paired import Pairs, summary, evaluate
from edits.actions import unit

WIDTHS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384]


def read(split):
    x = unit(np.load(DATA / f"order_nevir_{split}.npy").astype(float))
    return Pairs(x[:, :2], x[:, 2:])


def offsets(train):
    m = train.q.mean(1)
    h = m.mean(0)
    b = train.contrasts()[1]
    a = b.T @ b
    rhs = b.T @ ((m - h) * b).sum(1)
    yield "raw", np.zeros_like(h)
    yield "center", h
    for lam in [0.01, 0.1, 1, 10, 100, 1000]:
        yield f"ridge_{lam}", h + np.linalg.solve(
            a + lam * np.trace(a) / len(h) * np.eye(len(h)), rhs
        )


def shift(data, h):
    return Pairs(data.q - h, data.d).scores()


def interval(a, b):
    d = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(863)
    boot = np.concatenate([rng.choice(d, (200, len(d))).mean(1) for _ in range(50)])
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(delta=d.mean(), lo=lo, hi=hi, wins=(d > 0).sum(), losses=(d < 0).sum())


def main():
    train = read("train")
    rows = []
    thresholds = []
    decisions = []
    bias = []
    details = []
    selected = []
    for split in ["validation", "test"]:
        test = read(split)
        a, b, c = evaluate(train, test, WIDTHS, split)
        rows += a
        thresholds += b
        for meta, s in c:
            decisions.append(
                pd.DataFrame(s, columns=["left", "right"]).assign(
                    **meta, cell=np.arange(len(s))
                )
            )
        orig = test.scores()
        for name, h in offsets(train):
            s = shift(test, h)
            np.testing.assert_allclose(s.mean(1), orig.mean(1), atol=1e-13)
            bias.append(
                dict(
                    domain=split,
                    model=name,
                    norm=np.linalg.norm(h),
                    rms_bias=np.sqrt(np.mean(((s[:, 0] - s[:, 1]) / 2) ** 2)),
                    **summary(s),
                )
            )
            details.append(
                pd.DataFrame(s, columns=["left", "right"]).assign(
                    domain=split, model=name, cell=np.arange(len(s))
                )
            )
        if split == "validation":
            winner = max(bias, key=lambda x: x["strict"])["model"]
            best = {
                m: max(
                    [z for z in rows if z["model"] == m and z["rank"] in WIDTHS],
                    key=lambda x: x["strict"],
                )["rank"]
                for m in ("pca", "contrast", "margin", "random")
            }
        else:
            for model, s in [(winner, shift(test, dict(offsets(train))[winner]))] + [
                (v["model"] + "_" + str(v["rank"]), z)
                for v, z in c
                if v["rank"] == best[v["model"]]
            ]:
                selected.append(
                    dict(
                        model=model,
                        **summary(s),
                        **interval((s > 1e-12).all(1), (orig > 1e-12).all(1)),
                    )
                )
    for file, data in [
        ("rank", rows),
        ("threshold", thresholds),
        ("offset", bias),
        ("selected", selected),
    ]:
        df = pd.DataFrame(data)
        df.to_csv(OUT / f"nevir_{file}.csv", index=False)
        if file in ["offset", "selected"]:
            print(df.round(5).to_string(index=False))
    for name, data in [("decisions", decisions), ("shift", details)]:
        pd.concat(data).to_csv(
            OUT / f"nevir_{name}.csv.gz",
            index=False,
            float_format="%.10g",
            compression={"method": "gzip", "mtime": 0},
        )


if __name__ == "__main__":
    main()
