"""Four-fold missing-cell intervention benchmark. Run from Beyond-Hyperbolic-RAG."""

import numpy as np
import pandas as pd
from edits.encode import DATA, OUT
from edits.actions import Chart, unit, split

METHODS = [
    "source",
    "translation",
    "reflection",
    "separate_swap",
    "polar",
    "swap",
    "separate_write",
    "write",
    "prototype",
]


def cases(folds, fold, seed=224):
    # Each target has three sources. Both intermediates and the source are in training cells.
    rng = np.random.default_rng(seed + fold)
    records = []
    for k, l in zip(*np.where(folds == fold)):
        ok = (folds != fold) & (folds[:, l, None] != fold) & (folds[None, k, :] != fold)
        options = np.argwhere(ok)
        for i, j in options[rng.choice(len(options), 3, replace=False)]:
            for t in range(8, 12):
                records.append((t, i, j, k, l))
    return np.array(records).T


def score(out, other, y, indices, gallery):
    t, i, j, k, l = indices
    n = gallery.shape[1]
    catalog = gallery.reshape(-1, 384).astype("f")
    target = ((t - 8) * n + k) * n + l
    pred = unit(out)
    scores = pred.astype("f") @ catalog.T
    a = np.arange(len(scores))
    rank = (
        1
        + (scores > scores[a, target, None]).sum(1)
        + (
            (scores == scores[a, target, None])
            & (np.arange(len(catalog)) < target[:, None])
        ).sum(1)
    )
    best = scores.argmax(1)
    return {
        "cosine": np.sum(pred * y, 1),
        "error2": np.sum((out - y) ** 2, 1),
        "gap": np.linalg.norm(out - other, axis=1),
        "top1": (rank == 1).astype(float),
        "mrr": 1 / rank,
        "pair": ((best % (n * n)) == (k * n + l)).astype(float),
        "style": (best // (n * n) == t - 8).astype(float),
        "rank": rank,
    }


def predictions(chart, source, indices):
    _, i, j, k, l = indices
    for m in METHODS:
        if m == "source":
            yield m, source, source
        elif m == "prototype":
            p = chart.mu + chart.parts[0][k] + chart.parts[1][l]
            yield m, p, p
        else:
            yield m, *chart.endpoints(source, i, j, k, l, m)


def interaction(grid):
    # Within a fixed wording, exact two-way residual energy.
    centered = grid - grid.mean((1, 2), keepdims=True)
    interaction = (
        centered - centered.mean(1, keepdims=True) - centered.mean(2, keepdims=True)
    )
    return (interaction**2).sum((1, 2, 3)) / (centered**2).sum((1, 2, 3))


def main():
    pairs = []
    costs = []
    structure = []
    single = []
    for tag in ("medical", "sport"):
        raw = np.load(DATA / ("edit_" + tag + ".npy"), mmap_mode="r")
        n = raw.shape[1]
        folds = split(n)
        for j, layer in enumerate([0, 1, 3, 6]):
            a = raw[:, :, :, j].astype(float)
            for norm, x in [("raw", a), ("unit", unit(a))]:
                for style, ratio in enumerate(interaction(x)):
                    structure.append(
                        dict(
                            domain=tag,
                            layer=layer,
                            norm=norm,
                            style=style,
                            interaction=ratio,
                        )
                    )
        grid = unit(raw[:, :, :, 3].astype(float))
        for f in range(4):
            chart = Chart(grid[:6].mean(0), folds != f)
            costs.append(
                dict(
                    domain=tag,
                    fold=f,
                    rho=chart.rho,
                    span=(1 + chart.rho) / (1 - chart.rho),
                    group=chart.price,
                    scale=chart.ratio,
                )
            )
            indices = cases(folds, f)
            t, i, j, k, l = indices
            source = grid[t, i, j]
            y = grid[t, k, l]
            for m, out, other in predictions(chart, source, indices):
                stats = score(out, other, y, indices, grid[8:])
                df = pd.DataFrame(stats).assign(domain=tag, fold=f, method=m, k=k, l=l)
                pairs.append(
                    df.groupby(
                        ["domain", "fold", "method", "k", "l"], as_index=False
                    ).mean()
                )
                if m not in ["source", "prototype"]:
                    for side, (old, new, goal) in enumerate(
                        [(i, k, grid[t, k, j]), (j, l, grid[t, i, l])]
                    ):
                        pred = chart.transform(source, side, old, new, m)
                        restore = chart.transform(pred, side, new, old, m)
                        single.append(
                            dict(
                                domain=tag,
                                fold=f,
                                method=m,
                                side=side,
                                cosine=(unit(pred) * goal).sum(1).mean(),
                                inverse=np.linalg.norm(restore - source, axis=1).mean(),
                            )
                        )
            print(tag, f, flush=True)
    pair = pd.concat(pairs)
    pair.to_csv(
        OUT / "targets.csv.gz",
        index=False,
        float_format="%.10g",
        compression={"method": "gzip", "mtime": 0},
    )
    df = pair.groupby(["domain", "method"])[
        ["cosine", "error2", "gap", "top1", "pair", "style", "mrr", "rank"]
    ].mean()
    df.to_csv(OUT / "summary.csv")
    print(df.round(5).to_string())
    pd.DataFrame(single).to_csv(OUT / "single.csv", index=False)
    pd.DataFrame(structure).to_csv(OUT / "layers.csv", index=False)
    pd.DataFrame(costs).to_csv(OUT / "conditions.csv", index=False)


if __name__ == "__main__":
    main()
