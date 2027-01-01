"""Uniform product ANOVA in a Helmert basis. All energies use squared norms."""

import itertools
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from edits.actions import unit
from orders.grids import DESIGNS, OUT, load


def transform(grid, inverse=False):
    # First axis indexes surfaces, last axis features.
    y = grid
    for axis, n in enumerate(grid.shape[1:-1], 1):
        h = helmert(n, full=True)
        mat = h.T if inverse else h
        y = np.moveaxis(np.tensordot(mat, y, axes=(1, axis)), 0, axis)
    return y


def order_mask(shape):
    return np.count_nonzero(np.indices(shape), axis=0)


def truncate(grid, k):
    spec = transform(grid)
    spec[:, order_mask(grid.shape[1:-1]) > k] = 0
    return transform(spec, True)


def by_subset(grid):
    y = transform(grid)
    shape = grid.shape[1:-1]
    for bits in itertools.product([0, 1], repeat=len(shape)):
        select = tuple(slice(1, None) if b else slice(0, 1) for b in bits)
        z = y[(slice(None),) + select].reshape(len(grid), -1, grid.shape[-1])
        yield bits, z


def relabel(x):
    # (display, object order) -> (display, assignment), self-inverse.
    y = x.copy()
    y[..., 1, :, :] = x[..., 1, ::-1, :]
    return y


def signs(x):
    same = (x[..., 0, 0, :] + x[..., 1, 1, :]) / 2
    flip = (x[..., 1, 0, :] + x[..., 0, 1, :]) / 2
    return (same + flip) / 2, (same - flip) / 2


def quantities(x):
    centered = x - x.mean(tuple(range(1, x.ndim - 1)), keepdims=True)
    energy = (centered**2).reshape(len(x), -1).sum(1)
    for bits, z in by_subset(x):
        k = sum(bits)
        if k == 0:
            continue
        subset = "".join(str(i + 1) for i, b in enumerate(bits) if b)
        for t, v in enumerate(z):
            yield dict(
                wording=t,
                subset=subset,
                order=k,
                cost=len(v),
                fraction=(v * v).sum() / energy[t],
            )


def budget(grid):
    # Multi-way extension of Study IV. Each copy uses an entire tensor contrast.
    parts = []
    for bits, a in by_subset(grid):
        if not sum(bits):
            continue
        v = a.reshape(len(a), -1)
        eig = np.linalg.eigvalsh(v @ v.T).clip(0)[::-1]
        parts.append((sum(bits), a.shape[1], eig))
    d = sum(len(ev) * cost for _, cost, ev in parts)
    e = sum(ev.sum() for _, _, ev in parts)
    table = np.zeros(d + 1)
    for k, cost, eig in parts:
        for value in eig:
            table[cost:] = np.maximum(table[cost:], table[:-cost] + value)
    for p in (16, 32, 64, 128, 256, 384, 512):
        yield dict(target="width", level=p, dimension=p, retained=table[p] / e)
    for frac in (0.9, 0.95, 0.99, 0.999):
        p = np.flatnonzero(table >= frac * e)[0]
        yield dict(target="fraction", level=frac, dimension=p, retained=table[p] / e)


def run():
    all_rows = []
    budgets = []
    assignment = []
    for name in DESIGNS:
        for layer in (0, 1, 3, 6):
            x = load(name, layer)
            for norm, y in [("raw", x), ("unit", unit(x))]:
                for view in (
                    ["original", "assignment"] if name != "sport" else ["original"]
                ):
                    z = relabel(y) if view == "assignment" else y
                    meta = dict(domain=name, layer=layer, norm=norm, view=view)
                    all_rows.extend([dict(**meta, **r) for r in quantities(z)])
                    if layer == 6 and norm == "unit":
                        for mode, grid in [("one", z[:1]), ("four", z)]:
                            budgets.extend(
                                [
                                    dict(domain=name, view=view, wordings=mode, **r)
                                    for r in budget(grid)
                                ]
                            )
                if name != "sport":
                    mean, b = signs(y)
                    for t, v in enumerate(b):
                        energy = (v * v).sum()
                        total = (
                            (y[t] - y[t].reshape(-1, y.shape[-1]).mean(0)) ** 2
                        ).sum()
                        assignment.append(
                            dict(
                                domain=name,
                                norm=norm,
                                layer=layer,
                                wording=t,
                                ratio=4 * energy / total,
                            )
                        )
        print(name, flush=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "subsets.csv", index=False)
    g = (
        df.groupby(["domain", "layer", "norm", "view", "wording", "order"])
        .fraction.sum()
        .reset_index()
    )
    g.groupby(
        ["domain", "layer", "norm", "view", "order"]
    ).fraction.mean().reset_index().to_csv(OUT / "orders.csv", index=False)
    pd.DataFrame(budgets).to_csv(OUT / "budgets.csv", index=False)
    pd.DataFrame(assignment).to_csv(OUT / "binding_energy.csv", index=False)
    print(
        g.query("layer==6 and norm=='unit'")
        .groupby(["domain", "view", "order"])
        .fraction.mean()
        .unstack()
    )


if __name__ == "__main__":
    run()
