"""A wording-dependent flat connection, fitted only on observed training cells."""

import numpy as np
import pandas as pd
from edits.actions import Chart, unit, split
from edits.encode import DATA, OUT
from edits.study import cases, score


class Field:
    def __init__(self, grid, train, constrained=True):
        self.chart = Chart(grid.mean(0), train)
        c = self.chart
        i, j = np.nonzero(train)
        h, k = c.h
        inv = np.linalg.pinv(np.column_stack([np.ones(len(i)), h[i], k[j]]))
        coeff = inv @ grid[:, i, j]
        v = (coeff[:, 0] - c.mu).T
        # Build a style sensor in the normal space of the main effects.
        v = v - c.B @ (c.dual @ v)
        s, vals, _ = np.linalg.svd(v, full_matrices=False)
        self.sensor = s[:, vals > vals[0] * 1e-9]
        self.readout = self.sensor @ np.linalg.pinv(self.sensor.T @ v).T
        self.var = coeff[:, 1:, :] - c.B.T[None, :, :]
        if constrained:
            self.var -= (self.var @ self.sensor) @ self.sensor.T

    def delta(self, x, side, old, new):
        c = self.chart
        t = c.h[side][new] - c.h[side][old]
        ix = slice(0, c.h[0].shape[1]) if side == 0 else slice(c.h[0].shape[1], None)
        style = (x - c.mu) @ self.readout
        residual = sum(style[:, h, None] * (t @ v[ix]) for h, v in enumerate(self.var))
        return t @ c.b[side].T, residual

    def apply(self, x, side, old, new, gain):
        a, b = self.delta(x, side, old, new)
        return x + a + gain * b

    def paths(self, x, ix, gain):
        _, i, j, k, l = ix
        a = lambda x: self.apply(x, 0, i, k, gain)
        b = lambda x: self.apply(x, 1, j, l, gain)
        return b(a(x)), a(b(x))


def development_cases(folds, f):
    rng = np.random.default_rng(983 + f)
    samples = []
    for k, l in zip(*np.where(folds == (f + 1) % 4)):
        ok = (folds != f) & (folds[:, l, None] != f) & (folds[None, k, :] != f)
        ok[k, :] = False
        ok[:, l] = False
        options = np.argwhere(ok)
        for i, j in options[rng.choice(len(options), 3, replace=False)]:
            for t in (6, 7):
                samples.append((t, i, j, k, l))
    return np.array(samples).T


def run():
    search = []
    all_values = []
    for tag in ["medical", "sport"]:
        grid = unit(np.load(DATA / ("edit_" + tag + ".npy"))[:, :, :, -1].astype(float))
        folds = split(grid.shape[1])
        for f in range(4):
            ix = cases(folds, f)
            dev = development_cases(folds, f)
            t, i, j, k, l = dev
            source = grid[t, i, j]
            y = grid[t, k, l]
            for key in ["flat_shear", "free_shear"]:
                field = Field(grid[:6], folds != f, key == "flat_shear")
                choices = []
                for gain in [0, 0.25, 0.5, 1, 2]:
                    p, q = field.paths(source, dev, gain)
                    loss = 0.5 * (
                        ((p - y) ** 2).sum(1).mean() + ((q - y) ** 2).sum(1).mean()
                    )
                    search.append(
                        dict(domain=tag, fold=f, method=key, gain=gain, mse=loss)
                    )
                    choices.append((loss, gain))
                best = min(choices)[1]
                tt, ii, jj, kk, ll = ix
                x = grid[tt, ii, jj]
                p, q = field.paths(x, ix, best)
                vals = score(p, q, grid[tt, kk, ll], ix, grid[8:])
                df = pd.DataFrame(vals).assign(
                    domain=tag, fold=f, method=key, k=kk, l=ll, gain=best
                )
                all_values.append(
                    df.groupby(
                        ["domain", "fold", "method", "k", "l", "gain"], as_index=False
                    ).mean()
                )
            print(tag, f, flush=True)
    pd.DataFrame(search).to_csv(OUT / "gains.csv", index=False)
    results = pd.concat(all_values)
    results.to_csv(
        OUT / "shear.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    print(results.groupby(["domain", "method"]).mean().round(5).to_string())


if __name__ == "__main__":
    run()
