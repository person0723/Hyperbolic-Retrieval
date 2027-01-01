"""Affine capacity of complete independent vocabulary permutations."""

import numpy as np
import pandas as pd
from edits.encode import DATA, OUT
from edits.actions import unit


def decompose(x):
    g = x - x.mean((1, 2), keepdims=True)
    a = g.mean(2, keepdims=True)
    b = g.mean(1, keepdims=True)
    t, n, m, p = x.shape
    return (
        (np.broadcast_to(a, x.shape), n - 1),
        (np.broadcast_to(b, x.shape), m - 1),
        (g - a - b, (n - 1) * (m - 1)),
    )


def grams(z):
    a = z.reshape(len(z), -1)
    return a @ a.T


def optimal(blocks, budget):
    # Each copy costs its entire contrast dimension. Ties prefer smaller ranks.
    candidates = {0: (0.0, ())}
    for d, e in blocks:
        after = {}
        for k, gain in enumerate(np.r_[0.0, np.cumsum(e[::-1])]):
            for used, (value, ks) in candidates.items():
                new = used + k * d
                if new <= budget and (new not in after or after[new][0] < value + gain):
                    after[new] = (value + gain, ks + (k,))
        candidates = after
    used = max(candidates, key=lambda j: (candidates[j][0], -j))
    return candidates[used]


def capacity(x, rtol=1e-7):
    # Each wording has a free intercept. The fitted linear part is shared.
    t, n, m, p = x.shape
    y = x - x.mean((1, 2), keepdims=True)
    mat = y.reshape(-1, p)
    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    r = sum(s > s[0] * rtol)
    U = u[:, :r].reshape(t, n, m, r)
    total = (s * s).sum()
    spec = []
    capture = 0
    dims = 0
    blocks = []
    for (z, d), (v, _) in zip(decompose(y), decompose(U)):
        a = grams(z)
        ev = np.linalg.eigvalsh(a).clip(0) / d
        blocks.append((d, d * ev))
        dims += d * sum(ev > total * 1e-12)
        spec.extend(np.repeat(ev, d))
        capture += (a * grams(v)).sum() / d
    keep = sum(sorted(spec, reverse=True)[:p])
    best, (a, b, c) = optimal(blocks, p)
    return dict(
        near=max(0.0, 1 - best / total),
        ka=a,
        kb=b,
        kab=c,
        rank=r,
        orbit_dim=dims,
        oracle=max(0.0, 1 - capture / total),
        floor=max(0.0, 1 - keep / total),
        cond=s[0] / s[r - 1],
    )


def main():
    out = []
    sweep = []
    for domain in ["medical", "sport"]:
        grid = unit(
            np.load(DATA / ("edit_" + domain + ".npy"))[:, :, :, -1].astype(float)
        )
        if domain == "medical":
            for n in range(15, 25):
                for style in range(8, 12):
                    sweep.append(
                        dict(
                            n=n,
                            style=style,
                            **capacity(grid[style : style + 1, :n, :n])
                        )
                    )
        for style in [0, 8, 9, 10, 11]:
            out.append(
                dict(
                    domain=domain,
                    wordings=str(style),
                    **capacity(grid[style : style + 1])
                )
            )
        for t, title in [(slice(8, None), "test4"), (slice(None), "all12")]:
            out.append(dict(domain=domain, wordings=title, **capacity(grid[t])))
        print(domain, flush=True)
    pd.DataFrame(sweep).to_csv(OUT / "sweep.csv", index=False)
    df = pd.DataFrame(out)
    df.to_csv(OUT / "capacity.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
